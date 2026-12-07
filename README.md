# Query-aware context selection for long-context LLM serving

COMP 7116 final project. A small encoder reads a long chat history and the question, and picks the sentences the
question needs (at most 4,096 tokens). An unmodified LLM (Qwen3.5-4B) then reads only those, with positions
renumbered so they form one continuous document. On LongMemEval and a held-out HotpotQA set this is never significantly
worse than reading the whole 64k-128k context, often significantly better, and 4-5x faster to the first token at 128k.

This repository holds only the code behind the report's results. The full research log (every experiment, about 45
runs, including the dead ends) is at <https://github.com/GabrielKoletsi/QKV_cache_selection>.

## Layout

| path | what it does |
|---|---|
| `qkvsel/data.py` | builds the evaluation sets: HotpotQA questions hidden in distractor text at 64k / 128k tokens (also RULER / BABILong tasks) |
| `qkvsel/lmedata.py` | builds the LongMemEval sets (64k and 128k chat histories) and their evidence spans |
| `qkvsel/hotpot_spans.py` | locates the known evidence (HotpotQA supporting facts) in our contexts: the "evidence only" ceiling |
| `qkvsel/igdata.py`, `qkvsel/stdata.py`, `qkvsel/babi.py` | selector training data: multi-hop QA among distractors; state tracking (MultiWOZ, courier logs) |
| `qkvsel/train_encoder.py` | trains the selector (stage 1 and stage 2) |
| `qkvsel/scorers.py` | loads a trained selector and scores the sentences of a context (stage 1 skim, 6k shortlist, stage 2 re-read); also the BM25 / dense / XProvence baselines |
| `qkvsel/selection.py` | turns scores into a selection (sentence cut at 0.999 of the mass, cap 4,096 tokens, first 4 tokens kept) and the attention-based policies |
| `qkvsel/model.py` | Qwen3.5-4B runner: prefill, masked attention, compressed (renumbered) reading |
| `qkvsel/oracle.py` | the evaluation runner: full attention plus every policy on the same samples |
| `qkvsel/judge.py`, `qkvsel/paired.py` | LLM judge for LongMemEval; paired differences against full with bootstrap 95% CIs (the report's tables) |
| `qkvsel/selcheck.py`, `qkvsel/leakcheck.py` | how much evidence a selector keeps; train/eval overlap check |
| `qkvsel/cost.py` | time to first token and reader memory, full vs selection |
| `qkvsel/serve.py`, `qkvsel/demo.py` | vLLM serving: the selector as a proxy in front of a stock vLLM server; the live demo |
| `qkvsel/selector.py`, `qkvsel/train_selector.py` | the earlier selector trained on attention (a baseline in the report) |
| `slurm/` | cluster scripts (SLURM): setup, data prep, sharded runs, the demo |
| `tests/` | small end-to-end checks with a tiny random model |

## Setup

Python >= 3.10 and an NVIDIA GPU with bf16 (A100 or newer; the reported runs used A100 80GB). On a SLURM cluster, on
the login node:

```bash
bash slurm/setup.sh    # .venv, torch (cu126), requirements, Qwen3.5-4B and the datasets into .hf_cache/ (~10 GB)
```

The SLURM scripts use the partitions of our cluster (`agpuq`: A100, `icomputeq`: CPU); set `GPU_PARTITION=...` or
edit the `-p` flags for yours. Without SLURM, every `python -m qkvsel.<module>` command below also runs directly.

**Trained selector.** Retraining takes many GPU-hours (see the end), so the trained selector is in this repository,
stored with [Git LFS](https://git-lfs.com): `results/encoders/evb/` (stage 1) and `results/encoders/rrevb2/` (stage 2,
which loads stage 1 from that path), ~1.2 GB in all. Install Git LFS before cloning (`git lfs install`), or fetch the
files after a clone made without it:

```bash
git lfs pull    # selector.pt files are ~130-byte pointers until this has run
```

**Models from the Hugging Face Hub** (downloaded by `slurm/setup.sh`, not stored here): the reader
[`Qwen/Qwen3.5-4B`](https://huggingface.co/Qwen/Qwen3.5-4B) (revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a`) and the selector's backbone
[`Alibaba-NLP/gte-reranker-modernbert-base`](https://huggingface.co/Alibaba-NLP/gte-reranker-modernbert-base)
(revision `f7481e6055501a30fb19d090657df9ec1f79ab2c`), whose config and tokenizer the selector loads.

## Reproducing the headline result (report Table 1)

1. Build the evaluation data (CPU). The held-out HotpotQA set excludes the development set's questions, so the
   development set is built first; the seeds make both identical to ours.

```bash
export HF_HOME=$PWD/.hf_cache HF_HUB_OFFLINE=1
.venv/bin/python -m qkvsel.data --out data/big --lengths 65536 131072 --n 200 --tasks qa_hotpot vartrack \
    --skip_longbench
.venv/bin/python -m qkvsel.data --out data/test --lengths 65536 131072 --n 200 --tasks qa_hotpot \
    --skip_longbench --seed 1 --exclude "data/big/ruler_qa_hotpot_*.jsonl"
.venv/bin/python -m qkvsel.hotpot_spans --data "data/test/ruler_qa_hotpot_*.jsonl" --out data/test/spans.json
.venv/bin/python -m qkvsel.lmedata --download_only     # login node (internet)
.venv/bin/python -m qkvsel.lmedata --out data/lme
```

2. Run full attention, the selector and the evidence-only ceiling on the same samples (8 A100 shards each, a few
   hours). `--compress renum` writes every policy twice: hidden from attention only, and `@renum`, the model
   reading only the selection (the report's numbers).

```bash
SEL="--window 1 --no_stats --budgets 4096 --compress renum --scorers rrevb2=enc:results/encoders/rrevb2 \
    --policies gold_sp:only:s4 score_rrevb2:sent:s4:cp0.999"
DATA="data/test/ruler_qa_hotpot_*.jsonl" EXTRA="$SEL --spans data/test/spans.json" \
    bash slurm/submit.sh oracle test --time=8:00:00
DATA="data/lme/*.jsonl" EXTRA="$SEL --spans data/lme/spans.json" bash slurm/submit.sh oracle lme --time=12:00:00
```

3. Judge LongMemEval (the 4B as the judge, one GPU) and print the tables: accuracy of full, and points against
   full with a paired-bootstrap 95% CI (`*`: excludes 0).

```bash
.venv/bin/python -m qkvsel.judge results/oracle/lme --data 'data/lme/*.jsonl'
.venv/bin/python -m qkvsel.paired results/oracle/test --ref full
.venv/bin/python -m qkvsel.paired results/oracle/lme_judged --ref full
```

Expected (points vs full, 64k / 128k): held-out HotpotQA +6.0 / +9.5\*; LongMemEval knowledge update +4.2 / +13.9\*,
multi-session -4.1 / +9.1\*, single-session user +4.7 / +9.4\*, single-session assistant -1.8 / -3.6, temporal
+0.0 / -3.1. bf16 kernels are not bit-exact across GPUs, so single answers can differ; expect the same picture within
the CIs. In the research repo these numbers are runs `run44` and `run34` + `run43`.

## Cost (report Table 3)

One A100, 20 requests per cell, batch 1. Prints the selector time, time to first token and reader memory, full vs
selection:

```bash
.venv/bin/python -m qkvsel.cost --data 'data/lme/*.jsonl' 'data/big/ruler_qa_hotpot_*.jsonl' --limit 20 \
    --scorer rrevb2=enc:results/encoders/rrevb2 --cp 0.999 --budget 4096 --out results/cost/c1.jsonl
.venv/bin/python -m qkvsel.cost --summary results/cost/c1.jsonl
```

The reported run (`cost1`) used `rrevst`, the previous selector with the same architecture and size.

The live demo (`slurm/demo.sh start`, then `single`, `batch`, `users`, `cached`) serves the 4B with vLLM on one RTX
5000 Ada per side and the selector proxy on a third; see the header of `slurm/demo.sh`.

## Training the selector (optional: roughly 100-150 A100-hours, most of it the index pass)

```bash
.venv/bin/python -m qkvsel.igdata --download_only && .venv/bin/python -m qkvsel.stdata --download_only   # login node
.venv/bin/python -m qkvsel.igdata --out data/igtrain --workers 32       # ~28k multi-hop / single-hop / synthetic samples
.venv/bin/python -m qkvsel.stdata --out data/sttrain --workers 32       # ~12k state-tracking samples
# the sample index train_encoder reads (one full-attention pass per igtrain sample; 16 A100 shards, ~5-8 h)
DATA="data/igtrain/igtrain_*.jsonl" EXTRA="--window 1 --no_stats --save_contrib --contrib_sum \
    --spans data/igtrain/spans.json --record_only --policies contrib_ig" NUM_SHARDS=16 bash slurm/submit.sh oracle run25
T="--run results/oracle/run25 --window 8000 --ev_mix 1 --ev_balance piece --epochs 0.25 \
    --backbone Alibaba-NLP/gte-reranker-modernbert-base \
    --data 'data/igtrain/*.jsonl' 'data/sttrain/*.jsonl' --spans data/igtrain/spans.json data/sttrain/spans.json"
eval .venv/bin/python -m qkvsel.train_encoder $T --out results/encoders/evb                                   # stage 1
eval .venv/bin/python -m qkvsel.train_encoder $T --stage1 results/encoders/evb --short_tokens 6000 --out results/encoders/rrevb2  # stage 2
```

One seed (0) was trained; another seed will give a somewhat different selector.

## Tests

CPU or one GPU, a tiny random model (they check the plumbing, not accuracy):

```bash
for t in tests/*.py; do .venv/bin/python $t || echo "FAILED $t"; done
```

## AI use

\[TODO: which foundation-model tools you used, for what (e.g. writing and debugging code and SLURM scripts,
drafting documentation), and that you checked the results. The report must carry the same statement.\]
