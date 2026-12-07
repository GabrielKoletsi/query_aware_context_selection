# Query-aware context selection for long-context LLM serving

COMP 7116 final project. A small encoder reads a long chat history and the question, and picks the sentences the
question needs (at most 4,096 tokens). An unmodified Qwen3.5-4B then reads only those, with contiguous positions. This
repository reproduces the report's results. The full research log, with every experiment, is at
<https://github.com/GabrielKoletsi/QKV_cache_selection>.

## Requirements

- Linux with `git`, `curl` and internet access for `setup.sh`. It installs anything missing into your home
  directory: Python 3.12 (if yours is older than 3.10) and Git LFS (for the trained selector, ~1.2 GB).
- NVIDIA GPU(s) with bf16 (compute capability >= 8.0). We used A100 80GB; a 128k-token context needs most of it.
- ~25 GB of disk; ~32 GB of RAM while `setup.sh` builds the evaluation sets

## Reproduce

```bash
git clone https://github.com/GabrielKoletsi/query_aware_context_selection.git && cd query_aware_context_selection
bash setup.sh             # environment, selector (LFS), models and evaluation sets, all at fixed revisions
bash run_benchmarks.sh    # Table 1 and Table 3; one shard per GPU
```

`setup.sh` fetches everything and builds the evaluation sets from their public sources (HotpotQA, LongMemEval-S,
WikiText-103, at the revisions we used), then checks them byte for byte against `data/SHA256SUMS`, the report's sets.
`run_benchmarks.sh` needs no internet. The tables are printed and written to `results/repro/`.

- **Quick check:** `LIMIT=20 bash run_benchmarks.sh` runs the first 20 questions of each file: the same pipeline,
  with much wider confidence intervals.
- **SLURM:** run `setup.sh` on the login node, then
  `sbatch -p <partition> --gres=gpu:4 --cpus-per-task=32 --mem=256G --time=24:00:00 run_benchmarks.sh`.
- **Interrupted:** rerun the same command with the same GPUs; finished questions are skipped.

## Expected results

Accuracy (%) of full attention, and points gained by the selection (`score_rrevb2:sent:s4:cp0.999@renum`) and by the
evidence alone (`gold_sp:only:s4@renum`), 64k / 128k; `*` = paired-bootstrap 95% CI excludes 0:

| task (n per length) | full | selection | evidence only |
|---|---|---|---|
| HotpotQA, held out (200) | 68.0 / 57.0 | +6.0 / +9.5\* | +11.5\* / +16.5\* |
| LongMemEval knowledge update (72) | 75.0 / 69.4 | +4.2 / +13.9\* | -4.2 / +1.4 |
| LongMemEval multi-session (121) | 42.1 / 32.2 | -4.1 / +9.1\* | +24.8\* / +34.7\* |
| LongMemEval single-session user (64) | 89.1 / 81.2 | +4.7 / +9.4\* | +1.6 / +9.4 |
| LongMemEval single-session assistant (56) | 91.1 / 92.9 | -1.8 / -3.6 | +0.0 / -1.8 |
| LongMemEval temporal (127) | 33.1 / 32.3 | +0.0 / -3.1 | +5.5 / +6.3 |

Cost on one A100 (medians of 20 requests, batch 1): selector 1.3 s / 2.5 s; time to first token 5.5 s → 1.6 s at 64k
and 11.7-14.9 s → 2.6-2.8 s at 128k (measured with the previous selector, same architecture and size, and the
development HotpotQA set; timings depend on the GPU). GPU kernels are not bit-exact across GPU models, so single answers can differ;
expect the same picture within the confidence intervals. The rows without `@renum` are the same selection hidden from
attention only (within ~3 points of full: the gain comes from reading only the selection).

## Optional

```bash
bash scripts/train_selector.sh   # retrain the selector (~100-150 A100-hours) into results/encoders/new_*
for t in tests/*.py; do .venv/bin/python $t || echo "FAILED $t"; done   # plumbing tests with a tiny random model
```

`scripts/demo.sh` is the live demo from the presentation (vLLM, three GPUs; see its header).

## AI use

\[TODO: which foundation-model tools you used, for what (e.g. writing and debugging code and scripts, drafting
documentation), and that you checked the results. The report must carry the same statement.\]
