#!/bin/bash
# Reproduces the report's results: Table 1 (accuracy on the held-out HotpotQA set and LongMemEval, the selection
# against full attention) and Table 3 (time to first token and reader memory). Run bash setup.sh first.
#
#   bash run_benchmarks.sh                 every sample, on all GPUs of this machine (one shard per GPU)
#   LIMIT=20 bash run_benchmarks.sh        the first 20 samples of each file: a quick check, wider CIs
#   sbatch -p <partition> --gres=gpu:4 --cpus-per-task=32 --mem=256G --time=24:00:00 run_benchmarks.sh
#                                          the same inside one SLURM job (compute nodes need no internet)
#
# Needs NVIDIA GPUs with bf16 (compute capability >= 8.0; we used A100 80GB). Interrupted? Rerun the same command
# with the same number of GPUs: finished samples are skipped. Results: results/repro/ (OUT=... to change),
# the tables in results/repro/table1_*.txt and table3_cost.txt.
set -eu
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export PYTHONPATH="$PWD" PYTHONUNBUFFERED=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
PY=.venv/bin/python
OUT="${OUT:-results/repro}"
# the GPUs to use: those SLURM (or you) put in CUDA_VISIBLE_DEVICES, else every GPU nvidia-smi lists
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else mapfile -t GPUS < <(seq 0 $(($(nvidia-smi -L | wc -l) - 1))); fi
NGPU=${#GPUS[@]}
LIM=()
[ -n "${LIMIT:-}" ] && LIM=(--limit "$LIMIT")
[ -x "$PY" ] || { echo "no .venv here: run bash setup.sh first (it must finish with 'setup done')"; exit 1; }
mkdir -p "$OUT"
"$PY" -c "import torch; assert torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 8, \
'needs a CUDA GPU with bf16 (A100 or newer)'; print(torch.cuda.get_device_name(0), 'x', torch.cuda.device_count())"

# full attention (always run), the selection, and the evidence-only ceiling, on the same samples; --compress renum
# writes each selection twice: hidden from attention only, and @renum (the model reads only the selection)
SEL=(--window 1 --no_stats --budgets 4096 --compress renum --scorers rrevb2=enc:results/encoders/rrevb2
     --policies gold_sp:only:s4 score_rrevb2:sent:s4:cp0.999)

run() {  # name, data glob, spans: one shard per GPU, in parallel
    local pids=() i
    echo "== $1: $NGPU shard(s), logs in $OUT/$1.shard*.log"
    for ((i = 0; i < NGPU; i++)); do
        CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$PY" -m qkvsel.oracle --data "$2" --out "$OUT/$1" --shard $i --num_shards "$NGPU" \
            --spans "$3" "${SEL[@]}" ${LIM[@]+"${LIM[@]}"} > "$OUT/$1.shard$i.log" 2>&1 &
        pids+=($!)
    done
    for i in "${!pids[@]}"; do
        wait "${pids[$i]}" || { echo "shard $i of $1 failed: see $OUT/$1.shard$i.log"; exit 1; }
    done
}
run test "data/test/ruler_qa_hotpot_*.jsonl" data/test/spans.json
run lme "data/lme/*.jsonl" data/lme/spans.json

echo "== judging the LongMemEval answers (the 4B as the judge)"
CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PY" -m qkvsel.judge "$OUT/lme" --data "data/lme/*.jsonl" > "$OUT/judge.log" 2>&1 \
    || { echo "judge failed: see $OUT/judge.log"; exit 1; }

echo "== cost: selector time, time to first token and reader memory, full vs selection (one GPU, batch 1)"
CUDA_VISIBLE_DEVICES=${GPUS[0]} "$PY" -m qkvsel.cost --data "data/test/ruler_qa_hotpot_*.jsonl" "data/lme/*.jsonl" \
    --limit "${LIMIT:-20}" --scorer rrevb2=enc:results/encoders/rrevb2 --cp 0.999 --budget 4096 \
    --out "$OUT/cost.jsonl" > "$OUT/cost.log" 2>&1 || { echo "cost failed: see $OUT/cost.log"; exit 1; }

# Table 1: accuracy of full, then points against full with a paired-bootstrap 95% CI (* = excludes 0);
# the report's numbers are the @renum rows
"$PY" -m qkvsel.paired "$OUT/test" --ref full | tee "$OUT/table1_hotpot.txt"
"$PY" -m qkvsel.paired "$OUT/lme_judged" --ref full | tee "$OUT/table1_longmemeval.txt"
"$PY" -m qkvsel.cost --summary "$OUT/cost.jsonl" | tee "$OUT/table3_cost.txt"
echo "done: tables in $OUT/"
