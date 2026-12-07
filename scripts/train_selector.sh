#!/bin/bash
# Optional: retrains the selector from scratch (roughly 100-150 A100-hours, most of it step 2). The trained selector is
# already in results/encoders/ (Git LFS); this writes a new one to results/encoders/new_evb and new_rrevb2, so it does
# not overwrite it. Use it in run_benchmarks.sh by replacing results/encoders/rrevb2 with results/encoders/new_rrevb2.
#   bash scripts/train_selector.sh      (GPUs as in run_benchmarks.sh; the data step needs internet)
set -eu
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")/..}"
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}" PYTHONPATH="$PWD" PYTHONUNBUFFERED=1
PY=.venv/bin/python
if [ -n "${CUDA_VISIBLE_DEVICES:-}" ]; then IFS=, read -ra GPUS <<< "$CUDA_VISIBLE_DEVICES"
else mapfile -t GPUS < <(seq 0 $(($(nvidia-smi -L | wc -l) - 1))); fi
NGPU=${#GPUS[@]}
mkdir -p results

# 1. training data (CPU): ~28k multi-hop / single-hop QA and synthetic samples among distractors, 8k-128k tokens,
#    and ~12k state-tracking samples (the latest update wins)
if [ ! -f data/igtrain/spans.json ]; then
    "$PY" -m qkvsel.igdata --download_only && "$PY" -m qkvsel.igdata --out data/igtrain --workers 32
fi
if [ ! -f data/sttrain/spans.json ]; then
    "$PY" -m qkvsel.stdata --download_only && "$PY" -m qkvsel.stdata --out data/sttrain --workers 32
fi
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# 2. the sample index train_encoder reads: one full-attention pass over every igtrain sample (resumable)
pids=()
for ((i = 0; i < NGPU; i++)); do
    CUDA_VISIBLE_DEVICES=${GPUS[$i]} "$PY" -m qkvsel.oracle --data "data/igtrain/igtrain_*.jsonl" --out results/oracle/index \
        --shard $i --num_shards "$NGPU" --window 1 --no_stats --save_contrib --contrib_sum \
        --spans data/igtrain/spans.json --record_only --policies contrib_ig > "results/index.shard$i.log" 2>&1 &
    pids+=($!)
done
for i in "${!pids[@]}"; do wait "${pids[$i]}" || { echo "index shard $i failed: results/index.shard$i.log"; exit 1; }; done

# 3. stage 1 (skim, 8k-token windows), then stage 2 (re-reads stage 1's 6k-token shortlist); one GPU each, seed 0
T=(--run results/oracle/index --window 8000 --ev_mix 1 --ev_balance piece --epochs 0.25
   --backbone Alibaba-NLP/gte-reranker-modernbert-base
   --data "data/igtrain/*.jsonl" "data/sttrain/*.jsonl" --spans data/igtrain/spans.json data/sttrain/spans.json)
export CUDA_VISIBLE_DEVICES=${GPUS[0]}
"$PY" -m qkvsel.train_encoder "${T[@]}" --out results/encoders/new_evb
"$PY" -m qkvsel.train_encoder "${T[@]}" --stage1 results/encoders/new_evb --short_tokens 6000 \
    --out results/encoders/new_rrevb2
echo "trained: results/encoders/new_rrevb2 (stage 2, loads results/encoders/new_evb)"
