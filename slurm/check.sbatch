#!/bin/bash
#SBATCH --job-name=qkv-check
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=results/qkv_check_%j.out
#
# Sanity job before the full run (submitted by: bash slurm/submit.sh check):
#   1. the CPU smoke test (tiny random Qwen3.5: qkvsel attention == sdpa, cache restore, masking)
#   2. the real model on one 32k NIAH, one 128k NIAH and one LongBench v2 sample with two policies, to check
#      memory at 128k, the per-sample time, and that full attention answers the NIAH samples.
set -u
cd "$SLURM_SUBMIT_DIR" || exit 1
PY="$SLURM_SUBMIT_DIR/.venv/bin/python3"
export PYTHONPATH="$SLURM_SUBMIT_DIR" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"$PY" -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
"$PY" -c "import fla; print('fla', fla.__version__)" || echo "*** flash-linear-attention missing: DeltaNet runs on the slow torch path ***"
"$PY" tests/smoke_test.py || exit 1
rm -rf results/oracle/check
"$PY" -m qkvsel.oracle --data data/ruler_niah_single_32768.jsonl data/ruler_niah_single_131072.jsonl \
    data/longbench_v2.jsonl --limit 1 --out results/oracle/check --budgets 2048 \
    --policies oracle_layer from_layer:3 || exit 1
"$PY" -c "
import json
for l in open('results/oracle/check/shard0.jsonl'):
    r = json.loads(l)
    print(r['id'], r['ctx_tokens'], r['policy'], r['budget'], 'score', r['score'], 'gold_lp', round(r['gold_logprob'], 3), repr(r['pred'][:60]))
"
nvidia-smi --query-gpu=memory.used --format=csv,noheader
