#!/bin/bash
#SBATCH --job-name=qkv-oracle
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --array=0-7
#SBATCH --requeue
#SBATCH --output=results/qkv_oracle_%A_%a.out
#
# One shard of the oracle run per A100 (bf16; the V100s have no native bf16). Submitted by slurm/submit.sh, which
# sets RUN, NUM_SHARDS and the partition. A preempted or timed-out task resumes where it stopped when resubmitted:
#   RUN=<run> NUM_SHARDS=8 sbatch -p agpuq --array=<idx> slurm/oracle.sbatch
# Results: results/oracle/$RUN/ (shard*.jsonl + stats/); copy that folder back and run python -m qkvsel.analyze on it.
# EXTRA passes more options to qkvsel.oracle, e.g. EXTRA="--window 64 --budgets 2048 8192".
# MODULE runs another script with the same --data/--out/--shard/--num_shards interface.
set -u
cd "$SLURM_SUBMIT_DIR" || exit 1
PY="$SLURM_SUBMIT_DIR/.venv/bin/python3"
export PYTHONPATH="$SLURM_SUBMIT_DIR" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$PY" -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.get_device_capability()[0] >= 8, 'needs bf16 (A100)'" || exit 1
"$PY" -c "import fla; print('fla', fla.__version__)" || echo "*** flash-linear-attention missing: DeltaNet runs on the slow torch path ***"
RUN="${RUN:-run1}"
DATA="${DATA:-data/ruler_*.jsonl data/longbench_v2.jsonl}"
# shellcheck disable=SC2086  # DATA and EXTRA are word-split (and globbed) on purpose
"$PY" -m "${MODULE:-qkvsel.oracle}" --data $DATA --out "results/oracle/$RUN" \
    --shard "$SLURM_ARRAY_TASK_ID" --num_shards "${NUM_SHARDS:-8}" ${EXTRA:-}
