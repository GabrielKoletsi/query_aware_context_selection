#!/bin/bash
#SBATCH --job-name=qkv-prep
#SBATCH --partition=igpuq
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=results/qkv_prep_%j.out
#
# CPU only: builds the benchmark jsonl files in data/ from the HF cache filled by slurm/setup.sh
# (RULER-style tasks at 32k/64k/128k, 50 samples per task and length; LongBench v2 samples up to 128k tokens).
# Submitted by slurm/submit.sh when data/ is missing. Override with LENGTHS / N.
set -eu
cd "$SLURM_SUBMIT_DIR"
PY="$SLURM_SUBMIT_DIR/.venv/bin/python3"
export PYTHONPATH="$SLURM_SUBMIT_DIR" PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$SLURM_SUBMIT_DIR/.hf_cache}" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
"$PY" -m qkvsel.data --lengths ${LENGTHS:-32768 65536 131072} --n "${N:-50}"
ls -la data
