#!/bin/bash
# Submits data prep (only if DATA is unset and data/ is missing), then the GPU job(s) once prep has succeeded.
#   bash slurm/submit.sh check            1 A100: smoke test + 3 real samples (32k, 128k, LongBench v2)
#   bash slurm/submit.sh oracle [run]     NUM_SHARDS A100s (default 8): the full oracle run -> results/oracle/<run>
# Extra sbatch options after the run name are passed to the GPU job(s).
# One-time setup on the login node first: bash slurm/setup.sh
set -eu
cd "$(dirname "$0")/.."
GPU_PARTITION="${GPU_PARTITION:-agpuq}"  # the A100 partition
mkdir -p results
WHAT="${1:-check}"; RUN="${2:-run1}"; shift 2 || shift $# || true
NUM_SHARDS="${NUM_SHARDS:-8}"
dep=()
if [ -z "${DATA:-}" ] && [ ! -f data/longbench_v2.jsonl ]; then  # default data only: a run with DATA= built its own
    # reuse a prep job that is already queued or running, so two submissions never write data/ at once
    prep=$(squeue -u "$USER" -h -n qkv-prep -o %i | head -1)
    if [ -z "$prep" ]; then
        prep=$(sbatch --parsable slurm/prep.sbatch)
        echo "prep job $prep"
    else
        echo "waiting on running prep job $prep"
    fi
    dep=(--dependency=afterok:"$prep")
fi
case "$WHAT" in
    check)
        j=$(sbatch --parsable -p "$GPU_PARTITION" ${dep[@]+"${dep[@]}"} "$@" slurm/check.sbatch)
        echo "check job $j: results/qkv_check_$j.out" ;;
    oracle)
        j=$(sbatch --parsable -p "$GPU_PARTITION" ${dep[@]+"${dep[@]}"} --array=0-$((NUM_SHARDS - 1)) \
            --job-name=qkv-"$RUN" --export=ALL,RUN="$RUN",NUM_SHARDS="$NUM_SHARDS" "$@" slurm/oracle.sbatch)
        echo "oracle array $j (shards 0-$((NUM_SHARDS - 1))) -> results/oracle/$RUN" ;;
    *)
        echo "usage: bash slurm/submit.sh check | oracle [run]"; exit 1 ;;
esac
