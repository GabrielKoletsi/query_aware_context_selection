#!/bin/bash
# One-time setup, on the LOGIN NODE (compute nodes may have no internet): venv, model weights, benchmark datasets.
#   bash slurm/setup.sh
# Everything lands in the repo folder (gitignored): .venv/, .hf_cache/ (~10GB: Qwen3.5-4B + datasets).
# Override HF_HOME to share a cache between projects.
set -eu
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python3}"  # any Python >= 3.10; override with PYTHON=/path/to/python3
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
if ! "$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
    echo "need Python >= 3.10 for transformers 5 (found: $("$PYTHON" --version 2>&1)); set PYTHON=..., e.g. after a module load"
    exit 1
fi
if [ ! -x .venv/bin/python3 ]; then
    "$PYTHON" -m venv .venv
fi
.venv/bin/pip install --upgrade pip
# cu126 wheels have kernels for both the A100 (sm80) and the V100 (sm70); the default CUDA 13 wheels drop sm70
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu126
.venv/bin/pip install -r requirements.txt
.venv/bin/hf download Qwen/Qwen3.5-4B
.venv/bin/hf download Alibaba-NLP/gte-reranker-modernbert-base  # the selector's backbone (config + tokenizer)
for m in Qwen/Qwen3.5-0.8B Qwen/Qwen3.5-2B; do .venv/bin/hf download $m; done  # draft scorers (run20)
PYTHONPATH=. .venv/bin/python3 -m qkvsel.data --download_only
echo "setup done; HF_HOME=$HF_HOME"
