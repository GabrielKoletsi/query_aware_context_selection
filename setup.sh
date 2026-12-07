#!/bin/bash
# One-time setup, on a machine with internet access (on a cluster: the login node).
#   bash setup.sh
# 1. fetches the trained selector and the evaluation sets (Git LFS) and unpacks the sets into data/
# 2. creates .venv with the pinned packages (requirements.txt)
# 3. downloads the reader (Qwen/Qwen3.5-4B) and the selector's backbone into .hf_cache/ (~9 GB), at the revisions we used
# The results ran on Python 3.12. If python3 is older than 3.10 (and PYTHON is not set), a standalone Python 3.12 is
# fetched with uv into your home directory (no root needed). Override PYTHON=/path/to/python3 (3.10 or newer) or
# HF_HOME=/path to put the model cache elsewhere.
set -eu
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python3}"
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"

new_enough() { "$1" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; }
if ! new_enough "$PYTHON"; then
    echo "$PYTHON is $("$PYTHON" --version 2>&1) (need >= 3.10): fetching Python 3.12 with uv"
    UV=""
    if python3 -m pip install --user --quiet uv 2>/dev/null; then UV="python3 -m uv"
    elif curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh > /dev/null; then UV="$HOME/.local/bin/uv"
    fi
    [ -n "$UV" ] || { echo "could not install uv; install Python >= 3.10 and rerun with PYTHON=/path/to/python3"; exit 1; }
    $UV python install 3.12
    PYTHON="$($UV python find 3.12)"
    new_enough "$PYTHON" || { echo "no usable Python 3.12 from uv; rerun with PYTHON=/path/to/python3"; exit 1; }
fi
echo "Python: $PYTHON ($("$PYTHON" --version 2>&1))"
git lfs version > /dev/null 2>&1 \
    || { echo "need Git LFS (https://git-lfs.com) for the selector and the data; install it and rerun"; exit 1; }

# 1. selector + evaluation sets
git lfs install --local > /dev/null
git lfs pull
shopt -s nullglob  # no sets pulled: the check at the end says what is missing
for f in data/*/*.gz; do
    [ -f "${f%.gz}" ] || gunzip -k "$f"
done

# 2. Python environment
[ -x .venv/bin/python ] || "$PYTHON" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 3. models at fixed revisions. The code loads them by name, so after each download refs/main is pointed at that
# revision: offline runs (HF_HUB_OFFLINE=1) then resolve the name to exactly these weights.
fetch() {
    .venv/bin/hf download "$1" --revision "$2" > /dev/null
    local d="$HF_HOME/hub/models--${1//\//--}"
    mkdir -p "$d/refs" && printf %s "$2" > "$d/refs/main"
    echo "$1 @ $2"
}
fetch Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
fetch Alibaba-NLP/gte-reranker-modernbert-base f7481e6055501a30fb19d090657df9ec1f79ab2c

# check
for f in results/encoders/evb/selector.pt results/encoders/rrevb2/selector.pt data/test/spans.json data/lme/spans.json; do
    [ -s "$f" ] || { echo "missing: $f (git lfs pull; is it pushed?)"; exit 1; }
done
[ "$(stat -c %s results/encoders/rrevb2/selector.pt)" -gt 1000000 ] \
    || { echo "results/encoders/*/selector.pt are LFS pointers: run git lfs pull"; exit 1; }
echo "setup done. Next: bash run_benchmarks.sh"
