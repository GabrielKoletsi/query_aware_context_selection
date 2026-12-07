#!/bin/bash
# One-time setup of everything run_benchmarks.sh needs, on a machine with internet access (on a cluster: the login
# node). No root needed: anything missing is installed into your home directory.
#   bash setup.sh
# 1. Python >= 3.10 (if python3 is older: a standalone Python 3.12, the version the results ran on, via uv) and
#    Git LFS (if missing: the official binary, into ~/.local/bin)
# 2. the trained selector (both stages), from this repository (Git LFS)
# 3. .venv with the pinned packages (requirements.txt: torch for CUDA 12.6, transformers, flash-linear-attention, ...)
# 4. the reader (Qwen/Qwen3.5-4B) and the selector's backbone, into .hf_cache/ (~9 GB), at the revisions we used
# 5. the evaluation sets, built from their public sources (HotpotQA, LongMemEval, WikiText at the revisions we used;
#    ~1 h of CPU, ~32 GB RAM) and checked byte for byte against data/SHA256SUMS, the sets of the report
# Overrides: PYTHON=/path/to/python3 (3.10 or newer), HF_HOME=/path for the model cache.
set -eu
cd "$(dirname "$0")"
export PATH="$HOME/.local/bin:$PATH" HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
PYTHON="${PYTHON:-python3}"

# 1. tools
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
if ! git lfs version > /dev/null 2>&1; then
    LFS=3.6.1
    case "$(uname -m)" in x86_64) ARCH=amd64 ;; aarch64 | arm64) ARCH=arm64 ;;
        *) echo "no Git LFS build for $(uname -m): install Git LFS (https://git-lfs.com) and rerun"; exit 1 ;; esac
    echo "Git LFS not found: installing v$LFS into ~/.local/bin"
    t=$(mktemp -d)
    curl -fsSL "https://github.com/git-lfs/git-lfs/releases/download/v$LFS/git-lfs-linux-$ARCH-v$LFS.tar.gz" | tar -xz -C "$t"
    mkdir -p "$HOME/.local/bin" && cp "$t/git-lfs-$LFS/git-lfs" "$HOME/.local/bin/" && rm -rf "$t"
fi
echo "$(git lfs version)"

# 2. selector
git lfs install --local > /dev/null
git lfs pull

# 3. Python environment
[ -x .venv/bin/python ] || "$PYTHON" -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt

# 4. models at fixed revisions. The code loads them by name, so after each download refs/main is pointed at that
# revision: offline runs (HF_HUB_OFFLINE=1) then resolve the name to exactly these weights.
fetch() {
    .venv/bin/hf download "$1" --revision "$2" > /dev/null
    local d="$HF_HOME/hub/models--${1//\//--}"
    mkdir -p "$d/refs" && printf %s "$2" > "$d/refs/main"
    echo "$1 @ $2"
}
fetch Qwen/Qwen3.5-4B 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
fetch Alibaba-NLP/gte-reranker-modernbert-base f7481e6055501a30fb19d090657df9ec1f79ab2c

# 5. evaluation sets (skipped when they are already built and match)
if ! sha256sum --quiet -c data/SHA256SUMS > /dev/null 2>&1; then
    echo "building the evaluation sets from their public sources (scripts/build_data.sh, ~1 h)"
    bash scripts/build_data.sh
    if sha256sum --quiet -c data/SHA256SUMS; then
        echo "evaluation sets: identical to the report's (data/SHA256SUMS)"
    else
        echo "WARNING: the files above differ from the report's sets; results will not match the report exactly"
    fi
else
    echo "evaluation sets: already built, identical to the report's"
fi

# check
for f in results/encoders/evb/selector.pt results/encoders/rrevb2/selector.pt data/test/spans.json data/lme/spans.json; do
    [ -s "$f" ] || { echo "missing: $f"; exit 1; }
done
[ "$(stat -c %s results/encoders/rrevb2/selector.pt)" -gt 1000000 ] \
    || { echo "results/encoders/*/selector.pt are LFS pointers, not weights: run git lfs pull"; exit 1; }
echo "setup done. Next: bash run_benchmarks.sh"
