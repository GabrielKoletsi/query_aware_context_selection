#!/bin/bash
# Optional: how the evaluation sets were built from their public sources (setup.sh uses the prebuilt copies in the
# repository). The datasets are read at the revisions in qkvsel/data.py (REVISIONS); compare the output with
# sha256sum -c data/SHA256SUMS.
#   bash scripts/build_data.sh          (CPU only, needs internet for the downloads; ~32 GB RAM, about an hour)
# The held-out HotpotQA set (data/test) excludes the questions of the development set (data/big), so that is built
# first; the seeds are those of the report's sets.
set -eu
cd "$(dirname "$0")/.."
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}" PYTHONPATH="$PWD"
PY=.venv/bin/python
"$PY" -m qkvsel.data --download_only          # HotpotQA, WikiText (the filler text)
"$PY" -m qkvsel.lmedata --download_only       # LongMemEval-S (cleaned)

# development set (only its HotpotQA questions are used here: as the exclusion list)
"$PY" -m qkvsel.data --out data/big --lengths 65536 131072 --n 200 --tasks qa_hotpot vartrack --skip_longbench
# held-out HotpotQA set: 200 questions per length among distractor paragraphs, and their supporting-fact spans
"$PY" -m qkvsel.data --out data/test --lengths 65536 131072 --n 200 --tasks qa_hotpot --skip_longbench --seed 1 \
    --exclude "data/big/ruler_qa_hotpot_*.jsonl"
"$PY" -m qkvsel.hotpot_spans --data "data/test/ruler_qa_hotpot_*.jsonl" --out data/test/spans.json
# LongMemEval at 64k and 128k, with the evidence turns as spans
"$PY" -m qkvsel.lmedata --out data/lme
echo "data/test and data/lme rebuilt"
