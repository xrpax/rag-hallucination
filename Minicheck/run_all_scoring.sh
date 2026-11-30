#!/usr/bin/env bash
# Score everything the evaluation needs, ordered so the main result is ready first.
# Resumable: rerun after an interruption and it continues where it stopped.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python
# 1. main setting (evidence-only document): dev conditions, then the tuning set
$PY Minicheck/score.py --set dev  --doc-format evidence
$PY Minicheck/score.py --set tune --doc-format evidence
echo "MAIN SETTING DONE"
# 2. the other document format in the tuning grid
$PY Minicheck/score.py --set dev  --doc-format question_evidence
$PY Minicheck/score.py --set tune --doc-format question_evidence
echo "GRID DONE"
# 3. chunking sensitivity (library default), dev only
$PY Minicheck/score.py --set dev  --doc-format evidence --chunk-size 500
echo "ALL SCORING DONE"
