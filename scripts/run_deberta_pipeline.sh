#!/usr/bin/env bash
# Full DeBERTa pipeline: score the tuning set, freeze a threshold, score dev, evaluate.
#
#   bash scripts/run_deberta_pipeline.sh            # resume whatever is unfinished
#   bash scripts/run_deberta_pipeline.sh --fresh    # discard tuning scores and restart
#
# Safe to interrupt at any point. Scoring resumes from what is already on disk, and the
# guard below means a PARTIAL tuning run can never produce a frozen threshold: the
# threshold is only computed once every expected pair has been scored. A threshold quietly
# derived from half the tuning set would be invisible later and would invalidate every
# number downstream.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=./.venv/bin/python

EXPECTED_TUNE_PAIRS=85368          # 3,776 tuning responses, sentence x passage
FRESH=""
[ "${1:-}" = "--fresh" ] && FRESH="--no-resume"

echo "=== 1/4  scoring the tuning set ==="
$PY -u src/run_deberta.py --run tune --set tune $FRESH

have=$(wc -l < outputs/deberta/tune/pairs.jsonl | tr -d ' ')
if [ "$have" -lt "$EXPECTED_TUNE_PAIRS" ]; then
  echo
  echo "STOPPING: tuning is incomplete ($have / $EXPECTED_TUNE_PAIRS pairs)."
  echo "No threshold was computed, which is deliberate - a threshold from a partial"
  echo "tuning set would be wrong and hard to notice later."
  echo "Re-run this script to carry on from where it stopped."
  exit 0
fi
echo "    tuning complete: $have pairs"

echo
echo "=== 2/4  freezing the threshold (dev is not consulted) ==="
$PY src/tune_deberta.py --run tune

echo
echo "=== 3/4  scoring dev, all conditions ==="
$PY -u src/run_deberta.py --run dev --splits dev

echo
echo "=== 4/4  evaluating against the frozen threshold ==="
$PY src/evaluate_deberta.py --run dev

echo
echo "Done. Results: outputs/deberta/dev_results.json, outputs/deberta/dev_scores.csv"
