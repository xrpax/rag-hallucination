#!/usr/bin/env bash
# Full DeBERTa pipeline: score the tuning set, freeze a threshold, score a split,
# evaluate it, and apply the frozen H1 / H2 decision rules.
#
#   bash scripts/run_deberta_pipeline.sh                  # dev, resuming what is unfinished
#   bash scripts/run_deberta_pipeline.sh --fresh          # discard tuning scores, restart
#   bash scripts/run_deberta_pipeline.sh --split test     # the confirmatory run
#
# --split test reuses the threshold already frozen from the tuning set. It never re-tunes:
# the plan allows exactly one test run per detector, with the threshold fixed beforehand.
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
SPLIT="dev"
while [ $# -gt 0 ]; do
  case "$1" in
    --fresh) FRESH="--no-resume" ;;
    --split) shift; SPLIT="$1" ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

CONDITIONS="original irrelevant_random irrelevant_topical contradictory"

if [ "$SPLIT" = "test" ] && [ -e "outputs/deberta/test" ]; then
  echo "outputs/deberta/test already exists."
  echo "The plan allows ONE test run per detector. Resuming an interrupted run is fine;"
  echo "re-running a completed one is not. Delete the directory deliberately if you are"
  echo "sure the previous run did not complete."
fi

if [ "$SPLIT" != "dev" ]; then
  # A confirmatory run must not touch the threshold. Steps 1 and 2 are skipped entirely
  # rather than relying on them being idempotent: re-running them would rewrite
  # frozen.json, and if the config or code had changed in between, the threshold could
  # move during the very run it is supposed to be fixed for.
  if [ ! -f outputs/deberta/frozen.json ]; then
    echo "ERROR: outputs/deberta/frozen.json not found."
    echo "Freeze the threshold on dev first; a test run never tunes."
    exit 1
  fi
  echo "=== 1/4  tuning set: SKIPPED (threshold already frozen) ==="
  echo "=== 2/4  threshold: SKIPPED, reusing outputs/deberta/frozen.json ==="
  echo "        tau = $($PY -c "import json;print(json.load(open('outputs/deberta/frozen.json'))['threshold'])")"
else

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
fi

echo
echo "=== 3/4  scoring $SPLIT, all four conditions ==="
$PY -u src/run_deberta.py --run "$SPLIT" --splits "$SPLIT" --conditions $CONDITIONS

echo
echo "=== 4/4  evaluating against the frozen threshold ==="
$PY src/evaluate_deberta.py --run "$SPLIT" --conditions $CONDITIONS \
   --out-prefix "outputs/deberta/$SPLIT"

echo
echo "=== 5/5  frozen hypothesis tests (shared by all three detectors) ==="
$PY src/make_predictions.py --detector deberta --split "$SPLIT"
$PY src/hypothesis_tests.py --label deberta \
   --predictions "outputs/deberta/predictions_${SPLIT}.jsonl" \
   --json "outputs/deberta/hypotheses_${SPLIT}.json"

echo
echo
echo "Done. Results: outputs/deberta/${SPLIT}_results.json, outputs/deberta/${SPLIT}_scores.csv"
echo "          Verdicts: outputs/deberta/hypotheses_${SPLIT}.json"
