#!/usr/bin/env bash
# Full MiniCheck pipeline for one split: score, evaluate against the frozen threshold,
# and apply the shared H1 / H2 decision rules.
#
#   bash scripts/run_minicheck_pipeline.sh                 # dev
#   bash scripts/run_minicheck_pipeline.sh --split test    # the confirmatory run
#
# Document = evidence passages only; claims = src/detector_inputs.split_sentences.
# Resumable: scoring skips responses already in the output file, so rerunning after an
# interruption continues where it stopped.
#
# The threshold is already frozen from the tuning set and is never re-tuned here. On test
# the plan allows exactly one run per detector.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python

SPLIT="dev"
while [ $# -gt 0 ]; do
  case "$1" in
    --split) shift; SPLIT="$1" ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

if [ "$SPLIT" = "test" ]; then
  echo "NOTE: the plan allows ONE test run per detector. Scoring resumes response by"
  echo "response, so repeating an interrupted run is fine; repeating a completed one is not."
  echo
fi

echo "=== 1/4  scoring $SPLIT, all four conditions, frozen chunk size ==="
$PY src/run_minicheck.py --set "$SPLIT"

if [ "$SPLIT" = "dev" ]; then
  echo "=== 2/4  tuning set (RAGTruth QA official train, dev sources excluded) ==="
  $PY src/run_minicheck.py --set tune
else
  echo "=== 2/4  tuning set: skipped, the threshold is already frozen ==="
fi

if [ "$SPLIT" = "dev" ]; then
  echo "=== 3/4  chunking sensitivity (library default 500 words) ==="
  $PY src/run_minicheck.py --set "$SPLIT" --chunk-size 500
else
  # A dev-time diagnostic, not part of the pre-registered test analysis. Running it on
  # test would double the scoring for a number nothing depends on.
  echo "=== 3/4  chunking sensitivity: skipped on $SPLIT (dev-time diagnostic) ==="
fi

echo "=== 4/4  evaluating against the frozen threshold ==="
$PY src/evaluate_minicheck.py --split "$SPLIT"

echo
echo "=== shared hypothesis tests ==="
$PY src/make_predictions.py --detector minicheck --split "$SPLIT"
$PY src/hypothesis_tests.py --label minicheck \
   --predictions "outputs/minicheck/predictions_${SPLIT}.jsonl" \
   --json "outputs/minicheck/hypotheses_${SPLIT}.json"

echo
echo "Done. Results:  outputs/minicheck/${SPLIT}_results.json"
echo "      Report:   reports/minicheck_${SPLIT}.md"
echo "      Verdicts: outputs/minicheck/hypotheses_${SPLIT}.json"
