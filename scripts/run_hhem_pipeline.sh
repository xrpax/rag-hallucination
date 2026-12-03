#!/usr/bin/env bash
# Full HHEM pipeline for one split, both settings (S1 per-passage, S2 joint evidence).
#
#   bash scripts/run_hhem_pipeline.sh                 # dev
#   bash scripts/run_hhem_pipeline.sh --split test    # the confirmatory run
#   bash scripts/run_hhem_pipeline.sh --split test --setting s1   # one setting only
#
# Thresholds are already frozen from the tuning set; this never re-tunes. The plan allows
# exactly one test run per detector.
#
# NOTE ON INTERRUPTIONS: run_hhem.py does not resume. A run that is stopped partway starts
# over. On CPU each setting is roughly half an hour on test, so either leave the machine
# alone (lid open, power connected) or run one condition at a time with --conditions, which
# caps what a stop can cost.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=./.venv/bin/python

SPLIT="dev"
SETTINGS="s1 s2"
while [ $# -gt 0 ]; do
  case "$1" in
    --split)   shift; SPLIT="$1" ;;
    --setting) shift; SETTINGS="$1" ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
  shift
done

CONDITIONS="original irrelevant_random irrelevant_topical contradictory"

for S in $SETTINGS; do
  OUT="outputs/hhem/${SPLIT}_${S}"
  if [ "$SPLIT" = "test" ] && [ -d "$OUT" ]; then
    echo "$OUT already exists."
    echo "The plan allows ONE test run per detector. Delete it deliberately if you are"
    echo "sure the previous run did not complete."
  fi
  PREMISE=chunk; [ "$S" = "s2" ] && PREMISE=full

  echo "=== scoring ${SPLIT} ${S} (premise=${PREMISE}) ==="
  $PY -u src/run_hhem.py --run "${SPLIT}_${S}" --splits "$SPLIT" \
      --conditions $CONDITIONS --premise "$PREMISE"

  echo "=== evaluating ${SPLIT} ${S} against the frozen threshold ==="
  $PY src/evaluate_hhem.py --setting "$S" --split "$SPLIT" --conditions $CONDITIONS

  echo "=== shared hypothesis tests, ${S} ==="
  $PY src/make_predictions.py --detector hhem --setting "$S" --split "$SPLIT"
  $PY src/hypothesis_tests.py --label "hhem-${S}" \
      --predictions "outputs/hhem/predictions_${S}_${SPLIT}.jsonl" \
      --json "outputs/hhem/hypotheses_${S}_${SPLIT}.json"
  echo
done

echo "Done. Results: outputs/hhem/${SPLIT}_<setting>_results.json"
echo "      Verdicts: outputs/hhem/hypotheses_<setting>_${SPLIT}.json"
