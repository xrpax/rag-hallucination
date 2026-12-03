#!/usr/bin/env bash
# Score everything the evaluation needs, ordered so the main result is ready first.
# Resumable: rerun after an interruption and it continues where it stopped.
# Document = evidence passages only; claims = src/detector_inputs.split_sentences.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=./.venv/bin/python
# 1. dev conditions (original, irrelevant_random, irrelevant_topical, contradictory), frozen chunk size
$PY src/run_minicheck.py --set dev
echo "DEV DONE"
# 2. tuning set (RAGTruth QA official train, dev sources excluded)
$PY src/run_minicheck.py --set tune
echo "TUNE DONE"
# 3. chunking sensitivity (library default 500 words), dev only
$PY src/run_minicheck.py --set dev --chunk-size 500
echo "ALL SCORING DONE"
