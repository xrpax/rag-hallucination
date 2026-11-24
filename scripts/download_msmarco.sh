#!/usr/bin/env bash
# Download the MS MARCO QnA v2.1 training split, pinned to an exact Hugging Face dataset
# revision, and verify checksums. Needed only to REGENERATE stage-2 distractor candidates
# (src/irrelevant_candidates.py); reviewing and building from the committed candidates
# file does not need it. ~1.7 GB, gitignored under data/raw/.
#
# Why MS MARCO: every RAGTruth QA question is an MS MARCO query, and MS MARCO stores the
# ~10 passages Bing actually retrieved for it. RAGTruth used 3; the others are real
# retrieval output for the same question (near-miss pool), and other queries' passages
# supply the random and topical pools.
#
# Usage:  bash scripts/download_msmarco.sh
set -euo pipefail

REVISION="a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a"
BASE="https://huggingface.co/datasets/microsoft/ms_marco/resolve/${REVISION}/v2.1"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/raw/msmarco"

declare -a FILES=(
  "train-00000-of-00007.parquet c92b58a2f53fbbe3cb6a24dadeafaaa7c0cf6f231eb99b95910d6b339812cffc"
  "train-00001-of-00007.parquet 7b8feabe6fce4896f57eb27bc116c634a28b6bc28bf26a70aaa42d60c4745058"
  "train-00002-of-00007.parquet 5ecc1666b6f00c5178a862473e35565be9dc45cfdcbb8955246fb0d25187fad1"
  "train-00003-of-00007.parquet c7cfc7eac63fe85ba1bfea309e04f44d8a28fd2800a4d2e6632cba4fb9bbb413"
  "train-00004-of-00007.parquet 4f4cdc310668f4d8e0f4ce166151d2c42f2c8690fd9baa093077e9dbddd1e5fd"
  "train-00005-of-00007.parquet 7746c5633447a23708372c973e46d606783a6ce5aeb2b1f54819c1bed2f24e70"
  "train-00006-of-00007.parquet 31def634615297347937066c2728d28e6d77aa4b99723ad19f81b6ceee523416"
)

mkdir -p "$DEST"
for entry in "${FILES[@]}"; do
  name="${entry%% *}"; expected="${entry##* }"
  if [ -f "${DEST}/${name}" ] && [ "$(shasum -a 256 "${DEST}/${name}" | awk '{print $1}')" = "$expected" ]; then
    echo "ok  ${name}  (already present)"
    continue
  fi
  echo "downloading ${name}"
  curl -fsSL --retry 3 -o "${DEST}/${name}" "${BASE}/${name}"
  actual="$(shasum -a 256 "${DEST}/${name}" | awk '{print $1}')"
  if [ "$actual" != "$expected" ]; then
    echo "ERROR: checksum mismatch for ${name}" >&2
    echo "  expected ${expected}" >&2
    echo "  actual   ${actual}" >&2
    exit 1
  fi
  echo "ok  ${name}  ${actual}"
done
echo "MS MARCO v2.1 train @ ${REVISION} ready in data/raw/msmarco/"
