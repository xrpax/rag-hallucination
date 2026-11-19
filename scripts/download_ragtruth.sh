#!/usr/bin/env bash
# Download the official RAGTruth dataset files, pinned to the exact commit recorded in
# configs/data_prep.yaml. Re-running is safe: files are re-downloaded and re-verified.
#
# Usage:  bash scripts/download_ragtruth.sh
set -euo pipefail

COMMIT="c103204b9ce28d6bbad859304bf30de72b8ed8fe"
BASE="https://raw.githubusercontent.com/ParticleMedia/RAGTruth/${COMMIT}"
DEST="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/data/raw/ragtruth"

# Expected SHA-256 of the pinned files. If these stop matching, the upstream content at the
# pinned commit changed (it should not) or the download was truncated.
EXPECTED_RESPONSE="e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073"
EXPECTED_SOURCE="0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b"

mkdir -p "$DEST"

fetch () {  # fetch <remote-path> <local-name>
  echo "downloading $1"
  curl -fsSL --retry 3 -o "${DEST}/$2" "${BASE}/$1"
}

fetch "dataset/response.jsonl"    "response.jsonl"
fetch "dataset/source_info.jsonl" "source_info.jsonl"
fetch "README.md"                 "README.md"

check () {  # check <file> <expected-sha256>
  actual="$(shasum -a 256 "${DEST}/$1" | awk '{print $1}')"
  if [ "$actual" != "$2" ]; then
    echo "ERROR: checksum mismatch for $1" >&2
    echo "  expected $2" >&2
    echo "  actual   $actual" >&2
    exit 1
  fi
  echo "ok  $1  $actual"
}

check "response.jsonl"    "$EXPECTED_RESPONSE"
check "source_info.jsonl" "$EXPECTED_SOURCE"

echo "RAGTruth @ ${COMMIT} ready in data/raw/ragtruth/"
