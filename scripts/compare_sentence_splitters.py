#!/usr/bin/env python3
"""Compare the two sentence splitters currently in use across our detectors.

The proposal commits to holding answer sentence boundaries fixed across pipelines. Two
different splitters are in the repo today:

  * src/detector_inputs.py `split_sentences`  -- shared module (C, 28 Nov), rule-based,
    used by HHEM and DeBERTa.
  * Minicheck/mc_common.py `split_claims`     -- nltk sent_tokenize per newline block
    (B, 29 Nov, from a branch cut before the shared module existed).

This measures how far apart they actually are, so the team can decide what to do with
numbers rather than impressions. It changes nothing.

Needs nltk (already in requirements/requirements-minicheck.txt):
    ./.venv/bin/python -m pip install nltk

Run:
    ./.venv/bin/python scripts/compare_sentence_splitters.py
    ./.venv/bin/python scripts/compare_sentence_splitters.py --split test --examples 5
"""

from __future__ import annotations

import argparse
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from common import load_config, resolve  # noqa: E402
from detector_inputs import load_records, split_sentences  # noqa: E402

_HAS_ALNUM = re.compile(r"[A-Za-z0-9]")
#: A "sentence" that is only a list marker: "3.", "a)", "iv." -- no content to verify.
_MARKER_ONLY = re.compile(r"^\s*(\d{1,3}|[A-Za-z]|[ivxlcIVXLC]{1,6})\s*[.)]\s*$")


def minicheck_split(answer: str):
    """Reimplementation of Minicheck/mc_common.py split_claims, text only."""
    from nltk.tokenize import sent_tokenize
    out = []
    for block in answer.split("\n"):
        for sent in sent_tokenize(block):
            sent = sent.strip()
            if sent and _HAS_ALNUM.search(sent):
                out.append(sent)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/detectors.yaml")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    try:
        import nltk
        for pkg in ("punkt", "punkt_tab"):
            try:
                nltk.download(pkg, quiet=True)
            except Exception:
                pass
        from nltk.tokenize import sent_tokenize  # noqa: F401
    except ImportError:
        print("ERROR: nltk is not installed. ./.venv/bin/python -m pip install nltk")
        return 2

    cfg = load_config(resolve(args.config))
    recs = load_records(cfg, "original", args.split)

    same = 0
    shared_total = nltk_total = 0
    shared_markers = nltk_markers = 0
    shared_short = nltk_short = 0
    examples = []

    for r in recs:
        a = [s["text"] for s in split_sentences(r["answer"])]
        b = minicheck_split(r["answer"])
        if a == b:
            same += 1
        elif len(examples) < args.examples and len(a) != len(b):
            examples.append((r["answer_id"], a, b))
        shared_total += len(a)
        nltk_total += len(b)
        shared_markers += sum(1 for x in a if _MARKER_ONLY.match(x))
        nltk_markers += sum(1 for x in b if _MARKER_ONLY.match(x))
        shared_short += sum(1 for x in a if len(x) < 10)
        nltk_short += sum(1 for x in b if len(x) < 10)

    n = len(recs)
    print("=" * 76)
    print(f"Sentence splitters compared on {n} '{args.split}' answers (original condition)")
    print("=" * 76)
    print(f"  identical split : {same}/{n} ({100*same/n:.0f}%)")
    print(f"  different split : {n-same}/{n} ({100*(n-same)/n:.0f}%)")
    print()
    print(f"  {'':34s} {'shared module':>14s} {'MiniCheck/nltk':>15s}")
    print(f"  {'total sentences':34s} {shared_total:>14d} {nltk_total:>15d}")
    print(f"  {'list markers only (e.g. \"3.\")':34s} {shared_markers:>14d} {nltk_markers:>15d}")
    print(f"  {'fragments under 10 characters':34s} {shared_short:>14d} {nltk_short:>15d}")

    if nltk_total:
        print(f"\n  nltk produces {nltk_total - shared_total:+d} sentences "
              f"({100*(nltk_total-shared_total)/max(1,shared_total):+.0f}%), of which "
              f"{nltk_markers} ({100*nltk_markers/nltk_total:.0f}% of its total) carry no "
              f"content.")
        print("  Why this matters beyond tidiness: MiniCheck scores a response by the "
              "MINIMUM\n  support over its claims, so a contentless claim such as \"3.\" "
              "can set the score\n  for the whole answer.")

    for aid, a, b in examples:
        print(f"\n  {aid}: shared {len(a)} sentences, nltk {len(b)}")
        sa, sb = set(a), set(b)
        for x in list(sa - sb)[:1]:
            print(f"    only shared : {x[:100]!r}")
        for x in list(sb - sa)[:2]:
            print(f"    only nltk   : {x[:100]!r}")

    print("\n" + "=" * 76)
    print("This is a measurement, not a verdict. Options are in reports/deberta_setup.md.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
