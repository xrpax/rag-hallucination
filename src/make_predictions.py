#!/usr/bin/env python3
"""Convert each detector's own output into the shared prediction format.

The three detectors store results differently — DeBERTa writes `answer_risk` and flags
above a threshold, MiniCheck writes a support score and flags *below* one, HHEM has two
settings. `src/hypothesis_tests.py` must not know any of that, so the direction and the
threshold are resolved here and only a binary `flagged` comes out the other side.

    python src/make_predictions.py --detector deberta --split dev
    python src/make_predictions.py --detector minicheck --split dev
    python src/make_predictions.py --detector hhem --setting s1 --split dev
    python src/make_predictions.py --all --split dev

Output: outputs/<detector>/predictions_<split>.jsonl, one line per (answer, condition):

    {"answer_id", "source_id", "condition", "flagged", "original_label"}

`original_label` is always the RAGTruth official label of the answer under ORIGINAL
evidence — never the contradictory condition's policy label, which the hypothesis tests do
not use.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, read_jsonl, resolve  # noqa: E402


def original_labels(split: str) -> Dict[str, Dict[str, Any]]:
    """answer_id -> {source_id, original_label}, straight from the base dataset."""
    rows = read_jsonl(resolve(f"data/processed/base_{split}.jsonl"))
    return {r["answer_id"]: {"source_id": r["source_id"],
                             "original_label": int(bool(r["official_has_hallucination"]))}
            for r in rows}


# --------------------------------------------------------------------------------------

def from_deberta(split: str) -> List[Dict[str, Any]]:
    """DeBERTa: answer_risk, flagged when risk >= tau."""
    tau = json.load(open(resolve("outputs/deberta/frozen.json")))["threshold"]
    rows = read_jsonl(resolve(f"outputs/deberta/{split}/answers.jsonl"))
    return [{"condition": r["condition"], "answer_id": r["answer_id"],
             "flagged": int(r["answer_risk"] >= tau)} for r in rows]


def from_hhem(split: str, setting: str) -> List[Dict[str, Any]]:
    """HHEM: answer_risk, flagged when risk >= tau. One threshold per setting."""
    fz = json.load(open(resolve(f"outputs/hhem/frozen_{setting}.json")))
    tau = fz.get("threshold") or fz.get("selected", {}).get("tau")
    rows = read_jsonl(resolve(f"outputs/hhem/{split}_{setting}/answers.jsonl"))
    return [{"condition": r["condition"], "answer_id": r["answer_id"],
             "flagged": int(r["answer_risk"] >= tau)} for r in rows]


def from_minicheck(split: str) -> List[Dict[str, Any]]:
    """MiniCheck: a SUPPORT score, so the direction is inverted — flagged when support < tau.

    Scores live one file per condition. The aggregation (min / mean over claims) and the
    refusal handling come from the frozen setup, so this reproduces exactly what
    MiniCheck's own evaluation flags, rather than re-deciding it here.
    """
    fz = json.load(open(resolve("outputs/minicheck/frozen.json")))
    sel = fz.get("selected", {})
    tau = sel["tau"]
    agg = sel.get("aggregation", "min")
    doc = sel.get("doc_format", "evidence")
    seg = fz.get("segmentation_version", "rule-v1")
    # The frozen setup fixes the chunk size; the c500 files are a sensitivity run and must
    # not be mixed in, or every condition appears twice.
    chunk = fz.get("fixed", {}).get("chunk_size_words", 1000)

    out: List[Dict[str, Any]] = []
    sdir = resolve("outputs/minicheck/scores")
    for fn in sorted(os.listdir(sdir)):
        if not fn.startswith(f"{split}_") or not fn.endswith(".jsonl"):
            continue
        if f"__{doc}__" not in fn or seg not in fn or f"__c{chunk}__" not in fn:
            continue
        cond = fn[len(split) + 1:].split("__")[0]
        for r in read_jsonl(os.path.join(sdir, fn)):
            probs = [c["prob"] for c in r["claims"]]
            if not probs:
                continue
            support = min(probs) if agg == "min" else sum(probs) / len(probs)
            out.append({"condition": cond, "answer_id": r["answer_id"],
                        "flagged": int(support < tau)})
    return out


BUILDERS = {"deberta": from_deberta, "minicheck": from_minicheck, "hhem": from_hhem}


def build(detector: str, split: str, setting: str = "s1") -> str:
    labels = original_labels(split)
    if detector == "hhem":
        raw = from_hhem(split, setting)
        out_path = resolve(f"outputs/hhem/predictions_{setting}_{split}.jsonl")
    else:
        raw = BUILDERS[detector](split)
        out_path = resolve(f"outputs/{detector}/predictions_{split}.jsonl")

    rows, missing = [], 0
    for r in raw:
        meta = labels.get(r["answer_id"])
        if meta is None:
            missing += 1
            continue
        rows.append({"answer_id": r["answer_id"], "source_id": meta["source_id"],
                     "condition": r["condition"], "flagged": int(r["flagged"]),
                     "original_label": meta["original_label"]})
    if missing:
        raise SystemExit(f"ERROR: {missing} rows have no base record for split {split}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")

    conds = sorted({r["condition"] for r in rows})
    per = {c: sum(1 for r in rows if r["condition"] == c) for c in conds}
    print(f"  {detector}{'/' + setting if detector == 'hhem' else '':<4} -> "
          f"{os.path.relpath(out_path, PROJECT_ROOT)}  {len(rows)} rows  {per}")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detector", choices=sorted(BUILDERS))
    ap.add_argument("--setting", default="s1", help="HHEM only: s1 or s2")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--all", action="store_true", help="every detector that has results")
    args = ap.parse_args()

    if not args.all and not args.detector:
        ap.error("pass --detector or --all")

    print(f"building shared prediction files for split={args.split}")
    if args.all:
        for det in ("deberta", "minicheck"):
            try:
                build(det, args.split)
            except (FileNotFoundError, KeyError) as exc:
                print(f"  {det:10s} skipped: {type(exc).__name__} {exc}")
        for st in ("s1", "s2"):
            try:
                build("hhem", args.split, st)
            except (FileNotFoundError, KeyError) as exc:
                print(f"  hhem/{st:6s} skipped: {type(exc).__name__} {exc}")
    else:
        build(args.detector, args.split, args.setting)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
