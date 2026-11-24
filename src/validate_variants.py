#!/usr/bin/env python3
"""Validate evidence-condition files against the shared base dataset.

Members A, B and C each produce a condition file derived from the same 500 base records.
This enforces the contract between them, so that a broken condition file is caught now
rather than during the main sweep.

The single most important rule it enforces: **the answer is never modified**. Everything in
the experimental design rests on the answer being byte-identical across conditions, and
until now that was only a sentence in a document.

What it checks is documented in docs/variant_contract.md.

Usage:
    python src/validate_variants.py                          # every condition file found
    python src/validate_variants.py --condition irrelevant   # one condition, both splits
    python src/validate_variants.py --file data/processed/irrelevant_dev.jsonl
    python src/validate_variants.py --verbose                # print passing checks too
"""

from __future__ import annotations

import argparse
import collections
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    PROJECT_ROOT, load_config, read_jsonl, resolve, sha256_json, sha256_text,
)

MAX_SHOWN = 10


class Report:
    """Collects results so one run reports every problem, not just the first."""

    def __init__(self, verbose: bool = False):
        self.failures: List[str] = []
        self.checks = 0
        self.verbose = verbose
        self.files = 0

    def check(self, ok: bool, name: str, detail: str = "", ids: Optional[List[str]] = None):
        self.checks += 1
        if ok:
            if self.verbose:
                print(f"    PASS  {name}")
            return True
        msg = f"    FAIL  {name}"
        if detail:
            msg += f"\n            {detail}"
        if ids:
            shown = ", ".join(map(str, ids[:MAX_SHOWN]))
            more = f" (+{len(ids) - MAX_SHOWN} more)" if len(ids) > MAX_SHOWN else ""
            msg += f"\n            affected: {shown}{more}"
        print(msg)
        self.failures.append(name)
        return False

    def note(self, text: str):
        print(f"    note  {text}")


def evidence_text(record: Dict[str, Any]) -> str:
    """Concatenation of a record's evidence items, in order."""
    return "".join(item.get("text", "") for item in (record.get("evidence") or []))


def base_passage_texts(base: Dict[str, Any]) -> List[str]:
    """The original evidence split at official passage boundaries.

    Used to check that original content survived a perturbation even when new material was
    inserted *between* passages, which would break a naive whole-string containment test.
    """
    text = evidence_text(base)
    offsets = base.get("official_passage_offsets") or []
    if not offsets:
        return [text]
    return [text[s["text_start"]:s["text_end"]] for s in offsets]


# --------------------------------------------------------------------------------------

def validate_one(
    path: str,
    condition: str,
    split: str,
    base_by_id: Dict[str, Dict[str, Any]],
    cfg: Dict[str, Any],
    rep: Report,
) -> Tuple[List[Dict], List[float]]:
    """Validate a single condition file. Returns (records, added_length_ratios)."""
    rel = os.path.relpath(path, PROJECT_ROOT)
    print(f"\n  {rel}   [condition={condition} split={split}]")
    rep.files += 1

    try:
        records = read_jsonl(path)
    except ValueError as exc:
        rep.check(False, f"{rel} parses as JSONL", str(exc))
        return [], []

    spec = cfg["conditions"][condition]
    preserved = cfg["preserved_fields"]
    ann = cfg["annotation"]

    # ---- coverage -------------------------------------------------------------------
    expected_ids = {aid for aid, b in base_by_id.items() if b["split"] == split}
    got_ids = [r.get("answer_id") for r in records]
    dups = [i for i, c in collections.Counter(got_ids).items() if c > 1]
    rep.check(not dups, "no duplicate answer_id", ids=dups)

    got_set = set(got_ids)
    unknown = sorted(got_set - expected_ids)
    rep.check(not unknown, "every answer_id exists in the base dataset for this split",
              ids=unknown)
    absent = sorted(expected_ids - got_set)
    rep.check(not absent, f"all {len(expected_ids)} base records are covered",
              f"{len(absent)} missing", ids=absent)

    # ---- per-record ------------------------------------------------------------------
    answer_modified: List[str] = []
    hash_broken: List[str] = []
    field_changed: List[str] = []
    pair_link: List[str] = []
    bad_condition: List[str] = []
    bad_evidence: List[str] = []
    ev_hash: List[str] = []
    answer_as_evidence: List[str] = []
    unchanged: List[str] = []
    changed_when_not: List[str] = []
    lost_original: List[str] = []
    missing_meta: List[str] = []
    added_not_present: List[str] = []
    removed_still_present: List[str] = []
    self_sourced: List[str] = []
    bad_review: List[str] = []
    bad_annotation: List[str] = []
    wrong_split: List[str] = []
    ratios: List[float] = []

    for r in records:
        aid = r.get("answer_id")
        base = base_by_id.get(aid)
        if base is None:
            continue  # already reported as unknown

        # --- the answer must be untouched. This is the rule the whole design rests on.
        if r.get("answer") != base["answer"]:
            answer_modified.append(aid)
        if "answer_sha256" in r and r["answer_sha256"] != base["answer_sha256"]:
            hash_broken.append(aid)
        if r.get("answer") is not None and sha256_text(r["answer"]) != base["answer_sha256"]:
            if aid not in answer_modified:
                answer_modified.append(aid)

        # --- other preserved fields
        for f in preserved:
            if f == "answer":
                continue
            if f in r and r[f] != base[f]:
                field_changed.append(f"{aid}.{f}")
            if f not in r:
                field_changed.append(f"{aid}.{f} (absent)")

        if r.get("split") != split:
            wrong_split.append(aid)

        # --- traceability back to the original pair
        if r.get("base_pair_sha256") != base["pair_sha256"]:
            pair_link.append(aid)

        if r.get("condition") != condition:
            bad_condition.append(aid)

        # --- evidence well-formed
        ev = r.get("evidence")
        if not isinstance(ev, list) or not ev or not all(
                isinstance(e, dict) and isinstance(e.get("text"), str) and e["text"].strip()
                and isinstance(e.get("evidence_id"), str) for e in ev):
            bad_evidence.append(aid)
            continue
        vtext = evidence_text(r)

        if "evidence_sha256" in r and r["evidence_sha256"] != sha256_json(ev):
            ev_hash.append(aid)

        if any(e["text"].strip() == base["answer"].strip() for e in ev):
            answer_as_evidence.append(aid)

        # --- did the evidence change as the condition requires?
        btext = evidence_text(base)
        if spec["evidence_must_change"]:
            if vtext == btext:
                unchanged.append(aid)
        else:
            if vtext != btext:
                changed_when_not.append(aid)

        meta = r.get("perturbation") or {}
        for field in spec["requires"]:
            value = meta.get(field)
            if value is None or (isinstance(value, str) and not value.strip()):
                missing_meta.append(f"{aid}.{field}")
        # conditions built from reviewed material: the final review label must be one the
        # condition accepts (e.g. a "random" passage must have been labelled unrelated)
        if spec.get("accept_relations") and meta.get("review_relation") is not None \
                and meta["review_relation"] not in spec["accept_relations"]:
            bad_review.append(f"{aid}.review_relation={meta['review_relation']!r}")

        if spec["direction"] == "add":
            # original content must survive intact, passage by passage, so that inserting
            # between passages is allowed but editing or dropping them is not
            if not all(p in vtext for p in base_passage_texts(base) if p.strip()):
                lost_original.append(aid)
            added = meta.get("added_text")
            if isinstance(added, str) and added.strip() and added not in vtext:
                added_not_present.append(aid)
            src = meta.get("source_of_added_text")
            if isinstance(src, str) and src.strip() == str(base["source_id"]):
                # inserting material drawn from this item's own source is self-contamination
                self_sourced.append(aid)
            if len(btext):
                ratios.append((len(vtext) - len(btext)) / len(btext))

        elif spec["direction"] == "remove":
            removed = meta.get("removed_text")
            if isinstance(removed, str) and removed.strip() and removed in vtext:
                removed_still_present.append(aid)
            if len(vtext) >= len(btext):
                lost_original.append(aid)  # nothing actually removed

        # --- annotation fields internally consistent
        status = r.get("annotation_status")
        label = r.get("human_label")
        if status not in ann["status_values"]:
            bad_annotation.append(f"{aid}.annotation_status={status!r}")
        elif status == ann["unannotated_status"] and label is not None:
            bad_annotation.append(f"{aid}.human_label set while status is "
                                  f"{ann['unannotated_status']}")
        elif status != ann["unannotated_status"] and label not in ann["label_options"]:
            bad_annotation.append(f"{aid}.human_label={label!r}")

    # ---- report ----------------------------------------------------------------------
    rep.check(not answer_modified,
              "ANSWER TEXT UNMODIFIED (byte-identical to the base record)",
              "the experiment is invalid if the answer differs across conditions",
              ids=answer_modified)
    rep.check(not hash_broken, "answer_sha256 matches the base record", ids=hash_broken)
    rep.check(not field_changed,
              f"preserved fields unchanged ({', '.join(f for f in preserved if f != 'answer')})",
              ids=field_changed)
    rep.check(not wrong_split, f'split field is "{split}" on every record', ids=wrong_split)
    rep.check(not pair_link, "base_pair_sha256 links back to the base record", ids=pair_link)
    rep.check(not bad_condition, f'condition field is "{condition}"', ids=bad_condition)
    rep.check(not bad_evidence, "evidence well-formed and nonempty", ids=bad_evidence)
    rep.check(not ev_hash, "evidence_sha256 recomputes over the stored evidence", ids=ev_hash)
    rep.check(not answer_as_evidence, "answer is never used as its own evidence",
              ids=answer_as_evidence)

    if spec["evidence_must_change"]:
        rep.check(not unchanged, "evidence actually differs from the original",
                  "these records were not perturbed", ids=unchanged)
    else:
        rep.check(not changed_when_not, "evidence identical to the original",
                  ids=changed_when_not)

    if spec["requires"]:
        rep.check(not missing_meta,
                  f"perturbation metadata present ({', '.join(spec['requires'])})",
                  ids=missing_meta)

    if spec.get("accept_relations"):
        rep.check(not bad_review,
                  f"review label is one the condition accepts ({', '.join(spec['accept_relations'])})",
                  ids=bad_review)

    if spec["direction"] == "add":
        rep.check(not lost_original,
                  "all original passages still present verbatim (text added, none removed)",
                  ids=lost_original)
        rep.check(not added_not_present,
                  "the recorded added_text actually appears in the evidence",
                  ids=added_not_present)
        rep.check(not self_sourced,
                  "added text is not drawn from the item's own source",
                  ids=self_sourced)
    elif spec["direction"] == "remove":
        rep.check(not removed_still_present,
                  "the recorded removed_text is absent from the evidence",
                  ids=removed_still_present)
        rep.check(not lost_original, "evidence is shorter than the original",
                  ids=lost_original)

    rep.check(not bad_annotation, "annotation fields internally consistent",
              ids=bad_annotation)

    return records, ratios


# --------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/variants.yaml")
    ap.add_argument("--condition", help="validate only this condition")
    ap.add_argument("--file", action="append", default=[],
                    help="validate a specific file (repeatable); implies its condition "
                         "and split from the filename unless --condition is given")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    rep = Report(verbose=args.verbose)

    print("=" * 78)
    print("Evidence-condition (variant) validation")
    print("=" * 78)

    # ---- base dataset -----------------------------------------------------------------
    base_by_id: Dict[str, Dict[str, Any]] = {}
    for split, rel in cfg["base"].items():
        p = resolve(rel)
        if not os.path.exists(p):
            print(f"\nERROR: base dataset missing: {rel}")
            print("Run: python src/prepare_base_data.py --config configs/data_prep.yaml")
            return 1
        for r in read_jsonl(p):
            base_by_id[r["answer_id"]] = r
    print(f"\nbase dataset: {len(base_by_id)} records "
          f"({sum(1 for b in base_by_id.values() if b['split'] == 'dev')} dev / "
          f"{sum(1 for b in base_by_id.values() if b['split'] == 'test')} test)")

    # ---- which files to check ---------------------------------------------------------
    targets: List[Tuple[str, str, str]] = []  # (path, condition, split)
    if args.file:
        for f in args.file:
            p = resolve(f)
            if not os.path.exists(p):
                print(f"\nERROR: no such file: {f}")
                return 1
            stem = os.path.basename(p).rsplit(".", 1)[0]
            cond, _, split = stem.rpartition("_")
            cond = args.condition or cond
            if cond not in cfg["conditions"]:
                print(f"\nERROR: cannot tell which condition {f} is. "
                      f"Pass --condition (one of: {', '.join(cfg['conditions'])}).")
                return 1
            targets.append((p, cond, split))
    else:
        conditions = [args.condition] if args.condition else list(cfg["conditions"])
        for cond in conditions:
            if cond not in cfg["conditions"]:
                print(f"\nERROR: unknown condition {cond!r}. "
                      f"Known: {', '.join(cfg['conditions'])}")
                return 1
            for split in ("dev", "test"):
                name = cfg["file_pattern"].format(condition=cond, split=split)
                p = resolve(os.path.join(cfg["processed_dir"], name))
                if os.path.exists(p):
                    targets.append((p, cond, split))

    if not targets:
        print("\nNo condition files found yet.")
        print("Expected at " + os.path.join(cfg["processed_dir"],
                                            cfg["file_pattern"].format(
                                                condition="<condition>", split="<split>")))
        print("Conditions: " + ", ".join(
            f"{c} ({s.get('owner', '?')})" for c, s in cfg["conditions"].items()))
        print("\nNothing to validate — this is expected before B and C have produced files.")
        return 0

    # ---- validate ---------------------------------------------------------------------
    all_ratios: Dict[str, List[float]] = {}
    seen: Dict[str, List[str]] = collections.defaultdict(list)
    for path, cond, split in targets:
        _, ratios = validate_one(path, cond, split, base_by_id, cfg, rep)
        if ratios:
            all_ratios.setdefault(cond, []).extend(ratios)
        seen[cond].append(split)

    # ---- cross-file --------------------------------------------------------------------
    print("\n  [across conditions]")
    lp = cfg["length_policy"]
    for cond, ratios in sorted(all_ratios.items()):
        rs = sorted(ratios)
        med = rs[len(rs) // 2]
        out = sum(1 for x in rs
                  if x < lp["added_ratio_expected_min"] or x > lp["added_ratio_expected_max"])
        rep.note(f"{cond}: added length ratio min={rs[0]:.2f} median={med:.2f} "
                 f"max={rs[-1]:.2f}; {out}/{len(rs)} outside the expected band "
                 f"[{lp['added_ratio_expected_min']}, {lp['added_ratio_expected_max']}] "
                 f"(reported, not enforced)")

    incomplete = {c: s for c, s in seen.items() if sorted(s) != ["dev", "test"]}
    if incomplete:
        for c, s in incomplete.items():
            rep.note(f"{c}: only {', '.join(s)} present — the other split is not written yet")

    missing_conditions = [c for c in cfg["conditions"] if c not in seen]
    if missing_conditions:
        rep.note("no files yet for: " + ", ".join(
            f"{c} (owner {cfg['conditions'][c].get('owner', '?')})"
            for c in missing_conditions))

    # ---- verdict ------------------------------------------------------------------------
    print("\n" + "=" * 78)
    if rep.failures:
        print(f"VARIANT VALIDATION FAILED — {len(rep.failures)} of {rep.checks} checks "
              f"failed across {rep.files} file(s):")
        for f in dict.fromkeys(rep.failures):
            print(f"  - {f}")
        print("These condition files must NOT be used in the sweep.")
        print("=" * 78)
        return 1
    print(f"VARIANT VALIDATION PASSED — all {rep.checks} checks passed "
          f"across {rep.files} file(s).")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
