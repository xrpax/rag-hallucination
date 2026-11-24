#!/usr/bin/env python3
"""Validate the prepared base dataset.

Independent of prepare_base_data.py's in-memory state: every check re-reads the written
files and, where it matters, re-reads the official raw files to confirm that stored text is
byte-identical to the original fields.

Exits nonzero if any check fails, listing the affected IDs.

Usage:
    python src/validate_base_data.py --config configs/data_prep.yaml
    python src/validate_base_data.py --config configs/data_prep.yaml --verbose
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    PROJECT_ROOT, canonical_json, is_pure_refusal, load_config, read_jsonl,
    render_evidence_for_review, resolve, sha256_json, sha256_text, source_group_id,
)

MAX_SHOWN = 10  # how many offending IDs to print per failure


class Report:
    """Collects pass/fail/notes so that one run reports every problem, not just the first."""

    def __init__(self, verbose: bool = False):
        self.failures: List[str] = []
        self.checks = 0
        self.verbose = verbose

    def check(self, ok: bool, name: str, detail: str = "", ids: List[str] | None = None):
        self.checks += 1
        if ok:
            if self.verbose:
                print(f"  PASS  {name}")
            return True
        msg = f"  FAIL  {name}"
        if detail:
            msg += f"\n          {detail}"
        if ids:
            shown = ", ".join(map(str, ids[:MAX_SHOWN]))
            more = f" (+{len(ids) - MAX_SHOWN} more)" if len(ids) > MAX_SHOWN else ""
            msg += f"\n          affected: {shown}{more}"
        print(msg)
        self.failures.append(name)
        return False

    def note(self, text: str):
        print(f"  note  {text}")


REQUIRED_FIELDS: Dict[str, type | tuple] = {
    "answer_id": str,
    "official_response_id": str,
    "source_id": str,
    "source_group_id": str,
    "split": str,
    "official_split": str,
    "question": str,
    "answer": str,
    "evidence": list,
    "official_annotations": dict,
    "answer_sha256": str,
    "evidence_sha256": str,
    "pair_sha256": str,
    "answer_char_count": int,
    "evidence_char_count": int,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_prep.yaml")
    ap.add_argument("--verbose", action="store_true", help="print passing checks too")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]
    rep = Report(verbose=args.verbose)

    print("=" * 78)
    print("Base dataset validation")
    print("=" * 78)

    # --- load -------------------------------------------------------------------------
    paths = {k: resolve(out[k]) for k in
             ("base_dev", "base_test", "original_dev", "original_test", "review_csv", "manifest")}
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        print(f"  FAIL  outputs present\n          missing: {missing}")
        print("\nRun: python src/prepare_base_data.py --config configs/data_prep.yaml")
        return 1

    base = {"dev": read_jsonl(paths["base_dev"]), "test": read_jsonl(paths["base_test"])}
    orig = {"dev": read_jsonl(paths["original_dev"]), "test": read_jsonl(paths["original_test"])}
    all_base = base["dev"] + base["test"]

    # ================================ COUNTS ==========================================
    print("\n[counts]")
    for sp in ("dev", "test"):
        want = cfg["targets"][sp]
        rep.check(len(base[sp]) == want, f"base_{sp} has exactly {want} records",
                  f"found {len(base[sp])}")
        rep.check(len(orig[sp]) == len(base[sp]),
                  f"original_{sp} has one record per base record",
                  f"base={len(base[sp])} original={len(orig[sp])}")
        b_ids = [r["answer_id"] for r in base[sp]]
        o_ids = [r["answer_id"] for r in orig[sp]]
        rep.check(b_ids == o_ids, f"original_{sp} answer_ids match base order exactly")

    # class balance, when the config asks for per-class targets
    per_class = cfg["targets"].get("per_class")
    if per_class:
        for sp in ("dev", "test"):
            got = collections.Counter(
                "hallucinated" if r.get("official_has_hallucination") else "clean"
                for r in base[sp])
            want = per_class[sp]
            rep.check(all(got[c] == want.get(c, 0) for c in ("hallucinated", "clean")),
                      f"base_{sp} class balance is exactly {want}",
                      f"found hallucinated={got['hallucinated']} clean={got['clean']}")

    # pure refusals excluded, when the config asks for it
    elig = cfg["eligibility"]
    if elig.get("exclude_pure_refusals"):
        refusals = [r["answer_id"] for r in all_base
                    if is_pure_refusal(r["answer"], elig.get("pure_refusal_texts") or [])]
        rep.check(not refusals, "no pure-refusal answers in the dataset", ids=refusals)

    # ========================= IDENTITY AND LEAKAGE ===================================
    print("\n[identity and leakage]")
    ids = [r["answer_id"] for r in all_base]
    dup_ids = [i for i, c in collections.Counter(ids).items() if c > 1]
    rep.check(not dup_ids, "answer_id globally unique", ids=dup_ids)

    resp_ids = [r["official_response_id"] for r in all_base]
    dup_resp = [i for i, c in collections.Counter(resp_ids).items() if c > 1]
    rep.check(not dup_resp, "no official response selected twice", ids=dup_resp)

    groups = {sp: {r["source_group_id"] for r in base[sp]} for sp in ("dev", "test")}
    overlap = sorted(groups["dev"] & groups["test"])
    rep.check(not overlap, "no source_group_id occurs in both dev and test", ids=overlap)

    src_overlap = sorted({r["source_id"] for r in base["dev"]} &
                         {r["source_id"] for r in base["test"]})
    rep.check(not src_overlap, "no source_id occurs in both dev and test", ids=src_overlap)

    ev_dev = {r["evidence_sha256"]: r["answer_id"] for r in base["dev"]}
    ev_test = {r["evidence_sha256"]: r["answer_id"] for r in base["test"]}
    ev_cross = sorted(set(ev_dev) & set(ev_test))
    rep.check(not ev_cross, "no identical evidence content across splits",
              ids=[f"{ev_dev[h]}~{ev_test[h]}" for h in ev_cross])

    pair_dev = {r["pair_sha256"]: r["answer_id"] for r in base["dev"]}
    pair_test = {r["pair_sha256"]: r["answer_id"] for r in base["test"]}
    pair_cross = sorted(set(pair_dev) & set(pair_test))
    rep.check(not pair_cross, "no identical answer-evidence pair across splits",
              ids=[f"{pair_dev[h]}~{pair_test[h]}" for h in pair_cross])

    pair_dups = [i for i, c in collections.Counter(r["pair_sha256"] for r in all_base).items()
                 if c > 1]
    rep.check(not pair_dups, "no duplicate answer-evidence pair within the dataset",
              ids=pair_dups)

    # ============================== INTEGRITY =========================================
    print("\n[integrity: schema and content]")
    bad_fields: List[str] = []
    empty_answer: List[str] = []
    empty_evidence: List[str] = []
    for r in all_base:
        for field, typ in REQUIRED_FIELDS.items():
            if field not in r or not isinstance(r[field], typ):
                bad_fields.append(f"{r.get('answer_id', '?')}.{field}")
        if not str(r.get("answer", "")).strip():
            empty_answer.append(r["answer_id"])
        ev = r.get("evidence") or []
        if not ev or not all(str(e.get("text", "")).strip() for e in ev) \
                or not all(isinstance(e.get("evidence_id"), str) for e in ev):
            empty_evidence.append(r["answer_id"])
    rep.check(not bad_fields, "required fields present with valid types", ids=bad_fields)
    rep.check(not empty_answer, "answers nonempty", ids=empty_answer)
    rep.check(not empty_evidence, "evidence nonempty and well-formed", ids=empty_evidence)

    # question may be null per schema, but for RAGTruth QA it must be a real question
    no_q = [r["answer_id"] for r in all_base
            if r["question"] is not None and not str(r["question"]).strip()]
    rep.check(not no_q, "question present (never blank-but-not-null)", ids=no_q)

    # --- split policy -------------------------------------------------------------
    split_map = cfg["split_mapping"]
    wrong_split = [r["answer_id"] for r in all_base
                   if split_map.get(r["official_split"]) != r["split"]]
    rep.check(not wrong_split,
              f"official split mapping respected ({split_map})", ids=wrong_split)
    dev_from_test = [r["answer_id"] for r in base["dev"] if r["official_split"] != "train"]
    test_from_train = [r["answer_id"] for r in base["test"] if r["official_split"] != "test"]
    rep.check(not dev_from_test, "no official test example used for development",
              ids=dev_from_test)
    rep.check(not test_from_train, "no official training example reassigned to test",
              ids=test_from_train)

    # ===================== INTEGRITY AGAINST THE RAW FILES ============================
    print("\n[integrity: exact match against official raw files]")
    raw_paths = [resolve(cfg["paths"]["response_jsonl"]),
                 resolve(cfg["paths"]["source_info_jsonl"])]
    absent = [p for p in raw_paths if not os.path.exists(p)]
    if absent:
        # A fresh clone has the processed dataset but not the 36 MB raw corpus. That is a
        # normal state for members B and C, so say what to do instead of crashing.
        print("  SKIP  the official raw corpus is not present, so the checks that compare")
        print("        stored text against the original fields cannot run.")
        for p in absent:
            print(f"          missing: {os.path.relpath(p, PROJECT_ROOT)}")
        print("        To run the full validation:  bash scripts/download_ragtruth.sh")
        print("        Every other check below still runs.")
        raw_resp, raw_src = {}, {}
        rep.note("raw-corpus comparison skipped (see above) — this run is NOT a complete "
                 "verification of the dataset.")
    else:
        raw_resp = {r["id"]: r for r in read_jsonl(raw_paths[0])}
        raw_src = {s["source_id"]: s for s in read_jsonl(raw_paths[1])}

    raw_available = not absent
    missing_raw, answer_mismatch, evidence_mismatch = [], [], []
    question_mismatch, model_mismatch, annot_mismatch, group_mismatch = [], [], [], []
    for r in (all_base if raw_available else []):
        rr = raw_resp.get(r["official_response_id"])
        if rr is None:
            missing_raw.append(r["answer_id"])
            continue
        src = raw_src.get(rr["source_id"])
        if src is None:
            missing_raw.append(r["answer_id"])
            continue
        si = src["source_info"]
        if r["answer"] != rr["response"]:
            answer_mismatch.append(r["answer_id"])
        if len(r["evidence"]) != 1 or r["evidence"][0]["text"] != si["passages"]:
            evidence_mismatch.append(r["answer_id"])
        if r["question"] != si["question"]:
            question_mismatch.append(r["answer_id"])
        if r["generating_model"] != rr.get("model"):
            model_mismatch.append(r["answer_id"])
        if r["official_annotations"]["labels"] != (rr.get("labels") or []):
            annot_mismatch.append(r["answer_id"])
        if r["source_group_id"] != source_group_id(si["question"], si["passages"]):
            group_mismatch.append(r["answer_id"])

    if raw_available:
        rep.check(not missing_raw, "every selected record resolves in the raw files",
                  ids=missing_raw)
        rep.check(not answer_mismatch, "answer text byte-identical to official response",
                  ids=answer_mismatch)
        rep.check(not evidence_mismatch,
                  "evidence text byte-identical to official source_info.passages",
                  ids=evidence_mismatch)
        rep.check(not question_mismatch, "question byte-identical to official question",
                  ids=question_mismatch)
        rep.check(not model_mismatch, "generating_model matches official model",
                  ids=model_mismatch)
        rep.check(not annot_mismatch, "official annotations preserved verbatim",
                  ids=annot_mismatch)
        rep.check(not group_mismatch, "source_group_id recomputes from source content",
                  ids=group_mismatch)

    # never use the answer itself as evidence
    answer_as_evidence = [r["answer_id"] for r in all_base
                          if any(e["text"].strip() == r["answer"].strip() for e in r["evidence"])]
    rep.check(not answer_as_evidence, "answer is never used as its own evidence",
              ids=answer_as_evidence)

    # --- hashes -----------------------------------------------------------------------
    print("\n[integrity: hashes and counts recompute]")
    h_ans, h_ev, h_pair, c_ans, c_ev = [], [], [], [], []
    for r in all_base:
        if r["answer_sha256"] != sha256_text(r["answer"]):
            h_ans.append(r["answer_id"])
        if r["evidence_sha256"] != sha256_json(r["evidence"]):
            h_ev.append(r["answer_id"])
        if r["pair_sha256"] != sha256_json({"answer": r["answer"], "evidence": r["evidence"]}):
            h_pair.append(r["answer_id"])
        if r["answer_char_count"] != len(r["answer"]):
            c_ans.append(r["answer_id"])
        if r["evidence_char_count"] != sum(len(e["text"]) for e in r["evidence"]):
            c_ev.append(r["answer_id"])
    rep.check(not h_ans, "answer_sha256 recomputes", ids=h_ans)
    rep.check(not h_ev, "evidence_sha256 recomputes", ids=h_ev)
    rep.check(not h_pair, "pair_sha256 recomputes", ids=h_pair)
    rep.check(not c_ans, "answer_char_count correct", ids=c_ans)
    rep.check(not c_ev, "evidence_char_count correct", ids=c_ev)

    # --- passage offsets are consistent with the stored text --------------------------
    off_bad = []
    for r in all_base:
        text = r["evidence"][0]["text"]
        for seg in r.get("official_passage_offsets") or []:
            if text[seg["marker_start"]:seg["text_start"]] != seg["marker"]:
                off_bad.append(r["answer_id"])
                break
            if not (0 <= seg["marker_start"] < seg["text_start"] <= seg["text_end"] <= len(text)):
                off_bad.append(r["answer_id"])
                break
    rep.check(not off_bad, "official_passage_offsets align with stored evidence text",
              ids=off_bad)

    # ===================== ORIGINAL CONDITION MATCHES BASE ============================
    print("\n[original condition]")
    content_fields = ["answer_id", "official_response_id", "source_id", "source_group_id",
                      "split", "official_split", "question", "answer", "evidence",
                      "answer_sha256", "evidence_sha256", "pair_sha256",
                      "answer_char_count", "evidence_char_count"]
    mismatch, bad_cond, bad_label, bad_status = [], [], [], []
    for sp in ("dev", "test"):
        by_id = {r["answer_id"]: r for r in base[sp]}
        for o in orig[sp]:
            b = by_id.get(o["answer_id"])
            if b is None:
                mismatch.append(o["answer_id"])
                continue
            if any(canonical_json(o.get(f)) != canonical_json(b.get(f)) for f in content_fields):
                mismatch.append(o["answer_id"])
            if o.get("condition") != "original":
                bad_cond.append(o["answer_id"])
            if o.get("human_label") is not None:
                bad_label.append(o["answer_id"])
            if o.get("annotation_status") != "pending":
                bad_status.append(o["answer_id"])
    rep.check(not mismatch, "original-condition content identical to base content",
              ids=mismatch)
    rep.check(not bad_cond, 'condition == "original" on every record', ids=bad_cond)
    rep.check(not bad_label, "human_label is null everywhere (no official labels copied in)",
              ids=bad_label)
    rep.check(not bad_status, 'annotation_status == "pending" everywhere', ids=bad_status)

    # evidence order untouched relative to raw
    if raw_available:
        shuffled = [o["answer_id"] for sp in ("dev", "test") for o in orig[sp]
                    if o["evidence"][0]["text"]
                    != raw_src[o["source_id"]]["source_info"]["passages"]]
        rep.check(not shuffled, "original evidence not shuffled or altered", ids=shuffled)

    # =========================== REVIEW CSV ===========================================
    print("\n[human review export]")
    with open(paths["review_csv"], encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    rep.check(len(rows) == len(all_base),
              f"review CSV has one row per record ({len(all_base)})", f"found {len(rows)}")

    annot_cols = list(cfg["review_csv"]["annotation_columns"])
    expected_cols = ["answer_id", "source_id", "split", "question", "answer", "evidence"] + annot_cols
    rep.check(list(rows[0].keys()) == expected_cols if rows else False,
              "review CSV columns exactly as specified",
              f"found {list(rows[0].keys()) if rows else []}")

    nonempty_annot = [r["answer_id"] for r in rows
                      if any((r.get(c) or "").strip() for c in annot_cols)]
    rep.check(not nonempty_annot, "all human annotation fields are empty", ids=nonempty_annot)

    leaked = [c for c in (rows[0].keys() if rows else [])
              if any(k in c.lower() for k in
                     ("hallucinat", "official_annot", "label_type", "implicit_true", "span"))]
    rep.check(not leaked, "no official hallucination labels exposed in review CSV",
              f"suspicious columns: {leaked}")

    by_id_all = {r["answer_id"]: r for r in all_base}
    csv_mismatch = [r["answer_id"] for r in rows
                    if r["answer_id"] not in by_id_all
                    or r["answer"] != by_id_all[r["answer_id"]]["answer"]
                    or r["question"] != by_id_all[r["answer_id"]]["question"]
                    or r["split"] != by_id_all[r["answer_id"]]["split"]]
    rep.check(not csv_mismatch, "review CSV answer/question/split match the base records",
              ids=csv_mismatch)

    render_mismatch = [r["answer_id"] for r in rows
                       if r["answer_id"] in by_id_all
                       and r["evidence"] != render_evidence_for_review(by_id_all[r["answer_id"]])]
    rep.check(not render_mismatch, "review CSV evidence rendering reproduces deterministically",
              ids=render_mismatch)

    # =========================== MANIFEST =============================================
    print("\n[manifest]")
    with open(paths["manifest"], encoding="utf-8") as fh:
        manifest = json.load(fh)
    rep.check(manifest.get("seed") == cfg["sampling"]["seed"]
              or manifest.get("seed") is not None, "manifest records the seed")
    man_ids = set(manifest["selection"]["dev"]["official_response_ids"]) | \
        set(manifest["selection"]["test"]["official_response_ids"])
    rep.check(man_ids == set(resp_ids),
              "manifest selection matches the written datasets",
              f"manifest={len(man_ids)} files={len(set(resp_ids))}")
    rep.check(bool(manifest.get("raw_inputs")), "manifest records raw input checksums")
    rep.check(bool(manifest.get("outputs")), "manifest records output checksums")

    # ===================== INFORMATIONAL (not failures) ===============================
    print("\n[informational]")
    ans_counts = collections.Counter(r["answer_sha256"] for r in all_base)
    repeated = {h: [r["answer_id"] for r in all_base if r["answer_sha256"] == h]
                for h, c in ans_counts.items() if c > 1}
    if repeated:
        cross = {h: v for h, v in repeated.items()
                 if len({by_id_all[a]["split"] for a in v}) > 1}
        rep.note(f"repeated answer TEXT: {len(repeated)} group(s) covering "
                 f"{sum(len(v) for v in repeated.values())} records "
                 f"({len(cross)} span both splits). Reported, not removed: identical short "
                 f"answers to unrelated questions are not leakage on their own.")
        for h, v in list(repeated.items())[:5]:
            sample = by_id_all[v[0]]["answer"].replace("\n", " ")[:70]
            rep.note(f"    {v} :: \"{sample}\"")
    else:
        rep.note("no repeated answer text.")

    for sp in ("dev", "test"):
        dist = collections.Counter(str(r["official_has_hallucination"]) for r in base[sp])
        rep.note(f"{sp}: official hallucination classes {dict(dist)}")
        if len(dist) < 2:
            rep.note(f"    ** FLAG: split '{sp}' has only one official class; review needed.")
        q = collections.Counter(str(r["official_annotations"]["quality"]) for r in base[sp])
        rep.note(f"{sp}: official quality {dict(q)}")
        per_src = collections.Counter(r["source_id"] for r in base[sp])
        rep.note(f"{sp}: {len(per_src)} unique sources, max responses from one source = "
                 f"{max(per_src.values())}")

    # --- verdict ----------------------------------------------------------------------
    print("\n" + "=" * 78)
    if rep.failures:
        print(f"VALIDATION FAILED — {len(rep.failures)} of {rep.checks} checks failed:")
        for f in rep.failures:
            print(f"  - {f}")
        print("The dataset must NOT be treated as finalized.")
        print("=" * 78)
        return 1
    print(f"VALIDATION PASSED — all {rep.checks} checks passed.")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
