#!/usr/bin/env python3
"""Stage 2, step 2: turn review labels into the three irrelevant-evidence condition files.

Reads the ranked candidates (data/stage2/irrelevant_candidates.jsonl) and every labelled
review workbook (data/review/irrelevant/round_NN.xlsx), plus LLM-judge results and human
adjudications if they exist, and resolves each (source, level) item:

  accepted     the highest-ranked candidate whose final label is in the level's
               accept_relations (configs/irrelevant_levels.yaml)
  pending      its current candidate sits in a workbook with no label yet
  next round   its candidate was rejected; the next-ranked one goes into a new workbook
  exhausted    every candidate was rejected; needs a hand-picked passage

Final label = adjudicated label if a human adjudicated a judge disagreement, otherwise
the reviewer's label. The judge never overrides a human on its own.

When every item is accepted, it writes data/processed/irrelevant_{random,topical,
nearmiss}_{dev,test}.jsonl. Until then it writes the next review round (if any items need
one) and a status summary, and exits 1 so an incomplete state is never mistaken for done.

Usage:
    python src/irrelevant_build.py                 # status, next round, or final files
    python src/irrelevant_build.py --status-only   # report, write nothing
    python src/irrelevant_build.py --draft         # build from rank-1 candidates ignoring
                                                   # review, into data/stage2/draft/ (for
                                                   # pipeline testing only; never final)
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, load_config, read_jsonl, resolve, write_jsonl  # noqa: E402
from irrelevant_common import (  # noqa: E402
    LEVELS, REVIEW_COLUMNS, load_groups, make_variant, read_workbook,
    render_passages_for_review, round_paths, write_workbook,
)


def load_candidates(cfg) -> List[Dict[str, Any]]:
    path = resolve(cfg["outputs"]["candidates"])
    if not os.path.exists(path):
        sys.exit("ERROR: no candidates file. Run: python src/irrelevant_candidates.py")
    return read_jsonl(path)


def load_labels(cfg) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, int], List[str]]:
    """review_id -> {relation, reviewer, notes, round}; review_id -> round it appeared in;
    and a list of problems (unknown labels, duplicates) that must be fixed."""
    relations = set(cfg["relations"])
    labels: Dict[str, Dict[str, Any]] = {}
    appeared: Dict[str, int] = {}
    problems: List[str] = []
    for rnd, path in round_paths(resolve(cfg["outputs"]["review_dir"])):
        for row in read_workbook(path):
            rid = row.get("review_id", "")
            if not rid:
                continue
            if rid in appeared:
                problems.append(f"{rid} appears in round {appeared[rid]} and round {rnd}")
                continue
            appeared[rid] = rnd
            rel = row.get("relation", "")
            if rel and rel not in relations:
                problems.append(f"{rid} (round {rnd}): unknown relation {rel!r}")
                continue
            if rel:
                labels[rid] = {"relation": rel, "reviewer": row.get("reviewer", ""),
                               "notes": row.get("notes", ""), "round": rnd}
    return labels, appeared, problems


def load_judge(cfg) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, Dict[str, Any]], List[str]]:
    """Latest judge result per review_id, and human adjudications of disagreements."""
    jdir = resolve(cfg["outputs"]["judge_dir"])
    results: Dict[str, Dict[str, Any]] = {}
    rpath = os.path.join(jdir, "results.jsonl")
    if os.path.exists(rpath):
        for r in read_jsonl(rpath):
            results[r["review_id"]] = r  # later lines supersede earlier ones
    adjud: Dict[str, Dict[str, Any]] = {}
    problems: List[str] = []
    for rnd, path in round_paths(jdir, prefix="adjudication_"):
        for row in read_workbook(path):
            rid, rel = row.get("review_id", ""), row.get("adjudicated_relation", "")
            if rid and rel:
                if rel not in cfg["relations"]:
                    problems.append(f"{rid} (adjudication {rnd}): unknown relation {rel!r}")
                    continue
                adjud[rid] = {"relation": rel, "adjudicator": row.get("adjudicator", ""),
                              "notes": row.get("notes", ""), "round": rnd}
    return results, adjud, problems


def resolve_items(cfg, candidates, labels, appeared, adjud) -> List[Dict[str, Any]]:
    out = []
    for item in candidates:
        accept = set(cfg["levels"][item["level"]]["accept_relations"])
        state: Dict[str, Any] = {"item": item, "status": None, "candidate": None,
                                 "final_relation": None}
        for c in item["candidates"]:
            rid = c["review_id"]
            if rid not in appeared:
                state.update(status="next_round", candidate=c)
                break
            final = adjud.get(rid, {}).get("relation") or labels.get(rid, {}).get("relation")
            if not final:
                state.update(status="pending", candidate=c)
                break
            if final in accept:
                state.update(status="accepted", candidate=c, final_relation=final)
                break
        else:
            state["status"] = "exhausted"
        out.append(state)
    return out


def build_files(cfg, states, groups, base_by_id, labels, judge, adjud,
                draft: bool) -> List[str]:
    seed = cfg["seed"]
    by_level: Dict[str, Dict[str, Any]] = {lv: {} for lv in LEVELS}
    for s in states:
        by_level[s["item"]["level"]][s["item"]["source_group_id"]] = s
    written = []
    for level in LEVELS:
        cond = f"irrelevant_{level}"
        for split in ("dev", "test"):
            records = []
            for g in groups.values():
                if g["split"] != split:
                    continue
                s = by_level[level][g["source_group_id"]]
                c = s["candidate"] if not draft else s["item"]["candidates"][0]
                rid = c["review_id"]
                lab, j, a = labels.get(rid, {}), judge.get(rid), adjud.get(rid)
                if draft:
                    status = "draft_unreviewed"
                elif a:
                    status = "adjudicated"
                elif j and j.get("relation") == lab.get("relation"):
                    status = "judge_agreed"
                elif j:
                    status = "judge_disagreed_unadjudicated"
                else:
                    status = "human_reviewed"
                extra = {
                    "noise_level": level,
                    "review_id": rid,
                    "candidate_rank": c["rank"],
                    "donor_query_id": c["donor_query_id"],
                    "donor_query": c["donor_query"],
                    "donor_passage_index": c["donor_passage_index"],
                    "nearmiss_tier": c.get("nearmiss_tier"),
                    "auto_answer_coverage": c["answer_coverage"],
                    "auto_question_overlap_words": c["question_overlap_words"],
                    "review_relation": (None if draft else s["final_relation"]),
                    "human_relation": lab.get("relation"),
                    "reviewer": lab.get("reviewer") or None,
                    "review_round": lab.get("round"),
                    "judge_relation": j.get("relation") if j else None,
                    "judge_model": j.get("model") if j else None,
                    "judge_model_digest": j.get("model_digest") if j else None,
                    "adjudicated_relation": a.get("relation") if a else None,
                    "review_status": status,
                }
                for base in (base_by_id[aid] for aid in g["answer_ids"]):
                    records.append(make_variant(
                        base, cond, c["text"], s["item"]["insert_position"],
                        c["source_of_added_text"], cfg["passage_marker_regex"], seed, extra))
            pattern = cfg["outputs"]["condition_files"][level]
            path = resolve(pattern.format(split=split))
            if draft:
                path = os.path.join(resolve("data/stage2/draft"), os.path.basename(path))
            write_jsonl(path, records)
            written.append(path)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/irrelevant_levels.yaml")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--draft", action="store_true")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))

    groups = load_groups(cfg)
    base_by_id = {r["answer_id"]: r for split in ("dev", "test")
                  for r in read_jsonl(resolve(cfg["base"][split]))}
    candidates = load_candidates(cfg)
    labels, appeared, problems = load_labels(cfg)
    judge, adjud, jproblems = load_judge(cfg)
    problems += jproblems
    if problems:
        print("Fix these in the workbooks first:")
        for p in problems:
            print("  - " + p)
        return 2

    if args.draft:
        states = resolve_items(cfg, candidates, labels, appeared, adjud)
        for p in build_files(cfg, states, groups, base_by_id, labels, judge, adjud, draft=True):
            print("draft  " + os.path.relpath(p, PROJECT_ROOT))
        print("Draft files ignore review and must never be used as condition files.")
        return 0

    states = resolve_items(cfg, candidates, labels, appeared, adjud)
    counts = collections.Counter((s["item"]["level"], s["status"]) for s in states)
    print("Review status (items = source x level):")
    print(f"  {'level':<9} {'accepted':>9} {'pending':>8} {'next':>6} {'exhausted':>10}")
    for lv in LEVELS:
        print(f"  {lv:<9} {counts[(lv, 'accepted')]:>9} {counts[(lv, 'pending')]:>8} "
              f"{counts[(lv, 'next_round')]:>6} {counts[(lv, 'exhausted')]:>10}")
    reasons = collections.Counter(
        labels[c["review_id"]]["relation"]
        for s in states for c in s["item"]["candidates"]
        if c["review_id"] in labels and c is not s["candidate"])
    if reasons:
        print(f"  rejected candidates by label: {dict(reasons)}")
    unadjudicated = [s for s in states if s["status"] == "accepted"
                     and (j := judge.get(s["candidate"]["review_id"]))
                     and j.get("relation") != s["final_relation"]
                     and s["candidate"]["review_id"] not in adjud]
    if judge:
        print(f"  judge results: {len(judge)}; disagreements awaiting adjudication: "
              f"{len(unadjudicated)}")

    status_path = resolve(cfg["outputs"]["status"])
    if not args.status_only:
        os.makedirs(os.path.dirname(status_path), exist_ok=True)
        with open(status_path, "w", encoding="utf-8") as fh:
            json.dump({f"{lv}/{st}": n for (lv, st), n in sorted(counts.items())}, fh,
                      indent=1, sort_keys=True)

    exhausted = [s for s in states if s["status"] == "exhausted"]
    if exhausted:
        print(f"\n{len(exhausted)} item(s) rejected every candidate; they need a hand-picked "
              f"passage (add it to the candidates file) or relaxed filters:")
        for s in exhausted[:20]:
            print("  - " + s["item"]["item_id"])

    nxt = [s for s in states if s["status"] == "next_round"]
    if nxt and not args.status_only:
        rounds = round_paths(resolve(cfg["outputs"]["review_dir"]))
        n = (rounds[-1][0] + 1) if rounds else 1
        rows = []
        for s in nxt:
            g = groups[s["item"]["source_group_id"]]
            rows.append({"review_id": s["candidate"]["review_id"], "split": g["split"],
                         "question": g["question"],
                         "original_passages": render_passages_for_review(g["bodies"]),
                         "candidate_passage": s["candidate"]["text"].strip(),
                         "_sort": (g["question"].lower(), g["source_group_id"])})
        from irrelevant_candidates import REVIEW_INSTRUCTIONS, order_review_rows
        rows = order_review_rows(rows, cfg["seed"])
        path = os.path.join(resolve(cfg["outputs"]["review_dir"]), f"round_{n:02d}.xlsx")
        write_workbook(path, REVIEW_COLUMNS, rows, cfg["relations"], "relation",
                       f"Irrelevant-evidence review, round {n}", REVIEW_INSTRUCTIONS)
        print(f"\nwrote {os.path.relpath(path, PROJECT_ROOT)} ({len(rows)} rows) — "
              f"replacement candidates for rejected items")

    if any(s["status"] != "accepted" for s in states):
        print("\nNot every item is accepted yet; condition files were NOT written.")
        return 1
    if unadjudicated:
        print(f"\n{len(unadjudicated)} judge disagreement(s) are not adjudicated yet; "
              f"files are written but marked 'judge_disagreed_unadjudicated'.")
    if args.status_only:
        return 0
    for p in build_files(cfg, states, groups, base_by_id, labels, judge, adjud, draft=False):
        print("wrote  " + os.path.relpath(p, PROJECT_ROOT))
    print("Next: python src/validate_variants.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
