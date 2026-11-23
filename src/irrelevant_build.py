#!/usr/bin/env python3
"""Stage 2, step 2: AI labels -> manual check -> the three irrelevant condition files.

Each round NN has three files in data/review/irrelevant/:

  round_NN_tasks.jsonl      blind tasks (written by this pipeline)
  round_NN_ai_labels.jsonl  one label per task, written by Codex (GPT-6.1 sol) following
                            docs/irrelevant_codex_annotation.md
  round_NN_check.xlsx       written by THIS script once the AI labels are complete and
                            valid; a person marks every AI label ok, or wrong + a
                            corrected label (docs/irrelevant_manual_check_guide.md)

Final label = the AI label if the checker marked it ok, the corrected label if wrong.
The human decision is final. Each (source, level) item then resolves to:

  accepted        highest-ranked candidate whose final label the level accepts
                  (levels.<level>.accept_relations in configs/irrelevant_levels.yaml)
  awaiting_ai     its candidate's task has no AI label yet
  awaiting_check  AI-labelled, not yet checked
  next_round      its candidate was rejected; the next-ranked one becomes a task in the
                  next round
  exhausted       every candidate rejected; needs a hand-picked passage

Every run does whatever is possible: writes check workbooks for rounds whose AI labels are
complete, writes the next round's tasks for rejected items, and, once every item is
accepted, writes data/processed/irrelevant_{random,topical}_{dev,test}.jsonl.
Exits 1 while work remains, 2 if an input file has problems that must be fixed.

Usage:
    python src/irrelevant_build.py                 # do the next step(s)
    python src/irrelevant_build.py --status-only   # report, write nothing
    python src/irrelevant_build.py --manual-round  # one workbook with every remaining
                                                   # candidate of each open item, labelled
                                                   # directly by a person (no Codex)
    python src/irrelevant_build.py --draft         # rank-1 candidates ignoring annotation,
                                                   # into data/stage2/draft/ (pipeline
                                                   # testing only; never final)
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, load_config, read_jsonl, resolve, write_jsonl  # noqa: E402
from irrelevant_common import (  # noqa: E402
    CHECK_COLUMNS, HUMAN_COLUMNS, LEVELS, MANUAL_COLUMNS, MANUAL_HUMAN_COLUMNS, load_groups,
    make_variant, read_workbook, round_files, round_path, task_record, write_tasks,
    write_workbook,
)

CHECK_INSTRUCTIONS = [
    "Each row is one candidate passage that Codex (GPT-6.1 sol) has labelled (ai_relation, ai_rationale).",
    "Read the question and the candidate passage, then decide whether the AI label is right.",
    "human_check = ok      if the AI label is right.",
    "human_check = wrong   if it is not; then put the right label in corrected_relation.",
    "Put your initials in 'checker'. 'notes' is optional.",
    "Leave human_check blank if unsure; the row stays pending.",
    "Edit only the yellow columns. Full guide: docs/irrelevant_manual_check_guide.md",
    "When done, save and run: ./.venv/bin/python src/irrelevant_build.py",
]


# --------------------------------------------------------------------------------------
# Reading the annotation files
# --------------------------------------------------------------------------------------

def load_candidates(cfg) -> List[Dict[str, Any]]:
    path = resolve(cfg["outputs"]["candidates"])
    if not os.path.exists(path):
        sys.exit("ERROR: no candidates file. Run: python src/irrelevant_candidates.py")
    return read_jsonl(path)


def load_annotation(cfg) -> Dict[str, Any]:
    """Everything recorded so far, per review_id, plus a list of problems to fix."""
    relations = set(cfg["relations"])
    checks_ok = set(cfg["annotation"]["check_values"])
    rounds = round_files(resolve(cfg["outputs"]["review_dir"]))
    task_round: Dict[str, int] = {}
    tasks: Dict[int, List[Dict[str, Any]]] = {}
    ai: Dict[str, Dict[str, Any]] = {}
    check: Dict[str, Dict[str, Any]] = {}
    ai_complete: Dict[int, bool] = {}
    problems: List[str] = []

    for n, files in rounds.items():
        if "tasks" not in files:
            problems.append(f"round {n}: labels or check sheet without a tasks file")
            continue
        tasks[n] = read_jsonl(files["tasks"])
        ids = [t["review_id"] for t in tasks[n]]
        id_set = set(ids)
        for rid in ids:
            if rid in task_round:
                problems.append(f"{rid} is a task in round {task_round[rid]} and round {n}")
            task_round[rid] = n

        # -- AI labels ------------------------------------------------------------------
        seen = set()
        if "ai" in files:
            with open(files["ai"], encoding="utf-8") as fh:
                for lineno, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    where = f"round {n} AI labels line {lineno}"
                    try:
                        obj = json.loads(line)
                    except json.JSONDecodeError:
                        problems.append(f"{where}: not valid JSON")
                        continue
                    rid, rel = obj.get("review_id"), obj.get("ai_relation")
                    if rid not in id_set:
                        problems.append(f"{where}: review_id {rid!r} is not a task in this round")
                    elif rid in seen:
                        problems.append(f"{where}: {rid} labelled twice")
                    elif rel not in relations:
                        problems.append(f"{where}: {rid} has unknown ai_relation {rel!r}")
                    else:
                        seen.add(rid)
                        ai[rid] = {"relation": rel,
                                   "rationale": str(obj.get("ai_rationale", "")).strip(),
                                   "annotator": str(obj.get("annotator", "")).strip(),
                                   "round": n}
        ai_complete[n] = len(seen) == len(id_set)

        # -- manual check ---------------------------------------------------------------
        if "check" in files:
            for row in read_workbook(files["check"]):
                rid = row.get("review_id", "")
                if rid not in id_set:
                    if rid:
                        problems.append(f"round {n} check sheet: {rid} is not a task in this round")
                    continue
                if rid in ai and row.get("ai_relation") != ai[rid]["relation"]:
                    problems.append(f"round {n} check sheet: {rid} shows ai_relation "
                                    f"{row.get('ai_relation')!r} but the AI label file says "
                                    f"{ai[rid]['relation']!r}; the AI labels changed after "
                                    f"the sheet was made")
                    continue
                hc, corr = row.get("human_check", ""), row.get("corrected_relation", "")
                if not hc:
                    continue
                if hc not in checks_ok:
                    problems.append(f"round {n} check sheet: {rid} human_check {hc!r} "
                                    f"(use {sorted(checks_ok)})")
                    continue
                if hc == "wrong" and corr not in relations:
                    problems.append(f"round {n} check sheet: {rid} marked wrong but "
                                    f"corrected_relation is {corr!r}")
                    continue
                if hc == "wrong" and corr == ai.get(rid, {}).get("relation"):
                    problems.append(f"round {n} check sheet: {rid} marked wrong but "
                                    f"corrected_relation equals the AI label")
                    continue
                if hc == "ok" and corr and corr != ai.get(rid, {}).get("relation"):
                    problems.append(f"round {n} check sheet: {rid} marked ok but has a "
                                    f"different corrected_relation {corr!r}")
                    continue
                check[rid] = {"human_check": hc, "corrected_relation": corr or None,
                              "checker": row.get("checker", ""),
                              "notes": row.get("notes", ""), "round": n}

    # -- manual rounds: a person labels candidates directly ------------------------------
    # A manual sheet may also cover candidates already AI-labelled in an earlier round
    # whose check sheet was not filled; the manual label then counts as the check.
    manual_rounds = {n for n, f in rounds.items() if "manual" in f}
    relations_ok = set(cfg["relations"])
    for n in sorted(manual_rounds):
        ai_complete[n] = True  # no AI labels expected in a manual round
        for row in read_workbook(rounds[n]["manual"]):
            rid, rel = row.get("review_id", ""), row.get("relation", "")
            if not rid:
                continue
            if rid not in task_round:
                problems.append(f"round {n} manual sheet: {rid} is not a task in any round")
                continue
            if not rel:
                continue
            if rel not in relations_ok:
                problems.append(f"round {n} manual sheet: {rid} has unknown relation {rel!r}")
                continue
            prev = check.get(rid)
            entry = {"checker": row.get("labeller", ""), "notes": row.get("notes", ""),
                     "round": n, "via": "manual_sheet"}
            if rid in ai:
                entry.update(human_check="ok" if rel == ai[rid]["relation"] else "wrong",
                             corrected_relation=None if rel == ai[rid]["relation"] else rel)
            else:
                entry.update(human_check="manual", manual_relation=rel,
                             corrected_relation=None)
            if prev and prev.get("via") != "manual_sheet" and \
                    final_relation_of(prev, ai.get(rid)) != rel:
                problems.append(f"{rid}: round {prev['round']} check sheet and round {n} "
                                f"manual sheet disagree; fill only one of them")
                continue
            check[rid] = entry

    return {"rounds": rounds, "tasks": tasks, "task_round": task_round, "ai": ai,
            "check": check, "ai_complete": ai_complete, "problems": problems,
            "manual_rounds": manual_rounds}


def final_relation_of(c: Dict[str, Any], a: Dict[str, Any]):
    if c["human_check"] == "manual":
        return c["manual_relation"]
    return a["relation"] if c["human_check"] == "ok" else c["corrected_relation"]


def final_relation(rid: str, ann: Dict[str, Any]):
    c = ann["check"].get(rid)
    if not c:
        return None
    return final_relation_of(c, ann["ai"].get(rid))


def resolve_items(cfg, candidates, ann) -> List[Dict[str, Any]]:
    out = []
    for item in candidates:
        accept = set(cfg["levels"][item["level"]]["accept_relations"])
        state: Dict[str, Any] = {"item": item, "status": "exhausted", "candidate": None,
                                 "final_relation": None, "rejected": []}
        for c in item["candidates"]:
            rid = c["review_id"]
            if rid not in ann["task_round"]:
                state.update(status="next_round", candidate=c)
                break
            final = final_relation(rid, ann)
            if final is None:
                if ann["task_round"][rid] in ann.get("manual_rounds", ()):
                    status = "awaiting_manual"
                elif rid not in ann["ai"]:
                    status = "awaiting_ai"
                else:
                    status = "awaiting_check"
                state.update(status=status, candidate=c)
                break
            if final in accept:
                state.update(status="accepted", candidate=c, final_relation=final)
                break
            state["rejected"].append((rid, final))
        out.append(state)
    return out


# --------------------------------------------------------------------------------------
# Writing
# --------------------------------------------------------------------------------------

def write_check_sheet(cfg, n: int, ann) -> str:
    rows = []
    for t in ann["tasks"][n]:
        a = ann["ai"][t["review_id"]]
        rows.append({"review_id": t["review_id"], "split": t["split"],
                     "question": t["question"],
                     "original_passages": "\n\n".join(
                         f"[passage {i}] {p}" for i, p in enumerate(t["original_passages"], 1)),
                     "candidate_passage": t["candidate_passage"],
                     "ai_relation": a["relation"], "ai_rationale": a["rationale"]})
    path = round_path(resolve(cfg["outputs"]["review_dir"]), n, "check")
    write_workbook(path, CHECK_COLUMNS, rows,
                   {"human_check": cfg["annotation"]["check_values"],
                    "corrected_relation": list(cfg["relations"])},
                   f"Manual check of AI labels, round {n}", CHECK_INSTRUCTIONS,
                   cfg["relations"], highlight=HUMAN_COLUMNS)
    return path


MANUAL_INSTRUCTIONS = [
    "Manual round: you label the candidates yourself; there is no AI step.",
    "Rows are grouped by question. For each question, go DOWN the rows in candidate_rank order.",
    "Fill 'relation' for each row until you reach an acceptable one: related_no_answer for topical items (unrelated for random items). That passage is accepted; you can leave the remaining rows for that question blank.",
    "Do not skip a row: a blank row above blocks the ones below it.",
    "ai_relation is shown where Codex already labelled the candidate (the earlier round); your relation replaces its check.",
    "Same rule as always: torn between related_no_answer and helps_answer -> helps_answer.",
    "Put your initials in 'labeller'. Edit only the yellow columns.",
    "When done, save (Numbers: File > Export To > Excel, same name) and run: ./.venv/bin/python src/irrelevant_build.py",
]


def write_manual_round(cfg, states, groups, ann, review_dir):
    open_states = [s for s in states
                   if s["status"] in ("next_round", "awaiting_ai", "awaiting_check")]
    if not open_states:
        print("\nNo open items; nothing to put in a manual round.")
        return None
    if any(s["status"] == "awaiting_manual" for s in states):
        print(f"\nA manual round is still open (round {max(ann['manual_rounds'])}); "
              f"finish it first.")
        return None
    n = (max(ann["rounds"]) + 1) if ann["rounds"] else 1
    new_tasks, rows = [], []
    for s in sorted(open_states, key=lambda s: (s["item"]["question"].lower(),
                                                s["item"]["source_group_id"],
                                                s["item"]["level"])):
        g = groups[s["item"]["source_group_id"]]
        cands = s["item"]["candidates"]
        start = next(i for i, c in enumerate(cands)
                     if c["review_id"] == s["candidate"]["review_id"])
        for c in cands[start:]:
            rid = c["review_id"]
            if rid not in ann["task_round"]:
                new_tasks.append(task_record(rid, g["split"], g["question"], g["bodies"],
                                             c["text"]))
            rows.append({"review_id": rid, "split": g["split"], "question": g["question"],
                         "original_passages": "\n\n".join(
                             f"[passage {i}] {b.strip()}" for i, b in enumerate(g["bodies"], 1)),
                         "candidate_rank": c["rank"], "candidate_passage": c["text"].strip(),
                         "ai_relation": ann["ai"].get(rid, {}).get("relation", "")})
    write_tasks(round_path(review_dir, n, "tasks"), new_tasks)
    path = round_path(review_dir, n, "manual")
    write_workbook(path, MANUAL_COLUMNS, rows, {"relation": list(cfg["relations"])},
                   f"Manual round {n}: label candidates directly", MANUAL_INSTRUCTIONS,
                   cfg["relations"], highlight=MANUAL_HUMAN_COLUMNS)
    print(f"\nmanual round {n}: {len(open_states)} open items, {len(rows)} candidate rows "
          f"({len(new_tasks)} never labelled before)")
    return path


def build_files(cfg, states, groups, base_by_id, ann, draft: bool) -> List[str]:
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
                c = s["item"]["candidates"][0] if draft else s["candidate"]
                rid = c["review_id"]
                a, k = ann["ai"].get(rid, {}), ann["check"].get(rid, {})
                if draft:
                    status = "draft_unannotated"
                elif k.get("human_check") == "manual":
                    status = "human_labelled"
                else:
                    status = "ai_label_confirmed" if k.get("human_check") == "ok" \
                        else "ai_label_corrected"
                extra = {
                    "noise_level": level,
                    "review_id": rid,
                    "candidate_rank": c["rank"],
                    "donor_query_id": c["donor_query_id"],
                    "donor_query": c["donor_query"],
                    "donor_passage_index": c["donor_passage_index"],
                    "extension": c.get("extension"),
                    "web_url": c.get("web_url"),
                    "web_page_title": c.get("web_page_title"),
                    "selected_by": c.get("selected_by"),
                    "auto_answer_coverage": c["answer_coverage"],
                    "auto_question_overlap_words": c["question_overlap_words"],
                    "review_relation": None if draft else s["final_relation"],
                    "ai_relation": a.get("relation"),
                    "ai_rationale": a.get("rationale"),
                    "ai_annotator": a.get("annotator"),
                    "human_check": k.get("human_check"),
                    "corrected_relation": k.get("corrected_relation"),
                    "checker": k.get("checker") or None,
                    "review_round": k.get("round"),
                    "review_status": status,
                }
                for base in (base_by_id[aid] for aid in g["answer_ids"]):
                    records.append(make_variant(
                        base, cond, c["text"], s["item"]["insert_position"],
                        c["source_of_added_text"], cfg["passage_marker_regex"], seed, extra))
            path = resolve(cfg["outputs"]["condition_files"][level].format(split=split))
            if draft:
                path = os.path.join(resolve("data/stage2/draft"), os.path.basename(path))
            write_jsonl(path, records)
            written.append(path)
    return written


# --------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/irrelevant_levels.yaml")
    ap.add_argument("--status-only", action="store_true")
    ap.add_argument("--draft", action="store_true")
    ap.add_argument("--manual-round", action="store_true",
                    help="write one workbook with every remaining candidate of each open "
                         "item, for a person to label directly")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    review_dir = resolve(cfg["outputs"]["review_dir"])

    groups = load_groups(cfg)
    base_by_id = {r["answer_id"]: r for split in ("dev", "test")
                  for r in read_jsonl(resolve(cfg["base"][split]))}
    candidates = load_candidates(cfg)
    ann = load_annotation(cfg)

    if args.draft:
        states = resolve_items(cfg, candidates, ann)
        for p in build_files(cfg, states, groups, base_by_id, ann, draft=True):
            print("draft  " + os.path.relpath(p, PROJECT_ROOT))
        print("Draft files ignore annotation and must never be used as condition files.")
        return 0

    if ann["problems"]:
        print("Fix these first (nothing was written):")
        for p in ann["problems"]:
            print("  - " + p)
        return 2

    # -- check sheets for rounds whose AI labels are complete ------------------------
    for n, files in ann["rounds"].items():
        n_tasks = len(ann["tasks"].get(n, []))
        n_ai = sum(1 for t in ann["tasks"].get(n, []) if t["review_id"] in ann["ai"])
        if n in ann["manual_rounds"]:
            print(f"round {n}: manual round -> "
                  f"{os.path.relpath(files['manual'], PROJECT_ROOT)}")
        elif "ai" not in files:
            print(f"round {n}: {n_tasks} tasks waiting for AI labels -> "
                  f"{os.path.relpath(round_path(review_dir, n, 'ai'), PROJECT_ROOT)}")
        elif not ann["ai_complete"][n]:
            print(f"round {n}: AI labels cover {n_ai}/{n_tasks} tasks; finish them before "
                  f"the check sheet is made")
        elif "check" not in files and not args.status_only:
            path = write_check_sheet(cfg, n, ann)
            print(f"round {n}: AI labels complete -> wrote "
                  f"{os.path.relpath(path, PROJECT_ROOT)} for manual check")
            ann["rounds"][n]["check"] = path

    states = resolve_items(cfg, candidates, ann)
    counts = collections.Counter((s["item"]["level"], s["status"]) for s in states)
    cols = ("accepted", "awaiting_ai", "awaiting_check", "awaiting_manual", "next_round",
            "exhausted")
    print("\nStatus (items = source x level):")
    print("  " + f"{'level':<9}" + "".join(f"{c:>16}" for c in cols))
    for lv in LEVELS:
        print("  " + f"{lv:<9}" + "".join(f"{counts[(lv, c)]:>16}" for c in cols))
    if ann["check"]:
        n_chk = len(ann["check"])
        corrected = sum(1 for c in ann["check"].values() if c["human_check"] == "wrong")
        print(f"  manual check so far: {n_chk} AI labels checked, {corrected} corrected "
              f"({corrected / n_chk:.0%})")
    rejected = collections.Counter(rel for s in states for _, rel in s["rejected"])
    if rejected:
        print(f"  rejected candidates by final label: {dict(rejected)}")

    if not args.status_only:
        status_path = resolve(cfg["outputs"]["status"])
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

    # -- manual round: every remaining candidate of every open item, one workbook --------
    if args.manual_round and not args.status_only:
        path = write_manual_round(cfg, states, groups, ann, review_dir)
        if path:
            print(f"\nwrote {os.path.relpath(path, PROJECT_ROOT)} -> label it yourself, then "
                  f"run this script again (without --manual-round)")
        return 1

    # -- next round of tasks for rejected items ----------------------------------------
    nxt = [s for s in states if s["status"] == "next_round"]
    if nxt and not args.status_only:
        from irrelevant_candidates import order_tasks
        n = (max(ann["rounds"]) + 1) if ann["rounds"] else 1
        tasks = []
        for s in nxt:
            g = groups[s["item"]["source_group_id"]]
            t = task_record(s["candidate"]["review_id"], g["split"], g["question"],
                            g["bodies"], s["candidate"]["text"])
            t["_sort"] = (g["question"].lower(), g["source_group_id"])
            tasks.append(t)
        path = round_path(review_dir, n, "tasks")
        write_tasks(path, order_tasks(tasks, cfg["seed"]))
        print(f"\nwrote {os.path.relpath(path, PROJECT_ROOT)} ({len(tasks)} replacement "
              f"tasks for rejected items) -> next: Codex labels it")

    if any(s["status"] != "accepted" for s in states):
        print("\nNot every item is accepted yet; condition files were NOT written.")
        return 1
    if args.status_only:
        return 0
    for p in build_files(cfg, states, groups, base_by_id, ann, draft=False):
        print("wrote  " + os.path.relpath(p, PROJECT_ROOT))
    print("Next: python src/validate_variants.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
