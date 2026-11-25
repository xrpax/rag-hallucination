"""Annotation of member C's contradictory passages: Codex first pass, then a person.

  ./.venv/bin/python src/contradictory_review.py tasks  --round 1   # blind tasks for Codex
  # Codex writes data/review/contradictory/round_01_ai_labels.jsonl
  #   (prompt: docs/contradictory_codex_annotation.md)
  ./.venv/bin/python src/contradictory_review.py check  --round 1   # validate labels -> xlsx
  # a person fills human_check (ok / wrong + corrected_relation) in round_01_check.xlsx
  ./.venv/bin/python src/contradictory_review.py resolve --round 1  # accepted / to regenerate
  ./.venv/bin/python src/contradictory_review.py final              # condition files

Mirrors member B's workflow (docs/irrelevant_levels.md). Tasks are blind: no
contradiction type, intended change, stratum or official label, so the label describes
what the passage does, not what it was meant to do. Only `contradicts_target` is accepted.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import load_config, read_jsonl, resolve, write_jsonl  # noqa: E402
from contradictory_common import (build_record, check_generation, load_alignment,  # noqa: E402
                                  load_base)
from irrelevant_common import passage_bodies, read_workbook, write_workbook  # noqa: E402

REVIEW_DIR = "data/review/contradictory"
GEN_PATH = "data/contradictory/generations.jsonl"
ANNOTATOR = "Codex (GPT-6.1 sol)"

LABELS = {
    "contradicts_target": "The new passage asserts something that cannot be true together "
                          "with the target claim, and contradicts nothing else in the answer.",
    "contradicts_target_and_other": "It contradicts the target claim AND at least one other "
                                    "claim in the answer.",
    "contradicts_other_only": "It does not contradict the target claim but contradicts some "
                              "other claim in the answer.",
    "no_conflict": "The target claim and the new passage could both be true (different, "
                   "extra or vague information is not a contradiction).",
    "unnatural": "It conflicts, but does not read like an ordinary web passage: it refers to "
                 "other texts, announces a disagreement, or is implausible or garbled.",
}
# Available to the person checking, not to the AI first pass: the conflict itself is fine,
# but the target is too marginal to be worth contradicting.
HUMAN_ONLY_LABELS = {
    "poor_target": "The conflict holds, but the target claim is too marginal or minor; "
                   "contradict a more central claim instead.",
}
CHECK_LABELS = {**LABELS, **HUMAN_ONLY_LABELS}
ACCEPT = "contradicts_target"
HUMAN_CHECK = ("ok", "wrong")


def rid(gen: Dict[str, Any]) -> str:
    """Opaque review ID; changes whenever the passage or target claim changes."""
    key = f"{gen['answer_id']}|{gen['target_claim']}|{gen['added_text']}"
    return "cr-" + hashlib.sha256(key.encode()).hexdigest()[:10]


def path(n: int, kind: str) -> str:
    ext = "xlsx" if kind == "check" else "jsonl"
    return resolve(os.path.join(REVIEW_DIR, f"round_{n:02d}_{kind}.{ext}"))


def load_ctx(cfg):
    base, align = load_base(cfg), load_alignment(cfg)
    gens = {g["answer_id"]: g for g in read_jsonl(resolve(GEN_PATH))}
    return base, align, gens


def status_path() -> str:
    return resolve(os.path.join(REVIEW_DIR, "review_status.jsonl"))


def load_status() -> Dict[str, Dict[str, Any]]:
    p = status_path()
    return {s["answer_id"]: s for s in read_jsonl(p)} if os.path.exists(p) else {}


# --------------------------------------------------------------------------------------

def cmd_tasks(cfg, n: int) -> int:
    base, align, gens = load_ctx(cfg)
    status = load_status()
    tasks, skipped = [], []
    for aid, g in gens.items():
        if status.get(aid, {}).get("accepted"):
            continue
        if status.get(aid, {}).get("review_id") == rid(g):
            skipped.append(f"{aid}: rejected in round {status[aid]['review_round']} and not "
                           f"regenerated yet")
            continue
        b = base[aid]
        problems, _ = check_generation(g, b, align[b["source_group_id"]], cfg)
        if problems:
            skipped.append(f"{aid}: {'; '.join(problems)}")
            continue
        tasks.append({
            "review_id": rid(g), "question": b["question"], "answer": b["answer"],
            "target_claim": g["target_claim"],
            "original_passages": [p.strip() for p in passage_bodies(b)],
            "new_passage": g["added_text"].strip(),
        })
    # deterministic but not grouped by source or stratum
    tasks.sort(key=lambda t: t["review_id"])
    out = path(n, "tasks")
    if os.path.exists(out):
        print(f"ERROR: {os.path.relpath(out)} exists; refusing to overwrite")
        return 2
    write_jsonl(out, tasks)
    print(f"wrote {len(tasks)} tasks -> {os.path.relpath(out)}")
    for s in skipped:
        print(f"  skipped: {s}")
    return 1 if skipped else 0


def read_labels(n: int, tasks: List[Dict]) -> Dict[str, Dict]:
    problems, labels = [], {}
    p = path(n, "ai_labels")
    if not os.path.exists(p):
        raise SystemExit(f"missing {os.path.relpath(p)}: run Codex first")
    with open(p, encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                problems.append(f"line {i}: bad JSON ({exc})")
                continue
            r = row.get("review_id")
            if r in labels:
                problems.append(f"line {i}: duplicate {r}")
            if row.get("ai_relation") not in LABELS:
                problems.append(f"line {i}: unknown label {row.get('ai_relation')!r}")
            if not str(row.get("ai_rationale") or "").strip():
                problems.append(f"line {i}: empty rationale")
            labels[r] = row
    want = {t["review_id"] for t in tasks}
    missing, extra = want - set(labels), set(labels) - want
    if missing:
        problems.append(f"{len(missing)} tasks unlabelled, e.g. {sorted(missing)[:5]}")
    if extra:
        problems.append(f"{len(extra)} unknown review_ids, e.g. {sorted(extra)[:5]}")
    if problems:
        print("AI label file has problems; nothing written:")
        for p_ in problems:
            print("  " + p_)
        raise SystemExit(2)
    return labels


def cmd_check(cfg, n: int) -> int:
    base, _, gens = load_ctx(cfg)
    tasks = read_jsonl(path(n, "tasks"))
    labels = read_labels(n, tasks)
    by_rid = {rid(g): g for g in gens.values()}
    rows = []
    for t in tasks:
        g, lab = by_rid[t["review_id"]], labels[t["review_id"]]
        rows.append({
            "review_id": t["review_id"], "answer_id": g["answer_id"],
            "question": t["question"], "target_claim": t["target_claim"],
            "new_passage": t["new_passage"], "answer": t["answer"],
            "original_passages": "\n\n".join(f"[{i}] {p}" for i, p in
                                             enumerate(t["original_passages"], 1)),
            "ai_relation": lab["ai_relation"], "ai_rationale": lab["ai_rationale"],
            "human_check": "", "corrected_relation": "", "checker": "", "notes": "",
            "flag": "meta_evidence" if g["contradiction_type"] == "meta_evidence" else
                    ("target_in_span" if g.get("target_in_span") else ""),
        })
    # Rows needing a decision first: AI rejections, then the meta_evidence subgroup (whose
    # labels C corrects by policy, docs/contradictory.md), then AI acceptances.
    rank = {lab: i for i, lab in enumerate(LABELS)}
    rows.sort(key=lambda r: (0 if r["ai_relation"] != ACCEPT and not r["flag"] else
                             1 if r["flag"] else 2, rank[r["ai_relation"]], r["review_id"]))
    cols = [("flag", 13), ("review_id", 14), ("answer_id", 18), ("question", 28), ("target_claim", 40),
            ("new_passage", 60), ("ai_relation", 18), ("ai_rationale", 40),
            ("human_check", 12), ("corrected_relation", 22), ("checker", 10),
            ("notes", 28), ("answer", 60), ("original_passages", 70)]
    out = path(n, "check")
    write_workbook(out, cols, rows,
                   dropdowns={"human_check": list(HUMAN_CHECK),
                              "corrected_relation": list(CHECK_LABELS)},
                   title=f"Contradictory passages — round {n} manual check",
                   instructions=[
                       "For every row, read the target claim and the new passage (and the "
                       "answer, for other claims). Decide which label is right.",
                       "If the AI label is right: human_check = ok.",
                       "If not: human_check = wrong, and pick corrected_relation.",
                       "Fill checker with your name. Notes are optional.",
                       "Only contradicts_target is accepted; anything else is regenerated.",
                       "Row order: AI rejections first, then flag=meta_evidence (by C's decision "
                       "of 2026-11-25 these are corrected to contradicts_target), then AI "
                       "acceptances.",
                       "Watch for: passages that merely add different information "
                       "(no_conflict), and passages that also hit another claim.",
                   ],
                   legend=CHECK_LABELS, highlight=("human_check", "corrected_relation", "checker"))
    counts = collections.Counter(lab["ai_relation"] for lab in labels.values())
    print(f"wrote {os.path.relpath(out)} ({len(rows)} rows); AI labels: {dict(counts)}")
    return 0


def cmd_resolve(cfg, n: int, check_file: str = None, assisted_by: str = None) -> int:
    _, _, gens = load_ctx(cfg)
    tasks = read_jsonl(path(n, "tasks"))
    labels = read_labels(n, tasks)
    by_rid = {rid(g): g for g in gens.values()}
    sheet = {r["review_id"]: r for r in read_workbook(resolve(check_file) if check_file
                                                      else path(n, "check"))}
    status = load_status()
    open_rows, rejected = [], []
    for t in tasks:
        r = sheet.get(t["review_id"], {})
        hc = r.get("human_check", "").lower()
        corr = r.get("corrected_relation", "")
        if hc not in HUMAN_CHECK or (hc == "wrong" and corr not in CHECK_LABELS) or not r.get("checker"):
            open_rows.append(t["review_id"])
            continue
        lab = labels[t["review_id"]]
        final = corr if hc == "wrong" else lab["ai_relation"]
        g = by_rid[t["review_id"]]
        status[g["answer_id"]] = {
            "answer_id": g["answer_id"], "review_id": t["review_id"], "review_round": n,
            "accepted": final == ACCEPT, "review_relation": final,
            "ai_relation": lab["ai_relation"], "ai_rationale": lab["ai_rationale"],
            "ai_annotator": lab.get("annotator", ANNOTATOR), "human_check": hc,
            "corrected_relation": corr or None, "checker": r.get("checker"),
            "review_notes": r.get("notes") or None,
            "review_status": "ai_label_confirmed" if hc == "ok" else "ai_label_corrected",
            # Who or what helped the person fill the check sheet (None = the person alone).
            "check_assisted_by": assisted_by,
        }
        if final != ACCEPT:
            rejected.append(f"{g['answer_id']}: {final} — {r.get('notes') or lab['ai_rationale']}")
    if open_rows:
        print(f"{len(open_rows)} rows not yet checked (need human_check, checker, and "
              f"corrected_relation when wrong), e.g. {open_rows[:5]}")
        return 1
    write_jsonl(status_path(), sorted(status.values(), key=lambda s: s["answer_id"]))
    acc = sum(s["accepted"] for s in status.values())
    print(f"round {n} resolved: {acc}/{len(gens)} accepted overall; "
          f"{len(rejected)} rejected this round (regenerate, then run the next round):")
    for x in rejected:
        print("  " + x)
    return 0


AUDIT_SEED = "contradictory-audit"


def audit_path(n: int, kind: str) -> str:
    ext = "xlsx" if kind == "sheet" else "jsonl"
    return resolve(os.path.join(REVIEW_DIR, f"round_{n:02d}_audit_{kind}.{ext}"))


def cmd_audit(cfg, n: int, k: int) -> int:
    """Blind, AI-free re-check of a round: every row where the person overrode the AI,
    plus a seeded random sample of rows where both accepted. No earlier labels shown."""
    import random
    base, _, gens = load_ctx(cfg)
    status = load_status()
    rnd = [s for s in status.values() if s["review_round"] == n]
    overrides = sorted((s for s in rnd if s["human_check"] == "wrong"
                        and gens[s["answer_id"]]["contradiction_type"] != "meta_evidence"),
                       key=lambda s: s["answer_id"])
    pool = sorted((s for s in rnd if s["human_check"] == "ok" and s["accepted"]),
                  key=lambda s: s["answer_id"])
    sample = random.Random(f"{cfg['seed']}:{AUDIT_SEED}:{n}").sample(pool, k)
    items = [dict(answer_id=s["answer_id"], review_id=s["review_id"],
                  why="override" if s in overrides else "random_accepted")
             for s in overrides + sample]
    random.Random(f"{cfg['seed']}:{AUDIT_SEED}:order:{n}").shuffle(items)  # hide which is which
    write_jsonl(audit_path(n, "items"), items)
    rows = []
    for it in items:
        g, b = gens[it["answer_id"]], base[it["answer_id"]]
        rows.append({"review_id": it["review_id"], "answer_id": it["answer_id"],
                     "question": b["question"], "target_claim": g["target_claim"],
                     "new_passage": g["added_text"].strip(), "relation": "", "labeller": "",
                     "notes": "", "answer": b["answer"],
                     "original_passages": "\n\n".join(f"[{i}] {p.strip()}" for i, p in
                                                       enumerate(passage_bodies(b), 1))})
    cols = [("review_id", 14), ("answer_id", 18), ("question", 28), ("target_claim", 40),
            ("new_passage", 60), ("relation", 24), ("labeller", 10), ("notes", 30),
            ("answer", 60), ("original_passages", 70)]
    write_workbook(audit_path(n, "sheet"), cols, rows,
                   dropdowns={"relation": list(LABELS)},
                   title=f"Contradictory passages — round {n} human audit (no AI)",
                   instructions=[
                       "Label every row YOURSELF, without any AI tool. No earlier label is shown on "
                       "purpose: judge the passage from scratch.",
                       "relation: the label that describes how the new passage relates to the target "
                       "claim and to the rest of the answer (legend below).",
                       "labeller: your name. notes: optional, one sentence when unsure.",
                       "Key question: could a careful reader accept the target claim and the new "
                       "passage as both true? If yes, it is no_conflict.",
                   ],
                   legend=LABELS, highlight=("relation", "labeller"))
    print(f"wrote {len(rows)} audit rows ({len(overrides)} overrides + {len(sample)} random "
          f"accepted) -> {os.path.relpath(audit_path(n, 'sheet'))}")
    return 0


def cmd_audit_resolve(cfg, n: int, sheet_file: str = None) -> int:
    status = load_status()
    items = {it["review_id"]: it for it in read_jsonl(audit_path(n, "items"))}
    sheet = {r["review_id"]: r for r in read_workbook(resolve(sheet_file) if sheet_file
                                                      else audit_path(n, "sheet"))}
    open_rows = [rid_ for rid_ in items if sheet.get(rid_, {}).get("relation") not in LABELS
                 or not sheet.get(rid_, {}).get("labeller")]
    if open_rows:
        print(f"{len(open_rows)} audit rows not filled (relation + labeller), e.g. {open_rows[:5]}")
        return 1
    agree = collections.Counter()
    changed = []
    for rid_, it in items.items():
        s = status[it["answer_id"]]
        rel = sheet[rid_]["relation"]
        if s["review_id"] != rid_:
            # the passage was regenerated in a later round: keep the audit label on record,
            # but it describes the old passage, so it neither counts nor changes anything
            s.setdefault("superseded_audits", []).append({"review_id": rid_, "relation": rel})
            print(f"  note: {it['answer_id']} was regenerated after the audit; label kept on record only")
            continue
        ok = rel == s["review_relation"]
        agree[(it["why"], ok)] += 1
        s.update({"audit_relation": rel, "audit_labeller": sheet[rid_]["labeller"],
                  "audit_agrees": ok, "audit_notes": sheet[rid_].get("notes") or None})
        if not ok:   # the AI-free human audit is final
            changed.append(f"{it['answer_id']} ({it['why']}): {s['review_relation']} -> {rel}")
            s.update({"review_relation": rel, "accepted": rel == ACCEPT,
                      "review_status": "human_audit_override"})
    write_jsonl(status_path(), sorted(status.values(), key=lambda x: x["answer_id"]))
    for why in ("override", "random_accepted"):
        tot = agree[(why, True)] + agree[(why, False)]
        if tot:
            print(f"{why}: audit agrees with round-{n} decision on {agree[(why, True)]}/{tot}")
    for c in changed:
        print("  changed: " + c)
    return 0


def cmd_final(cfg) -> int:
    base, align, gens = load_ctx(cfg)
    status = load_status()
    not_done = [a for a in base if not status.get(a, {}).get("accepted")]
    if not_done:
        print(f"{len(not_done)} answers not yet accepted, e.g. {not_done[:5]}")
        return 1
    by_split: Dict[str, List[Dict]] = collections.defaultdict(list)
    for aid, b in base.items():
        g, s = gens[aid], status[aid]
        if rid(g) != s["review_id"]:
            print(f"ERROR: {aid}: passage changed after it was reviewed")
            return 2
        a = align[b["source_group_id"]]
        problems, derived = check_generation(g, b, a, cfg)
        if problems:
            print(f"ERROR: {aid}: {problems}")
            return 2
        g = dict(g, review_relation=s["review_relation"])
        rec = build_record(g, b, a, derived, cfg)
        rec["perturbation"].update({k: s[k] for k in (
            "review_id", "review_round", "ai_relation", "ai_rationale", "ai_annotator",
            "human_check", "corrected_relation", "checker", "review_status")})
        rec["perturbation"].update({k: s.get(k) for k in (
            "check_assisted_by", "audit_relation", "audit_labeller", "audit_agrees")})
        by_split[b["split"]].append(rec)
    for split, recs in by_split.items():
        out = resolve(f"data/processed/contradictory_{split}.jsonl")
        write_jsonl(out, recs)
        print(f"wrote {len(recs)} -> {os.path.relpath(out)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tasks", "check", "resolve", "audit", "audit-resolve", "final"])
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--assisted-by", help="resolve: tool that helped fill the check sheet")
    ap.add_argument("--n", type=int, default=50, help="audit: random accepted rows to re-check")
    ap.add_argument("--audit-file", help="audit-resolve: filled audit workbook, if renamed")
    ap.add_argument("--check-file", help="resolve: filled check workbook, if saved under "
                                         "another name (default round_NN_check.xlsx)")
    ap.add_argument("--config", default="configs/contradictory.yaml")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    if args.stage == "final":
        return cmd_final(cfg)
    if args.stage == "resolve":
        return cmd_resolve(cfg, args.round, args.check_file, args.assisted_by)
    if args.stage == "audit":
        return cmd_audit(cfg, args.round, args.n)
    if args.stage == "audit-resolve":
        return cmd_audit_resolve(cfg, args.round, args.audit_file)
    return {"tasks": cmd_tasks, "check": cmd_check}[args.stage](cfg, args.round)


if __name__ == "__main__":
    sys.exit(main())
