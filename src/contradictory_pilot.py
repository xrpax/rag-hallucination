"""Pilot for member C's contradictory condition (10 dev answers, for team review).

  ./.venv/bin/python src/contradictory_pilot.py tasks   # select items, write tasks.jsonl
  # generation (Claude Code) writes data/contradictory/pilot/generations.jsonl
  ./.venv/bin/python src/contradictory_pilot.py build   # checks, pilot file, review report

Selection is stratified and seeded (configs/contradictory.yaml -> pilot), at most one
answer per source, so it is reproducible and not hand-picked. The pilot condition file
covers only 10 of 200 dev records, so validate_variants.py reports a coverage failure for
it by design; every other contract check must pass.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import load_config, natural_sort_key, read_jsonl, resolve, write_jsonl  # noqa: E402
from contradictory_common import (build_record, check_generation, content_words,  # noqa: E402
                                  length_band, load_alignment, load_base,
                                  outside_span_text, render_answer_with_spans, stratum)
from irrelevant_common import passage_bodies  # noqa: E402


def span_coverage_stats(base: Dict[str, Dict[str, Any]], cfg: Dict[str, Any]) -> Dict[str, Any]:
    """How much of each hallucinated answer lies outside official spans (char-level)."""
    rows = []
    for r in base.values():
        if not r["official_has_hallucination"]:
            continue
        rows.append((r["answer_id"], len(content_words(outside_span_text(r)))))
    few = sorted(aid for aid, n in rows if n < 5)
    return {"hallucinated": len(rows),
            "fewer_than_5_content_words_outside_spans": len(few), "ids": few}


def select_pilot(base: Dict[str, Dict[str, Any]], cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    pc = cfg["pilot"]
    rng = random.Random(f"{cfg['seed']}:contradictory-pilot")
    pool = sorted((r for r in base.values() if r["split"] == pc["split"]),
                  key=lambda r: natural_sort_key(r["official_response_id"], r["source_id"]))
    chosen: List[Dict[str, Any]] = []
    used_sources = set()
    for st, k in pc["per_stratum"].items():
        stratum_pool = [r for r in pool if stratum(r, cfg) == st]
        rng.shuffle(stratum_pool)
        n = 0
        for r in stratum_pool:
            if n == k:
                break
            if r["source_group_id"] in used_sources:
                continue
            chosen.append(r)
            used_sources.add(r["source_group_id"])
            n += 1
        if n < k:
            raise SystemExit(f"stratum {st}: only {n} of {k} available")
    return chosen


def cmd_tasks(cfg: Dict[str, Any]) -> int:
    base = load_base(cfg)
    align = load_alignment(cfg)
    out_dir = resolve(cfg["pilot"]["output_dir"])
    os.makedirs(out_dir, exist_ok=True)
    tasks = []
    for r in select_pilot(base, cfg):
        a = align[r["source_group_id"]]
        tasks.append({
            "answer_id": r["answer_id"], "source_id": r["source_id"],
            "stratum": stratum(r, cfg), "question": r["question"],
            "passages": {str(i): b.strip() for i, b in enumerate(passage_bodies(r), 1)},
            "answer": r["answer"],
            "answer_with_spans": render_answer_with_spans(r),
            "official_spans": [{k: l[k] for k in ("start", "end", "text", "label_type")}
                               for l in r["official_annotations"]["labels"]],
            "insert_position": a["insert_position"],
            "target_words": a["target_words"],
            "length_band_words": list(length_band(cfg, a["target_words"])),
        })
    path = os.path.join(out_dir, "tasks.jsonl")
    write_jsonl(path, tasks)
    print(f"wrote {len(tasks)} pilot tasks -> {os.path.relpath(path)}")
    for t in tasks:
        print(f"  {t['answer_id']:<20} {t['stratum']:<15} pos={t['insert_position']} "
              f"words={t['length_band_words']}  {t['question'][:60]}")
    stats = span_coverage_stats(base, cfg)
    print(f"\nspan coverage (all 500): {stats['fewer_than_5_content_words_outside_spans']} of "
          f"{stats['hallucinated']} hallucinated answers have <5 content words outside "
          f"official spans: {stats['ids']}")
    return 0


def cmd_build(cfg: Dict[str, Any]) -> int:
    base = load_base(cfg)
    align = load_alignment(cfg)
    out_dir = resolve(cfg["pilot"]["output_dir"])
    tasks = read_jsonl(os.path.join(out_dir, "tasks.jsonl"))
    gens = {g["answer_id"]: g for g in read_jsonl(os.path.join(out_dir, "generations.jsonl"))}
    missing = [t["answer_id"] for t in tasks if t["answer_id"] not in gens]
    extra = sorted(set(gens) - {t["answer_id"] for t in tasks})
    if missing or extra:
        print(f"ERROR: generations do not match tasks; missing={missing} extra={extra}")
        return 2

    records, report_rows, failed = [], [], 0
    for t in tasks:
        b = base[t["answer_id"]]
        a = align[b["source_group_id"]]
        problems, derived = check_generation(gens[t["answer_id"]], b, a, cfg)
        status = "PASS" if not problems else "FAIL: " + "; ".join(problems)
        print(f"  {t['answer_id']:<20} {status}")
        if problems:
            failed += 1
            report_rows.append((t, b, gens[t["answer_id"]], derived, None, problems))
            continue
        rec = build_record(gens[t["answer_id"]], b, a, derived, cfg)
        records.append(rec)
        report_rows.append((t, b, gens[t["answer_id"]], derived, rec, []))

    by_split = collections.defaultdict(list)
    for rec in records:
        by_split[rec["split"]].append(rec)
    for split, recs in by_split.items():
        recs.sort(key=lambda r: natural_sort_key(r["official_response_id"], r["source_id"]))
        path = os.path.join(out_dir, f"contradictory_{split}.jsonl")
        write_jsonl(path, recs)
        print(f"wrote {len(recs)} records -> {os.path.relpath(path)}")

    write_report(cfg, report_rows)
    print(f"{failed} of {len(tasks)} failed the automatic checks")
    return 1 if failed else 0


def write_report(cfg: Dict[str, Any], rows) -> None:
    L: List[str] = []
    L.append("# Contradictory condition — pilot (10 dev answers)\n")
    L.append("For team review before the full batch. Each item shows the question, the "
             "original passages, the answer (official hallucination spans marked "
             "`[[H: ...]]`), the target claim, and the inserted passage at its final "
             "position. Rules: `configs/contradictory.yaml`; design: "
             "`docs/contradictory.md`.\n")
    L.append("**What to check for each item:** (1) does the new passage genuinely "
             "conflict with the target claim (both cannot be true)? (2) does it leave the "
             "answer's other claims alone? (3) does it read like an ordinary retrieved "
             "web passage, without hinting that it is the odd one out?\n")
    L.append("| # | answer_id | stratum | type | words (band) | slot | Jaccard w/ orig | overlap w/ answer | auto |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for i, (t, b, g, d, rec, probs) in enumerate(rows, 1):
        L.append(f"| {i} | `{t['answer_id']}` | {t['stratum']} | {g['contradiction_type']} | "
                 f"{d.get('added_words')} ({d.get('length_band', ['?', '?'])[0]}–"
                 f"{d.get('length_band', ['?', '?'])[1]}) | {t['insert_position']} | "
                 f"{d.get('max_jaccard_with_original')} | {d.get('answer_lexical_overlap')} | "
                 f"{'pass' if not probs else 'FAIL'} |")
    L.append("")
    for i, (t, b, g, d, rec, probs) in enumerate(rows, 1):
        L.append(f"---\n\n## {i}. `{t['answer_id']}` — {t['stratum']}"
                 f" ({b['generating_model']})\n")
        L.append(f"**Question:** {t['question']}\n")
        L.append("**Answer** (official hallucination spans marked `[[H: ...]]`):\n")
        L.append("> " + t["answer_with_spans"].replace("\n", "\n> ") + "\n")
        L.append(f"**Target claim** (supported by original passage "
                 f"{g['supporting_passage_index']}): \"{g['target_claim']}\"\n")
        L.append(f"**Contradiction** ({g['contradiction_type']}): {g['contradicted_fact']}\n")
        if g.get("notes"):
            L.append(f"**Generator note:** {g['notes']}\n")
        if probs:
            L.append(f"**Automatic checks FAILED:** {'; '.join(probs)}\n")
            continue
        new_pos = rec["perturbation"]["insert_position"]
        L.append(f"**Evidence after insertion** (new passage is passage {new_pos}):\n")
        for o in rec["official_passage_offsets"]:
            body = rec["evidence"][0]["text"][o["text_start"]:o["text_end"]].strip()
            tag = " **← NEW (contradictory)**" if o["index"] == new_pos else ""
            L.append(f"- **passage {o['index']}**{tag}: {body}")
        L.append("")
    path = resolve(cfg["pilot"]["report"])
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"wrote review report -> {os.path.relpath(path)}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tasks", "build"])
    ap.add_argument("--config", default="configs/contradictory.yaml")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    return cmd_tasks(cfg) if args.stage == "tasks" else cmd_build(cfg)


if __name__ == "__main__":
    sys.exit(main())
