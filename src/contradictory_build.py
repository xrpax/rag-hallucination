"""Full batch for member C's contradictory condition (all 500 answers).

  ./.venv/bin/python src/contradictory_build.py tasks              # all tasks + work shards
  ./.venv/bin/python src/contradictory_build.py check FILE...      # automatic checks only
  ./.venv/bin/python src/contradictory_build.py merge              # shards -> generations.jsonl
  ./.venv/bin/python src/contradictory_build.py build              # checks + draft condition files

Files (data/contradictory/):
  tasks.jsonl            one task per answer (500), same shape as the pilot tasks
  generations.jsonl      one generated passage per answer: the record of what was written;
                         the 10 pilot passages, accepted by the team, are carried over
  work/shard_NN_*.jsonl  generation work units, grouped by source (gitignored)
  draft/                 condition files built from UNREVIEWED passages (gitignored);
                         they become data/processed/contradictory_{dev,test}.jsonl only
                         after annotation (AI first pass, then a person)
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import load_config, natural_sort_key, read_jsonl, resolve, write_jsonl  # noqa: E402
from contradictory_common import (build_record, check_generation, length_band,  # noqa: E402
                                  load_alignment, load_base, render_answer_with_spans,
                                  stratum)
from irrelevant_common import passage_bodies  # noqa: E402

ROOT_DIR = "data/contradictory"
N_SHARDS = 7


def make_task(r: Dict[str, Any], a: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "answer_id": r["answer_id"], "source_id": r["source_id"], "split": r["split"],
        "stratum": stratum(r, cfg), "question": r["question"],
        "passages": {str(i): b.strip() for i, b in enumerate(passage_bodies(r), 1)},
        "answer": r["answer"],
        "answer_with_spans": render_answer_with_spans(r),
        "official_spans": [{k: l[k] for k in ("start", "end", "text", "label_type")}
                           for l in r["official_annotations"]["labels"]],
        "insert_position": a["insert_position"],
        "target_words": a["target_words"],
        "length_band_words": list(length_band(cfg, a["target_words"])),
    }


def sorted_records(base: Dict[str, Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(base.values(), key=lambda r: (r["split"] != "dev",
                  natural_sort_key(r["official_response_id"], r["source_id"])))


def cmd_tasks(cfg: Dict[str, Any]) -> int:
    base, align = load_base(cfg), load_alignment(cfg)
    root = resolve(ROOT_DIR)
    tasks = [make_task(r, align[r["source_group_id"]], cfg) for r in sorted_records(base)]
    write_jsonl(os.path.join(root, "tasks.jsonl"), tasks)

    pilot = {g["answer_id"] for g in read_jsonl(os.path.join(root, "pilot", "generations.jsonl"))}
    todo = [t for t in tasks if t["answer_id"] not in pilot]
    # Shards keep every answer of a source together, so one writer sees them side by side.
    by_source: Dict[str, List[Dict]] = collections.OrderedDict()
    for t in todo:
        by_source.setdefault(f"{t['split']}:{t['source_id']}", []).append(t)
    shards: List[List[Dict]] = [[] for _ in range(N_SHARDS)]
    for group in sorted(by_source.values(), key=len, reverse=True):
        min(shards, key=len).extend(group)
    work = os.path.join(root, "work")
    os.makedirs(work, exist_ok=True)
    for i, sh in enumerate(shards, 1):
        write_jsonl(os.path.join(work, f"shard_{i:02d}_tasks.jsonl"), sh)
    print(f"wrote {len(tasks)} tasks; {len(pilot)} carried over from the pilot; "
          f"{len(todo)} to generate in {N_SHARDS} shards: {[len(s) for s in shards]}")
    return 0


def check_files(cfg: Dict[str, Any], paths: List[str]) -> int:
    base, align = load_base(cfg), load_alignment(cfg)
    bad = 0
    n = 0
    for path in paths:
        for g in read_jsonl(resolve(path)):
            n += 1
            b = base.get(g.get("answer_id"))
            if b is None:
                print(f"  {g.get('answer_id')}: unknown answer_id")
                bad += 1
                continue
            problems, _ = check_generation(g, b, align[b["source_group_id"]], cfg)
            if problems:
                bad += 1
                print(f"  {g['answer_id']}: " + "; ".join(problems))
    print(f"{n - bad} of {n} pass the automatic checks")
    return 1 if bad else 0


def cmd_merge(cfg: Dict[str, Any]) -> int:
    root = resolve(ROOT_DIR)
    tasks = read_jsonl(os.path.join(root, "tasks.jsonl"))
    gens: Dict[str, Dict] = {}
    sources = [os.path.join(root, "pilot", "generations.jsonl")] + \
        sorted(glob.glob(os.path.join(root, "work", "shard_*_generations.jsonl")))
    for path in sources:
        for g in read_jsonl(path):
            if g["answer_id"] in gens:
                print(f"ERROR: {g['answer_id']} generated twice (second in {path})")
                return 2
            g.setdefault("generator", cfg["generator"])
            g["batch"] = "pilot" if "/pilot/" in path else "full"
            gens[g["answer_id"]] = g
    # Rewrites after review override earlier versions (later rounds win). The earlier
    # passage stays on record in that round's review tasks file.
    for path in sorted(glob.glob(os.path.join(root, "work", "regen_r*_generations.jsonl"))):
        rnd = int(os.path.basename(path)[len("regen_r"):].split("_")[0])
        for g in read_jsonl(path):
            if g["answer_id"] not in gens:
                print(f"ERROR: rewrite for unknown answer {g['answer_id']} in {path}")
                return 2
            g.setdefault("generator", cfg["generator"])
            g["batch"] = gens[g["answer_id"]]["batch"]
            g["regenerated_round"] = rnd
            gens[g["answer_id"]] = g
    missing = [t["answer_id"] for t in tasks if t["answer_id"] not in gens]
    extra = sorted(set(gens) - {t["answer_id"] for t in tasks})
    if extra:
        print(f"ERROR: generations for unknown answers: {extra}")
        return 2
    ordered = [gens[t["answer_id"]] for t in tasks if t["answer_id"] in gens]
    write_jsonl(os.path.join(root, "generations.jsonl"), ordered)
    print(f"merged {len(ordered)} generations; missing {len(missing)}"
          + (f": {missing[:10]}{' ...' if len(missing) > 10 else ''}" if missing else ""))
    return 1 if missing else 0


def cmd_build(cfg: Dict[str, Any]) -> int:
    base, align = load_base(cfg), load_alignment(cfg)
    root = resolve(ROOT_DIR)
    gens = {g["answer_id"]: g for g in read_jsonl(os.path.join(root, "generations.jsonl"))}
    by_split: Dict[str, List[Dict]] = collections.defaultdict(list)
    failed: List[str] = []
    types = collections.Counter()
    strata = collections.Counter()
    for r in sorted_records(base):
        g = gens.get(r["answer_id"])
        if g is None:
            failed.append(f"{r['answer_id']}: no generation")
            continue
        a = align[r["source_group_id"]]
        problems, derived = check_generation(g, r, a, cfg)
        if problems:
            failed.append(f"{r['answer_id']}: " + "; ".join(problems))
            continue
        by_split[r["split"]].append(build_record(g, r, a, derived, cfg))
        types[g["contradiction_type"]] += 1
        strata[(stratum(r, cfg), g["contradiction_type"])] += 1
    out = os.path.join(root, "draft")
    os.makedirs(out, exist_ok=True)
    for split, recs in by_split.items():
        write_jsonl(os.path.join(out, f"contradictory_{split}.jsonl"), recs)
    total = sum(len(v) for v in by_split.values())
    print(f"built {total} draft records ({', '.join(f'{k} {len(v)}' for k, v in by_split.items())})"
          f" -> {os.path.relpath(out)}")
    print("contradiction types: " + ", ".join(f"{k} {v} ({v / max(total, 1):.0%})"
                                              for k, v in types.most_common()))
    for f in failed:
        print("  FAIL " + f)
    return 1 if failed else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tasks", "check", "merge", "build"])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--config", default="configs/contradictory.yaml")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    if args.stage == "check":
        return check_files(cfg, args.files)
    return {"tasks": cmd_tasks, "merge": cmd_merge, "build": cmd_build}[args.stage](cfg)


if __name__ == "__main__":
    sys.exit(main())
