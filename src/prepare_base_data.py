#!/usr/bin/env python3
"""Prepare the shared base dataset for the evidence-perturbation experiment.

Stage 1, member A. This script selects the fixed set of RAGTruth QA responses that all
three members will work from, and writes them out with exact original text, stable
identifiers, and content hashes.

It deliberately does NOT: generate evidence perturbations, run detectors, tune thresholds,
or assign human grounding labels.

Usage:
    python src/prepare_base_data.py --config configs/data_prep.yaml
    python src/prepare_base_data.py --config configs/data_prep.yaml --seed 7
    python src/prepare_base_data.py --config configs/data_prep.yaml --inspect-only
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as _dt
import json
import os
import random
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    PROJECT_ROOT, build_record, canonical_json, git_revision, is_pure_refusal, load_config,
    natural_sort_key, read_jsonl, render_evidence_for_review, resolve, sha256_file,
    source_group_id, write_jsonl,
)

CLASSES = ("hallucinated", "clean")


def official_class(response: Dict[str, Any]) -> str:
    """Official annotation class of a raw response (nonempty labels = hallucinated)."""
    return "hallucinated" if response.get("labels") else "clean"


# --------------------------------------------------------------------------------------
# Loading and eligibility
# --------------------------------------------------------------------------------------

def load_official(cfg: Dict[str, Any]) -> Tuple[List[Dict], List[Dict]]:
    resp_path = resolve(cfg["paths"]["response_jsonl"])
    src_path = resolve(cfg["paths"]["source_info_jsonl"])
    for p in (resp_path, src_path):
        if not os.path.exists(p):
            sys.exit(
                f"ERROR: missing raw input {p}\n"
                f"Download it first (see configs/data_prep.yaml -> dataset.downloads):\n"
                f"  bash scripts/download_ragtruth.sh"
            )
    return read_jsonl(resp_path), read_jsonl(src_path)


def build_pools(cfg: Dict[str, Any], responses: List[Dict], sources: List[Dict]):
    """Filter to eligible QA responses and bucket them into project splits.

    Returns (pools, stats) where pools maps project split -> list of eligible responses.
    """
    task_type = cfg["scope"]["task_type"]
    split_map = cfg["split_mapping"]
    elig = cfg["eligibility"]

    qa_sources = {s["source_id"]: s for s in sources if s.get("task_type") == task_type}
    all_source_ids = {s["source_id"] for s in sources}

    exclusions: collections.Counter = collections.Counter()
    stats: Dict[str, Any] = {}

    # --- leakage groups: identical source CONTENT under different source_ids -----------
    group_members: Dict[str, List[str]] = collections.defaultdict(list)
    for sid, s in qa_sources.items():
        si = s.get("source_info") or {}
        gid = source_group_id(si.get("question", ""), si.get("passages", ""))
        group_members[gid].append(sid)

    # Which official splits does each content group appear in?
    group_splits: Dict[str, set] = collections.defaultdict(set)
    for r in responses:
        sid = r.get("source_id")
        if sid in qa_sources:
            si = qa_sources[sid].get("source_info") or {}
            gid = source_group_id(si.get("question", ""), si.get("passages", ""))
            if r.get("split") in split_map:
                group_splits[gid].add(r["split"])

    cross_split_groups = {g for g, sp in group_splits.items() if len(sp) > 1}
    stats["content_groups_total"] = len(group_members)
    stats["content_groups_with_multiple_source_ids"] = sum(
        1 for v in group_members.values() if len(v) > 1)
    stats["content_groups_spanning_official_splits"] = len(cross_split_groups)
    stats["cross_split_group_ids"] = sorted(cross_split_groups)[:50]

    pools: Dict[str, List[Dict]] = {v: [] for v in split_map.values()}
    considered = 0

    for r in responses:
        sid = r.get("source_id")
        if sid not in qa_sources:
            # Either a non-QA task or an unresolvable source link; both are out of scope.
            if sid is None or sid not in all_source_ids:
                exclusions["no_source_link"] += 1
            else:
                exclusions["not_target_task_type"] += 1
            continue
        considered += 1

        source = qa_sources[sid]
        si = source.get("source_info") or {}
        official_split = r.get("split")

        if elig.get("require_known_split", True) and official_split not in split_map:
            exclusions["unknown_split"] += 1
            continue
        if elig.get("require_nonempty_answer", True) and not str(r.get("response") or "").strip():
            exclusions["empty_answer"] += 1
            continue
        if elig.get("require_nonempty_evidence", True) and not str(si.get("passages") or "").strip():
            exclusions["empty_evidence"] += 1
            continue
        if elig.get("require_question", True) and not str(si.get("question") or "").strip():
            exclusions["empty_question"] += 1
            continue
        if elig.get("exclude_pure_refusals", False) and \
                is_pure_refusal(r.get("response") or "", elig.get("pure_refusal_texts") or []):
            exclusions["pure_refusal"] += 1
            continue

        gid = source_group_id(si.get("question", ""), si.get("passages", ""))
        if cfg["leakage"].get("exclude_cross_split_groups", True) and gid in cross_split_groups:
            exclusions["cross_split_content_group"] += 1
            continue

        pools[split_map[official_split]].append(r)

    stats["responses_in_file"] = len(responses)
    stats["qa_sources"] = len(qa_sources)
    stats["qa_responses_considered"] = considered
    stats["exclusions"] = dict(exclusions)
    stats["eligible_counts"] = {k: len(v) for k, v in pools.items()}
    return pools, qa_sources, stats


# --------------------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------------------

def sample_pool(pool: List[Dict], k: int, seed: int) -> List[Dict]:
    """Uniform sample without replacement from a deterministically ordered pool."""
    ordered = sorted(pool, key=lambda r: natural_sort_key(r["id"], r["source_id"]))
    rng = random.Random(seed)
    chosen = rng.sample(ordered, k)
    # Emit in stable identifier order rather than draw order, so file diffs stay readable.
    return sorted(chosen, key=lambda r: natural_sort_key(r["id"], r["source_id"]))


def sample_stratified(pool: List[Dict], per_class: Dict[str, int], seed: int) -> List[Dict]:
    """Stratified uniform sample: `per_class[c]` records from each official class.

    Each stratum is put in the same stable identifier order as sample_pool, and one
    random.Random(seed) draws the hallucinated stratum first, then the clean stratum, so
    the selection depends only on the seed and the pool contents, never on input order.
    """
    rng = random.Random(seed)
    chosen: List[Dict] = []
    for cls in CLASSES:
        stratum = sorted((r for r in pool if official_class(r) == cls),
                         key=lambda r: natural_sort_key(r["id"], r["source_id"]))
        k = per_class.get(cls, 0)
        if k > len(stratum):
            raise ValueError(f"stratum {cls!r} has {len(stratum)} records, need {k}")
        chosen.extend(rng.sample(stratum, k))
    return sorted(chosen, key=lambda r: natural_sort_key(r["id"], r["source_id"]))


def distribution(records: List[Dict], key) -> Dict[str, int]:
    return dict(sorted(collections.Counter(key(r) for r in records).items(),
                       key=lambda kv: (-kv[1], str(kv[0]))))


# --------------------------------------------------------------------------------------
# Outputs
# --------------------------------------------------------------------------------------

def to_original_condition(record: Dict[str, Any]) -> Dict[str, Any]:
    """The original-evidence condition record (member A's condition).

    Same content and hashes as the base record; evidence order untouched; no labels filled
    in. `human_label` stays null — original evidence is NOT assumed to be grounded.
    """
    out = dict(record)
    out["condition"] = "original"
    out["human_label"] = None
    out["annotation_status"] = "pending"
    # Same traceability field every other condition must carry (see configs/variants.yaml).
    # For the original condition the evidence is unchanged, so this equals pair_sha256 --
    # but the field is present so all condition files share one shape.
    out["base_pair_sha256"] = record["pair_sha256"]
    # No "perturbation" block: nothing was perturbed.
    return out


def write_review_csv(path: str, records: List[Dict[str, Any]], cfg: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ["answer_id", "source_id", "split", "question", "answer", "evidence"] + \
        list(cfg["review_csv"]["annotation_columns"])
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, quoting=csv.QUOTE_ALL)
        w.writeheader()
        for rec in records:
            row = {
                "answer_id": rec["answer_id"],
                "source_id": rec["source_id"],
                "split": rec["split"],
                "question": rec["question"],
                "answer": rec["answer"],
                "evidence": render_evidence_for_review(rec),
            }
            # Official hallucination annotations are deliberately absent so that annotators
            # judge grounding independently.
            for c in cfg["review_csv"]["annotation_columns"]:
                row[c] = ""
            w.writerow(row)


def length_summary(values: List[int]) -> Dict[str, Any]:
    if not values:
        return {}
    s = sorted(values)
    def pct(p): return s[min(len(s) - 1, int(len(s) * p))]
    return {
        "min": s[0], "p50": pct(0.50), "p90": pct(0.90), "p99": pct(0.99), "max": s[-1],
        "mean": round(sum(s) / len(s), 1),
    }


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/data_prep.yaml")
    ap.add_argument("--seed", type=int, default=None, help="override sampling.seed")
    ap.add_argument("--inspect-only", action="store_true",
                    help="report pool feasibility and exit without writing datasets")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    seed = args.seed if args.seed is not None else cfg["sampling"]["seed"]

    responses, sources = load_official(cfg)
    pools, qa_sources, stats = build_pools(cfg, responses, sources)

    targets = {"dev": cfg["targets"]["dev"], "test": cfg["targets"]["test"]}
    per_class = cfg["targets"].get("per_class")
    if per_class:
        for sp in ("dev", "test"):
            if sum(per_class[sp].get(c, 0) for c in CLASSES) != targets[sp]:
                sys.exit(f"ERROR: targets.per_class.{sp} does not sum to targets.{sp} "
                         f"({per_class[sp]} vs {targets[sp]})")

    print("=" * 78)
    print("RAGTruth QA base-dataset preparation")
    print("=" * 78)
    print(f"  official responses in file : {stats['responses_in_file']}")
    print(f"  QA sources                 : {stats['qa_sources']}")
    print(f"  QA responses considered    : {stats['qa_responses_considered']}")
    print(f"  content groups             : {stats['content_groups_total']}"
          f"  (multi-source-id: {stats['content_groups_with_multiple_source_ids']},"
          f" cross-split: {stats['content_groups_spanning_official_splits']})")
    print(f"  exclusions                 : {stats['exclusions'] or 'none'}")
    for sp in ("dev", "test"):
        by_cls = collections.Counter(official_class(r) for r in pools[sp])
        print(f"  eligible [{sp:>4}]            : {len(pools[sp])}  (target {targets[sp]})"
              f"  hallucinated={by_cls['hallucinated']} clean={by_cls['clean']}")

    # --- feasibility gate -------------------------------------------------------------
    # With per-class targets, each stratum must meet its own target; the split total alone
    # is not enough.
    shortfalls: Dict[str, Any] = {}
    for sp in targets:
        if per_class:
            by_cls = collections.Counter(official_class(r) for r in pools[sp])
            for c in CLASSES:
                need = per_class[sp].get(c, 0)
                if by_cls[c] < need:
                    shortfalls[f"{sp}/{c}"] = need - by_cls[c]
        elif len(pools[sp]) < targets[sp]:
            shortfalls[sp] = targets[sp] - len(pools[sp])
    if shortfalls and not cfg["targets"].get("allow_shortfall", False):
        report = resolve(os.path.join(cfg["paths"]["reports_dir"], "feasibility_shortfall.md"))
        os.makedirs(os.path.dirname(report), exist_ok=True)
        with open(report, "w", encoding="utf-8") as fh:
            fh.write("# Feasibility shortfall\n\n")
            fh.write("The eligible pools cannot meet the requested targets under the "
                     "current rules. Targets were NOT silently reduced.\n\n")
            for key, missing in shortfalls.items():
                fh.write(f"- `{key}`: short by {missing}\n")
            fh.write(f"\nExclusion counts: `{stats['exclusions']}`\n")
        print(f"\nERROR: eligible pools cannot meet targets: {shortfalls}")
        print(f"Wrote feasibility report -> {os.path.relpath(report, PROJECT_ROOT)}")
        return 2

    if args.inspect_only:
        print("\n--inspect-only: pools are feasible; no files written.")
        return 0

    # --- sample ------------------------------------------------------------------------
    selected: Dict[str, List[Dict]] = {}
    for sp in ("dev", "test"):
        if per_class:
            selected[sp] = sample_stratified(pools[sp], per_class[sp], seed)
        else:
            selected[sp] = sample_pool(pools[sp], targets[sp], seed)

    marker_regex = cfg["evidence"]["passage_marker_regex"]
    records: Dict[str, List[Dict]] = {}
    for sp in ("dev", "test"):
        records[sp] = [
            build_record(r, qa_sources[r["source_id"]], sp, marker_regex)
            for r in selected[sp]
        ]

    # --- write ---------------------------------------------------------------------
    out = cfg["outputs"]
    written: List[str] = []
    for sp in ("dev", "test"):
        base_path = resolve(out[f"base_{sp}"])
        orig_path = resolve(out[f"original_{sp}"])
        write_jsonl(base_path, records[sp])
        write_jsonl(orig_path, [to_original_condition(r) for r in records[sp]])
        written += [base_path, orig_path]

    review_path = resolve(out["review_csv"])
    write_review_csv(review_path, records["dev"] + records["test"], cfg)
    written.append(review_path)

    # --- manifest ----------------------------------------------------------------------
    pool_annotation_dist = {
        sp: distribution(pools[sp], lambda r: "hallucinated" if r.get("labels") else "clean")
        for sp in ("dev", "test")
    }
    manifest: Dict[str, Any] = {
        "generated_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "code_revision": git_revision(),
        "config_path": os.path.relpath(resolve(args.config), PROJECT_ROOT),
        "config_sha256": sha256_file(resolve(args.config)),
        "config": cfg,
        "seed": seed,
        "sampling_method": cfg["sampling"]["method"],
        "sort_key": cfg["sampling"]["sort_key"],
        "dataset": cfg["dataset"],
        "raw_inputs": {
            os.path.relpath(resolve(p), PROJECT_ROOT): {
                "sha256": sha256_file(resolve(p)),
                "bytes": os.path.getsize(resolve(p)),
            }
            for p in (cfg["paths"]["response_jsonl"], cfg["paths"]["source_info_jsonl"])
        },
        "pool_stats": stats,
        "targets": targets,
        "targets_per_class": per_class,
        "pool_annotation_distribution_before_sampling": pool_annotation_dist,
        "selection": {},
        "outputs": {},
    }

    for sp in ("dev", "test"):
        recs = records[sp]
        manifest["selection"][sp] = {
            "n_selected": len(recs),
            "official_response_ids": [r["official_response_id"] for r in recs],
            "source_ids": sorted({r["source_id"] for r in recs},
                                 key=lambda s: (len(s), s)),
            "source_group_ids": sorted({r["source_group_id"] for r in recs}),
            "n_unique_sources": len({r["source_id"] for r in recs}),
            "n_unique_source_groups": len({r["source_group_id"] for r in recs}),
            "by_generating_model": distribution(recs, lambda r: r["generating_model"]),
            "by_official_split": distribution(recs, lambda r: r["official_split"]),
            "by_official_has_hallucination": distribution(
                recs, lambda r: str(r["official_has_hallucination"])),
            "by_official_quality": distribution(
                recs, lambda r: str(r["official_annotations"]["quality"])),
            "responses_per_source": distribution(
                recs, lambda r: r["source_id"]),
            "answer_char_summary": length_summary([r["answer_char_count"] for r in recs]),
            "evidence_char_summary": length_summary([r["evidence_char_count"] for r in recs]),
            "flagged_long_answers": [
                r["answer_id"] for r in recs
                if r["answer_char_count"] > cfg["eligibility"]["flag_answer_chars_above"]
            ],
            "flagged_long_evidence": [
                r["answer_id"] for r in recs
                if r["evidence_char_count"] > cfg["eligibility"]["flag_evidence_chars_above"]
            ],
        }

    manifest_path = resolve(out["manifest"])
    os.makedirs(os.path.dirname(manifest_path), exist_ok=True)
    # Output checksums are computed over the dataset files, then the manifest is written.
    manifest["outputs"] = {
        os.path.relpath(p, PROJECT_ROOT): {
            "sha256": sha256_file(p), "bytes": os.path.getsize(p),
        }
        for p in written
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        fh.write(canonical_json(manifest))
    written.append(manifest_path)

    # --- summary -----------------------------------------------------------------------
    print("\nSelected:")
    for sp in ("dev", "test"):
        s = manifest["selection"][sp]
        print(f"  {sp:>4}: {s['n_selected']} responses from {s['n_unique_sources']} sources"
              f"  | hallucinated={s['by_official_has_hallucination'].get('True', 0)}"
              f" clean={s['by_official_has_hallucination'].get('False', 0)}")
        if len(s["by_official_has_hallucination"]) < 2:
            print(f"        ** FLAG: split '{sp}' contains only one official annotation "
                  f"class; review before use (no resampling was performed).")
    print("\nWrote:")
    for p in written:
        print("  " + os.path.relpath(p, PROJECT_ROOT))
    print("\nNext: python src/validate_base_data.py --config configs/data_prep.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
