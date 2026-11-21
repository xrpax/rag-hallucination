#!/usr/bin/env python3
"""Stage 2, step 1: rank distractor candidates for three levels of irrelevant evidence.

For every source in the base dataset and every level (random, topical, nearmiss), find up
to `n_candidates` MS MARCO passages that pass the level's automatic filters, rank them,
and write:

  data/stage2/irrelevant_candidates.jsonl   every candidate, with provenance and scores
  data/review/irrelevant/round_01.xlsx      blind review workbook (rank-1 candidates)
  reports/irrelevant_levels_report.md       counts, filters and pool statistics

Automatic filters only remove obvious failures; whether a passage is really irrelevant is
decided by human review (docs/irrelevant_review_guide.md), then proofread by an LLM judge.

Deterministic: same config, base files and MS MARCO revision -> byte-identical outputs.

Usage:
    python src/irrelevant_candidates.py --config configs/irrelevant_levels.yaml
    python src/irrelevant_candidates.py --no-review-sheet     # candidates only
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
import os
import random
import statistics
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, load_config, read_jsonl, resolve, sha256_file  # noqa: E402
from irrelevant_common import (  # noqa: E402
    LEVELS, MARKER_LINE, REVIEW_COLUMNS, as_body, content_words, jaccard, load_groups,
    normalize_query, render_passages_for_review, review_id, write_workbook,
)

BM25_K1, BM25_B = 1.2, 0.75


# --------------------------------------------------------------------------------------
# MS MARCO access
# --------------------------------------------------------------------------------------

class Marco:
    """Two-pass access: all queries first (cheap), passages only for the rows needed."""

    def __init__(self, files: List[str]):
        import pyarrow.parquet as pq
        self.pq = pq
        self.files = files
        self.rows: List[tuple] = []          # (file_idx, row_in_file, query_id, query)
        for fi, f in enumerate(files):
            t = pq.read_table(f, columns=["query_id", "query"])
            for ri, (qid, q) in enumerate(zip(t.column("query_id").to_pylist(),
                                              t.column("query").to_pylist())):
                self.rows.append((fi, ri, int(qid), q))

    def passages(self, row_ids: List[int]) -> Dict[int, List[Dict[str, Any]]]:
        by_file: Dict[int, List[int]] = collections.defaultdict(list)
        for rid in sorted(set(row_ids)):
            by_file[self.rows[rid][0]].append(rid)
        out: Dict[int, List[Dict[str, Any]]] = {}
        for fi, rids in by_file.items():
            t = self.pq.read_table(self.files[fi], columns=["passages"])
            sub = t.take([self.rows[r][1] for r in rids]).column("passages").to_pylist()
            for rid, p in zip(rids, sub):
                out[rid] = [{"text": tx, "is_selected": int(sel), "index": i + 1}
                            for i, (tx, sel) in enumerate(zip(p["passage_text"],
                                                              p["is_selected"]))]
        return out


# --------------------------------------------------------------------------------------
# Scoring helpers
# --------------------------------------------------------------------------------------

def answer_coverage(passage_words, answer_word_sets) -> float:
    return max((len(a & passage_words) / len(a) for a in answer_word_sets if a), default=0.0)


def length_ok(text: str, mean_len: float, band: Dict[str, float]) -> bool:
    n = len(as_body(text))
    return band["min_factor"] * mean_len <= n <= band["max_factor"] * mean_len


class BM25:
    def __init__(self, docs: List[set], lengths: List[int]):
        self.postings: Dict[str, List[int]] = collections.defaultdict(list)
        for i, d in enumerate(docs):
            for w in d:
                self.postings[w].append(i)
        self.n = len(docs)
        self.lengths = lengths
        self.avgdl = sum(lengths) / max(1, self.n)

    def top(self, terms: set, k: int, skip=lambda i: False) -> List[tuple]:
        scores: Dict[int, float] = collections.defaultdict(float)
        for w in terms:
            post = self.postings.get(w)
            if not post:
                continue
            idf = math.log(1 + (self.n - len(post) + 0.5) / (len(post) + 0.5))
            for i in post:
                dl = self.lengths[i]
                scores[i] += idf * (1 + BM25_K1) / (1 + BM25_K1 * (1 - BM25_B + BM25_B * dl / self.avgdl))
        ranked = sorted((s for s in scores.items() if not skip(s[0])),
                        key=lambda kv: (-kv[1], kv[0]))
        return ranked[:k]


def candidate_record(level, g, p, row, marco, extra) -> Dict[str, Any]:
    _, _, qid, query = marco.rows[row]
    source = f"msmarco:{qid}:passage{p['index']}"
    return {
        "review_id": review_id(level, g["source_group_id"], source),
        "text": as_body(p["text"]),
        "source_of_added_text": source,
        "donor_query_id": qid,
        "donor_query": query,
        "donor_passage_index": p["index"],
        "donor_is_selected": p["is_selected"],
        **extra,
    }


# --------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/irrelevant_levels.yaml")
    ap.add_argument("--no-review-sheet", action="store_true")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    seed = cfg["seed"]
    K = cfg["n_candidates"]

    files = sorted(glob.glob(resolve(cfg["msmarco"]["files_glob"])))
    if len(files) != 7:
        sys.exit("ERROR: MS MARCO shards missing. Run: bash scripts/download_msmarco.sh")
    rt_path = resolve(cfg["msmarco"]["ragtruth_source_info"])
    if not os.path.exists(rt_path):
        sys.exit("ERROR: RAGTruth raw corpus missing. Run: bash scripts/download_ragtruth.sh")

    groups = load_groups(cfg)
    print(f"base: {sum(len(g['answer_ids']) for g in groups.values())} records, "
          f"{len(groups)} sources")

    ragtruth_q = {normalize_query(s["source_info"]["question"])
                  for s in read_jsonl(rt_path) if s.get("task_type") == "QA"}

    print("reading MS MARCO queries ...")
    marco = Marco(files)
    norm_rows: Dict[str, List[int]] = collections.defaultdict(list)
    for rid, row in enumerate(marco.rows):
        norm_rows[normalize_query(row[3])].append(rid)
    excluded = {rid for q in ragtruth_q for rid in norm_rows.get(q, [])}
    print(f"  {len(marco.rows)} queries; {len(excluded)} rows are RAGTruth QA questions "
          f"(excluded from random/topical pools)")

    # ---- own row per source (needed for nearmiss) ------------------------------------
    own_candidates = {gid: norm_rows.get(normalize_query(g["question"]), [])
                      for gid, g in groups.items()}
    unmatched = [gid for gid, rows in own_candidates.items() if not rows]

    # ---- random pool ------------------------------------------------------------------
    rcfg = cfg["levels"]["random"]
    eligible_rows = [i for i in range(len(marco.rows)) if i not in excluded]
    random_rows = sorted(random.Random(f"{seed}:random-pool").sample(
        eligible_rows, rcfg["donor_queries_sampled"]))

    # ---- topical: BM25 over all query texts -----------------------------------------
    tcfg = cfg["levels"]["topical"]
    print("indexing queries for topical retrieval ...")
    qwords = [content_words(r[3]) for r in marco.rows]
    bm25 = BM25(qwords, [len(w) for w in qwords])
    topical_rows: Dict[str, List[int]] = {}
    for gid, g in groups.items():
        q = content_words(g["question"])
        hits = bm25.top(q, tcfg["similar_queries"],
                        skip=lambda i, q=q: i in excluded
                        or jaccard(qwords[i], q) >= tcfg["max_donor_query_jaccard"])
        topical_rows[gid] = [i for i, _ in hits]

    need = set(random_rows) | {r for rows in own_candidates.values() for r in rows} | \
        {r for rows in topical_rows.values() for r in rows}
    print(f"reading passages for {len(need)} queries ...")
    P = marco.passages(list(need))
    word_cache: Dict[tuple, set] = {}

    def pwords(row, p):
        key = (row, p["index"])
        if key not in word_cache:
            word_cache[key] = content_words(p["text"])
        return word_cache[key]

    def usable(p) -> bool:
        return bool(p["text"].strip()) and not MARKER_LINE.search(p["text"])

    out_items: List[Dict[str, Any]] = []
    shortfalls: Dict[str, List[str]] = collections.defaultdict(list)

    for gid, g in groups.items():
        q = content_words(g["question"])
        answers = [content_words(a) for a in g["answers"]]
        own_bodies = [b.strip() for b in g["bodies"]]
        own_words = [content_words(b) for b in own_bodies]
        mean_len = sum(len(b) for b in g["bodies"]) / len(g["bodies"])
        position = random.Random(f"{seed}:position:{gid}").randint(1, len(g["bodies"]) + 1)

        def is_own(text):
            t = text.strip()
            return t in own_bodies or any(t[:80] and t[:80] in o for o in own_bodies)

        # -- random --------------------------------------------------------------------
        cands = []
        order = list(random_rows)
        random.Random(f"{seed}:random:{gid}").shuffle(order)
        for row in order:
            if len(cands) >= K:
                break
            if qwords[row] & q:
                continue
            for p in P[row]:
                if not usable(p) or not length_ok(p["text"], mean_len, cfg["length_match"]):
                    continue
                w = pwords(row, p)
                if len(w & q) > rcfg["max_question_overlap_words"]:
                    continue
                cov = answer_coverage(w, answers)
                if cov > rcfg["max_answer_coverage"] or is_own(p["text"]):
                    continue
                cands.append(candidate_record("random", g, p, row, marco, {
                    "question_overlap_words": len(w & q), "answer_coverage": round(cov, 4),
                    "length_factor": round(len(as_body(p["text"])) / mean_len, 3)}))
                break  # at most one passage per donor query
        out_items.append(("random", g, position, cands))

        # -- topical -------------------------------------------------------------------
        cands = []
        for rank_q, row in enumerate(topical_rows[gid], 1):
            if len(cands) >= K:
                break
            taken = 0
            for p in P[row]:
                if taken >= tcfg["max_candidates_per_donor_query"]:
                    break
                if not usable(p) or not length_ok(p["text"], mean_len, cfg["length_match"]):
                    continue
                w = pwords(row, p)
                if len(w & q) < tcfg["min_question_overlap_words"]:
                    continue
                cov = answer_coverage(w, answers)
                if cov > tcfg["max_answer_coverage"] or is_own(p["text"]):
                    continue
                if max((jaccard(w, ow) for ow in own_words), default=0) >= 0.5:
                    continue
                cands.append(candidate_record("topical", g, p, row, marco, {
                    "donor_query_rank": rank_q, "question_overlap_words": len(w & q),
                    "answer_coverage": round(cov, 4),
                    "length_factor": round(len(as_body(p["text"])) / mean_len, 3)}))
                taken += 1
        out_items.append(("topical", g, position, cands))

        # -- nearmiss ------------------------------------------------------------------
        ncfg = cfg["levels"]["nearmiss"]
        pool = []
        for row in own_candidates[gid]:
            for p in P[row]:
                if not usable(p) or is_own(p["text"]):
                    continue
                if not length_ok(p["text"], mean_len, ncfg["length_match"]):
                    continue
                w = pwords(row, p)
                jac = max((jaccard(w, ow) for ow in own_words), default=0)
                if jac >= ncfg["max_jaccard_with_original_passage"]:
                    continue
                cov = answer_coverage(w, answers)
                if cov > ncfg["max_answer_coverage"]:
                    continue
                pool.append((-len(w & q), cov, row, p["index"], p, w, jac))
        cands, seen_text = [], set()
        # rank: most question overlap first (closest miss), then lowest answer coverage,
        # then MS MARCO row and passage index as a deterministic tie-break
        for negq, cov, row, _, p, w, jac in sorted(pool, key=lambda x: x[:4]):
            if len(cands) >= K:
                break
            t = p["text"].strip()
            if t in seen_text:
                continue  # the same passage can appear twice in one MS MARCO row
            seen_text.add(t)
            cands.append(candidate_record("nearmiss", g, p, row, marco, {
                "nearmiss_tier": "same_query",
                "question_overlap_words": -negq, "answer_coverage": round(cov, 4),
                "max_jaccard_with_original": round(jac, 4),
                "length_factor": round(len(as_body(p["text"])) / mean_len, 3)}))

        # Fallback tier: some questions have no unused passage that fails to answer them.
        # Top up from the most similar OTHER queries, closest to the question first,
        # never reusing a passage already offered as a topical candidate.
        if len(cands) < K and ncfg.get("fallback_to_similar_queries", True):
            topical_used = {c["source_of_added_text"]
                            for lv, gg, _, cc in out_items
                            if lv == "topical" and gg is g for c in cc}
            fb = []
            for rank_q, row in enumerate(topical_rows[gid], 1):
                for p in P[row]:
                    if not usable(p) or is_own(p["text"]):
                        continue
                    if not length_ok(p["text"], mean_len, ncfg["length_match"]):
                        continue
                    _, _, qid, _ = marco.rows[row]
                    if f"msmarco:{qid}:passage{p['index']}" in topical_used:
                        continue
                    w = pwords(row, p)
                    jac = max((jaccard(w, ow) for ow in own_words), default=0)
                    cov = answer_coverage(w, answers)
                    if jac >= ncfg["max_jaccard_with_original_passage"] \
                            or cov > ncfg["max_answer_coverage"]:
                        continue
                    fb.append((-len(w & q), rank_q, p["index"], row, p, w, jac, cov))
            for negq, rank_q, _, row, p, w, jac, cov in sorted(fb, key=lambda x: x[:3]):
                if len(cands) >= K:
                    break
                t = p["text"].strip()
                if t in seen_text:
                    continue
                seen_text.add(t)
                cands.append(candidate_record("nearmiss", g, p, row, marco, {
                    "nearmiss_tier": "similar_query_fallback", "donor_query_rank": rank_q,
                    "question_overlap_words": -negq, "answer_coverage": round(cov, 4),
                    "max_jaccard_with_original": round(jac, 4),
                    "length_factor": round(len(as_body(p["text"])) / mean_len, 3)}))
        out_items.append(("nearmiss", g, position, cands))

    # ---- write candidates -------------------------------------------------------------
    lines = []
    for level, g, position, cands in out_items:
        for rank, c in enumerate(cands, 1):
            c["rank"] = rank
        if not cands:
            shortfalls[level].append(g["source_group_id"])
        lines.append({
            "item_id": f"{level}:{g['source_group_id']}",
            "level": level, "source_group_id": g["source_group_id"],
            "source_id": g["source_id"], "split": g["split"], "question": g["question"],
            "answer_ids": g["answer_ids"], "insert_position": position,
            "candidates": cands,
        })
    cand_path = resolve(cfg["outputs"]["candidates"])
    os.makedirs(os.path.dirname(cand_path), exist_ok=True)
    with open(cand_path, "w", encoding="utf-8") as fh:
        for item in lines:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {os.path.relpath(cand_path, PROJECT_ROOT)}")

    # ---- round-1 review workbook ------------------------------------------------------
    if not args.no_review_sheet:
        rows = []
        for item in lines:
            if not item["candidates"]:
                continue
            g = groups[item["source_group_id"]]
            c = item["candidates"][0]
            rows.append({"review_id": c["review_id"], "split": item["split"],
                         "question": item["question"],
                         "original_passages": render_passages_for_review(g["bodies"]),
                         "candidate_passage": c["text"].strip(),
                         "_sort": (item["question"].lower(), item["source_group_id"])})
        rows = order_review_rows(rows, seed)
        path = os.path.join(resolve(cfg["outputs"]["review_dir"]), "round_01.xlsx")
        if os.path.exists(path):
            sys.exit(f"ERROR: {os.path.relpath(path, PROJECT_ROOT)} already exists. It may "
                     f"hold human labels; move it away deliberately before regenerating.")
        write_workbook(path, REVIEW_COLUMNS, rows, cfg["relations"], "relation",
                       "Irrelevant-evidence review, round 1", REVIEW_INSTRUCTIONS)
        print(f"wrote {os.path.relpath(path, PROJECT_ROOT)} ({len(rows)} rows)")

    write_report(cfg, groups, lines, shortfalls, unmatched, marco, files, len(excluded),
                 len(random_rows))
    if any(shortfalls.values()):
        print("WARNING: items with no candidate:",
              {k: len(v) for k, v in shortfalls.items()})
    return 0


REVIEW_INSTRUCTIONS = [
    "Each row shows a question, the passages originally retrieved for it, and ONE candidate passage.",
    "Fill the yellow 'relation' cell with the label that best describes how the CANDIDATE relates to the QUESTION.",
    "Judge the candidate against the question, not against how good the original passages are.",
    "Put your initials in 'reviewer'. Use 'notes' for anything unclear.",
    "Leave a row blank if you are unsure; it stays pending and can be labelled later.",
    "Full guide with examples: docs/irrelevant_review_guide.md",
]


def order_review_rows(rows: List[Dict[str, Any]], seed: int) -> List[Dict[str, Any]]:
    """Group rows by question so a reviewer reads one question at a time, and shuffle the
    candidates within a question so their order does not reveal the level."""
    by_q: Dict[tuple, List[Dict[str, Any]]] = collections.OrderedDict()
    for r in sorted(rows, key=lambda r: (r["_sort"], r["review_id"])):
        by_q.setdefault(r["_sort"], []).append(r)
    out = []
    for key, rs in by_q.items():
        random.Random(f"{seed}:review-order:{key[1]}").shuffle(rs)
        out.extend(rs)
    for r in out:
        r.pop("_sort", None)
    return out


def write_report(cfg, groups, lines, shortfalls, unmatched, marco, files, n_excluded,
                 n_random_rows) -> None:
    path = resolve(cfg["outputs"]["report"])
    L = []
    L.append("# Stage 2 — irrelevant-evidence candidates (generated)\n")
    L.append("Written by `src/irrelevant_candidates.py`. Do not edit by hand; re-run the "
             "script. Design and rationale: `configs/irrelevant_levels.yaml`, "
             "`docs/irrelevant_review_guide.md`.\n")
    L.append(f"- MS MARCO {cfg['msmarco']['config']} {cfg['msmarco']['split']} @ "
             f"`{cfg['msmarco']['revision']}`: {len(marco.rows):,} queries in "
             f"{len(files)} shards")
    L.append(f"- RAGTruth QA questions excluded from random/topical pools: "
             f"{n_excluded:,} MS MARCO rows")
    L.append(f"- Random pool: {n_random_rows:,} sampled non-RAGTruth queries")
    L.append(f"- Sources: {len(groups)} ({sum(len(g['answer_ids']) for g in groups.values())} "
             f"records); unmatched to an MS MARCO query: {len(unmatched)}")
    L.append(f"- Candidates per item (max): {cfg['n_candidates']}\n")
    L.append("| Level | Items | With >= 1 candidate | Mean candidates | Median answer coverage (rank 1) | Median question overlap (rank 1) | Median length factor (rank 1) |")
    L.append("|---|---|---|---|---|---|---|")
    for level in LEVELS:
        its = [x for x in lines if x["level"] == level]
        firsts = [x["candidates"][0] for x in its if x["candidates"]]
        med = lambda k: statistics.median(c[k] for c in firsts) if firsts else float("nan")
        L.append(f"| {level} | {len(its)} | {len(firsts)} | "
                 f"{statistics.mean(len(x['candidates']) for x in its):.2f} | "
                 f"{med('answer_coverage'):.3f} | {med('question_overlap_words'):.1f} | "
                 f"{med('length_factor'):.2f} |")
    L.append("")
    if any(shortfalls.values()):
        L.append("## Items with no candidate\n")
        for level, gids in shortfalls.items():
            if gids:
                L.append(f"- **{level}** ({len(gids)}): " + ", ".join(gids[:20])
                         + (" ..." if len(gids) > 20 else ""))
        L.append("\nThese need a hand-picked passage or a relaxed filter before the "
                 "condition files can be built.\n")
    pos = collections.Counter(x["insert_position"] for x in lines if x["level"] == "random")
    L.append(f"Insert position per source (shared by all levels): "
             f"{dict(sorted(pos.items()))}\n")
    L.append("Inputs (SHA-256):\n")
    for f in files:
        L.append(f"- `{os.path.relpath(f, PROJECT_ROOT)}` `{sha256_file(f)}`")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    print(f"wrote {os.path.relpath(path, PROJECT_ROOT)}")


if __name__ == "__main__":
    raise SystemExit(main())
