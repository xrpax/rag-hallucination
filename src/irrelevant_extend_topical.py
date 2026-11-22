#!/usr/bin/env python3
"""Append extra topical candidates to items that are still open (stage 2).

Used once the regular candidate lists run low. For every topical item that is not yet
accepted, it searches a wider pool of similar MS MARCO queries and appends up to
`topical_extension.n_extra` candidates, placed right after the candidates already sent to
annotation (ahead of the never-annotated ones, which move to the end), that sit
between "too far" and "too close": at least `min_question_overlap_words` topic words shared
with the question, and answer coverage at most `max_answer_coverage`.

Safe by construction:
  - candidates already sent to annotation keep their ranks, and insert slots never change
    (checked before writing); no candidate is dropped;
  - accepted items are never touched;
  - no passage already offered to the source at any level is offered again.

Then run src/irrelevant_build.py, which issues the next round's tasks as usual.

Usage:
    python src/irrelevant_extend_topical.py            # append, then run the build
    python src/irrelevant_extend_topical.py --dry-run  # report what would be appended
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, load_config, read_jsonl, resolve  # noqa: E402
from irrelevant_build import load_annotation, load_candidates, resolve_items  # noqa: E402
from irrelevant_candidates import (  # noqa: E402
    BM25, Marco, answer_coverage, candidate_record, length_ok,
)
from irrelevant_common import (  # noqa: E402
    MARKER_LINE, as_body, content_words, jaccard, load_groups, normalize_query,
)

TAG = "topical_wider_pool_v1"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/irrelevant_levels.yaml")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    ext = cfg["topical_extension"]

    candidates = load_candidates(cfg)
    ann = load_annotation(cfg)
    if ann["problems"]:
        sys.exit("Fix annotation problems first: run src/irrelevant_build.py")
    open_ids = {s["item"]["item_id"] for s in resolve_items(cfg, candidates, ann)
                if s["item"]["level"] == "topical" and s["status"] in ("next_round", "exhausted")}
    pending = [s["item"]["item_id"] for s in resolve_items(cfg, candidates, ann)
               if s["item"]["level"] == "topical" and s["status"] in ("awaiting_ai", "awaiting_check")]
    if pending:
        sys.exit(f"{len(pending)} topical item(s) still have a candidate in an unfinished "
                 f"round; finish that round first.")
    if not open_ids:
        print("No open topical items; nothing to extend.")
        return 0
    print(f"{len(open_ids)} open topical item(s)")

    files = sorted(glob.glob(resolve(cfg["msmarco"]["files_glob"])))
    if len(files) != 7:
        sys.exit("ERROR: MS MARCO shards missing. Run: bash scripts/download_msmarco.sh")
    ragtruth_q = {normalize_query(s["source_info"]["question"])
                  for s in read_jsonl(resolve(cfg["msmarco"]["ragtruth_source_info"]))
                  if s.get("task_type") == "QA"}
    groups = load_groups(cfg)
    marco = Marco(files)
    excluded = {i for i, r in enumerate(marco.rows) if normalize_query(r[3]) in ragtruth_q}
    qwords = [content_words(r[3]) for r in marco.rows]
    bm25 = BM25(qwords, [len(w) for w in qwords])

    by_gid = {}
    for item in candidates:
        by_gid.setdefault(item["source_group_id"], []).append(item)

    hits = {}
    for iid in open_ids:
        gid = iid.split(":", 1)[1]
        q = content_words(groups[gid]["question"])
        hits[iid] = [i for i, _ in bm25.top(
            q, ext["similar_queries"],
            skip=lambda i, q=q: i in excluded
            or jaccard(qwords[i], q) >= ext["max_donor_query_jaccard"])]
    P = marco.passages([r for rows in hits.values() for r in rows])

    added = {}
    for item in candidates:
        if item["item_id"] not in open_ids:
            continue
        g = groups[item["source_group_id"]]
        q = content_words(g["question"])
        answers = [content_words(a) for a in g["answers"]]
        own = [b.strip() for b in g["bodies"]]
        own_w = [content_words(b) for b in own]
        mean_len = sum(len(b) for b in g["bodies"]) / len(g["bodies"])
        used_src = {c["source_of_added_text"] for it in by_gid[item["source_group_id"]]
                    for c in it["candidates"]}
        used_q = {c["donor_query_id"] for c in item["candidates"]}
        used_text = {c["text"].strip() for it in by_gid[item["source_group_id"]]
                     for c in it["candidates"]}
        def collect(band, min_overlap, tag, limit, new):
            for rank_q, row in enumerate(hits[item["item_id"]], 1):
                if len(new) >= limit:
                    break
                _, _, qid, _ = marco.rows[row]
                if qid in used_q:
                    continue
                for p in P[row]:
                    t = p["text"].strip()
                    if not t or MARKER_LINE.search(p["text"]) or t in used_text \
                            or any(t[:80] in o for o in own) \
                            or f"msmarco:{qid}:passage{p['index']}" in used_src:
                        continue
                    if not length_ok(p["text"], mean_len, band):
                        continue
                    w = content_words(p["text"])
                    # short questions (1-2 content words) need all of them, not 2
                    if len(w & q) < min(min_overlap, len(q)):
                        continue
                    cov = answer_coverage(w, answers)
                    if cov > ext["max_answer_coverage"]:
                        continue
                    if max((jaccard(w, o) for o in own_w), default=0) >= \
                            ext["max_jaccard_with_original_passage"]:
                        continue
                    new.append(candidate_record("topical", g, p, row, marco, {
                        "donor_query_rank": rank_q, "question_overlap_words": len(w & q),
                        "answer_coverage": round(cov, 4),
                        "length_factor": round(len(as_body(p["text"])) / mean_len, 3),
                        "extension": tag}))
                    used_q.add(qid)
                    used_text.add(t)
                    break  # max_candidates_per_donor_query = 1
            return new

        new = collect(cfg["length_match"], ext["min_question_overlap_words"], TAG,
                      ext["n_extra"], [])
        if len(new) < ext["min_strict"]:
            rel = ext["relaxed"]
            new = collect(rel["length_match"], rel["min_question_overlap_words"],
                          TAG + "_relaxed", ext["n_extra"], new)
        added[item["item_id"]] = new

    counts = sorted(len(v) for v in added.values())
    print(f"appending: min {counts[0]}, median {counts[len(counts)//2]}, max {counts[-1]} "
          f"per item; {sum(counts)} in total; items with none: {sum(1 for c in counts if c == 0)}")
    if args.dry_run:
        return 0

    path = resolve(cfg["outputs"]["candidates"])
    before = read_jsonl(path)
    # New candidates go right after the candidates already sent to annotation, ahead of
    # the item's never-annotated ones (which kept failing at this depth); those move to the
    # end. Annotated candidates keep their ranks exactly.
    tasked = set(ann["task_round"])
    out, n_reviewed = [], {}
    for item in before:
        new = added.get(item["item_id"], [])
        if new:
            done = [c for c in item["candidates"] if c["review_id"] in tasked]
            k = len(done)
            assert item["candidates"][:k] == done, "annotated candidates must be a prefix"
            rest = [dict(c) for c in item["candidates"][k:]]
            ordered = done + [dict(c) for c in new] + rest
            for i, c in enumerate(ordered[k:], k + 1):
                c["rank"] = i
            item = dict(item, candidates=ordered)
            n_reviewed[item["item_id"]] = k
        out.append(item)
    # safety: annotated candidates and insert slots unchanged; nothing dropped
    for b, a in zip(before, out):
        k = n_reviewed.get(b["item_id"], len(b["candidates"]))
        assert a["candidates"][:k] == b["candidates"][:k]
        assert a["insert_position"] == b["insert_position"]
        assert {c["review_id"] for c in b["candidates"]} <= {c["review_id"] for c in a["candidates"]}
    with open(path, "w", encoding="utf-8") as fh:
        for item in out:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"updated {os.path.relpath(path, PROJECT_ROOT)}. Next: python src/irrelevant_build.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
