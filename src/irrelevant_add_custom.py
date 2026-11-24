#!/usr/bin/env python3
"""Insert hand-picked web passages as extra topical candidates (stage 2).

Used for the last open topical items, when the MS MARCO candidates kept failing. Each
passage is a verbatim excerpt from a real public web page, recorded with its URL, in

  data/stage2/custom_passages.jsonl
    {"item_id": "topical:grp-...", "passage": "<verbatim excerpt>", "url": "https://...",
     "page_title": "...", "selected_by": "...", "retrieved_at": "YYYY-MM-DD", "note": "..."}

Every passage must pass the same automatic rules as other topical candidates (length
band, at least one topic word shared with the question, answer-coverage cap, not a
near-copy of an original passage, no "passage N:" marker). Passages that fail are
reported and skipped, never inserted.

Each accepted passage is inserted right after the item's candidates already sent to
annotation, ahead of its never-annotated ones, so it is the next candidate a person sees.
It still has to be labelled (a manual round, `irrelevant_build.py --manual-round`) like
any other candidate. Safe by construction, checked before writing: annotated candidates
keep their ranks, insert slots never change, nothing is dropped.

Usage:
    python src/irrelevant_add_custom.py --dry-run   # validate and report only
    python src/irrelevant_add_custom.py             # insert into the candidates file
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, load_config, read_jsonl, resolve  # noqa: E402
from irrelevant_build import load_annotation, load_candidates, resolve_items  # noqa: E402
from irrelevant_candidates import answer_coverage, length_ok  # noqa: E402
from irrelevant_common import (  # noqa: E402
    MARKER_LINE, as_body, content_words, jaccard, load_groups, review_id,
)

TAG = "custom_web_v1"
DEFAULT_PATH = "data/stage2/custom_passages.jsonl"


def check_passage(entry, g, cfg) -> list:
    """Problems with one custom passage (empty list = passes the automatic rules)."""
    tcfg = cfg["levels"]["topical"]
    text = str(entry.get("passage") or "")
    probs = []
    if not text.strip():
        probs.append("empty passage")
        return probs
    if not re.match(r"^https?://", str(entry.get("url") or "")):
        probs.append("missing or invalid url")
    if MARKER_LINE.search(text):
        probs.append('contains a "passage N:" marker')
    mean_len = sum(len(b) for b in g["bodies"]) / len(g["bodies"])
    if not length_ok(text, mean_len, cfg["length_match"]):
        lo = cfg["length_match"]["min_factor"] * mean_len
        hi = cfg["length_match"]["max_factor"] * mean_len
        probs.append(f"length {len(as_body(text))} outside {lo:.0f}-{hi:.0f}")
    w = content_words(text)
    q = content_words(g["question"])
    if len(w & q) < tcfg["min_question_overlap_words"]:
        probs.append("shares no topic word with the question")
    cov = answer_coverage(w, [content_words(a) for a in g["answers"]])
    if cov > tcfg["max_answer_coverage"]:
        probs.append(f"answer coverage {cov:.2f} above {tcfg['max_answer_coverage']}")
    own = [b.strip() for b in g["bodies"]]
    t = text.strip()
    if t in own or any(t[:80] in o for o in own) or \
            max((jaccard(w, content_words(o)) for o in own), default=0) >= 0.5:
        probs.append("near-copy of an original passage")
    return probs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/irrelevant_levels.yaml")
    ap.add_argument("--passages", default=DEFAULT_PATH)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))

    candidates = load_candidates(cfg)
    ann = load_annotation(cfg)
    if ann["problems"]:
        sys.exit("Fix annotation problems first: run src/irrelevant_build.py")
    states = {s["item"]["item_id"]: s for s in resolve_items(cfg, candidates, ann)}
    if any(s["status"] == "awaiting_manual" for s in states.values()):
        sys.exit("A manual round is open. Remove its unfilled files (round_NN_manual.xlsx "
                 "and round_NN_tasks.jsonl) before inserting passages, or they would be "
                 "ranked behind its rows.")
    groups = load_groups(cfg)
    entries = read_jsonl(resolve(args.passages))

    insert, skipped = {}, []
    for e in entries:
        iid = e.get("item_id", "")
        s = states.get(iid)
        if s is None or s["item"]["level"] != "topical":
            skipped.append((iid, ["not a topical item"]))
            continue
        if s["status"] == "accepted":
            skipped.append((iid, ["item already accepted; not needed"]))
            continue
        g = groups[s["item"]["source_group_id"]]
        probs = check_passage(e, g, cfg)
        used_text = {c["text"].strip() for c in s["item"]["candidates"]}
        if e["passage"].strip() in used_text:
            probs.append("already a candidate for this item")
        if probs:
            skipped.append((iid, probs))
            continue
        text = e["passage"]
        w = content_words(text)
        mean_len = sum(len(b) for b in g["bodies"]) / len(g["bodies"])
        digest = hashlib.sha256(text.encode()).hexdigest()[:8]
        source = f"web:{e['url']}"
        cand = {
            "review_id": review_id("topical", g["source_group_id"], f"{source}#{digest}"),
            "text": as_body(text),
            "source_of_added_text": source,
            "donor_query_id": None, "donor_query": None, "donor_passage_index": None,
            "donor_is_selected": None,
            "question_overlap_words": len(w & content_words(g["question"])),
            "answer_coverage": round(answer_coverage(w, [content_words(a)
                                                          for a in g["answers"]]), 4),
            "length_factor": round(len(as_body(text)) / mean_len, 3),
            "extension": TAG,
            "web_url": e["url"], "web_page_title": e.get("page_title"),
            "selected_by": e.get("selected_by"), "retrieved_at": e.get("retrieved_at"),
        }
        insert.setdefault(iid, []).append(cand)

    print(f"{len(entries)} passage(s): {sum(len(v) for v in insert.values())} pass the rules, "
          f"{len(skipped)} skipped")
    for iid, probs in skipped:
        print(f"  skipped {iid}: {'; '.join(probs)}")
    if args.dry_run or not insert:
        return 0 if not skipped else 1

    path = resolve(cfg["outputs"]["candidates"])
    before = read_jsonl(path)
    tasked = set(ann["task_round"])
    out, n_done = [], {}
    for item in before:
        new = insert.get(item["item_id"])
        if new:
            done = [c for c in item["candidates"] if c["review_id"] in tasked]
            k = len(done)
            assert item["candidates"][:k] == done, "annotated candidates must be a prefix"
            ordered = done + [dict(c) for c in new] + [dict(c) for c in item["candidates"][k:]]
            for i, c in enumerate(ordered[k:], k + 1):
                c["rank"] = i
            item = dict(item, candidates=ordered)
            n_done[item["item_id"]] = k
        out.append(item)
    for b, a in zip(before, out):
        k = n_done.get(b["item_id"], len(b["candidates"]))
        assert a["candidates"][:k] == b["candidates"][:k]
        assert a["insert_position"] == b["insert_position"]
        assert {c["review_id"] for c in b["candidates"]} <= {c["review_id"] for c in a["candidates"]}
    with open(path, "w", encoding="utf-8") as fh:
        for item in out:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"inserted into {os.path.relpath(path, PROJECT_ROOT)}. "
          f"Next: python src/irrelevant_build.py --manual-round")
    return 0 if not skipped else 1


if __name__ == "__main__":
    raise SystemExit(main())
