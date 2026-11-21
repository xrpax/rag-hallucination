#!/usr/bin/env python3
"""Stage 2, step 3: LLM proofread of the human review labels.

Runs after manual review. For every candidate a human ACCEPTED (by default; --all-labelled
widens this to every labelled candidate), a local LLM labels the candidate's relation to
the question with the same label set the reviewers used. Then:

  agreement     confirms the human label (review_status "judge_agreed" in the final files)
  disagreement  goes to data/review/irrelevant/judge/adjudication_NN.xlsx, where a human
                picks the final label. The judge never overrides a human on its own.

Reproducible by construction: local model via Ollama, temperature 0, fixed seed, JSON
output, fixed prompt file; the model digest and prompt hash are stored with every result,
along with the raw response, in data/review/irrelevant/judge/results.jsonl. Results for an
unchanged (candidate, model digest, prompt) are reused rather than recomputed.

Setup (once):  install Ollama from https://ollama.com, then
               ollama pull qwen2.5:7b-instruct

Usage:
    python src/irrelevant_llm_judge.py --dry-run        # what would be judged; no model
    python src/irrelevant_llm_judge.py                  # judge, then write adjudication sheet
    python src/irrelevant_llm_judge.py --all-labelled   # also proofread rejections
    python src/irrelevant_llm_judge.py --limit 20       # try a few first
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import os
import sys
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, load_config, resolve, sha256_text  # noqa: E402
from irrelevant_build import load_candidates, load_judge, load_labels, resolve_items  # noqa: E402
from irrelevant_common import (  # noqa: E402
    ADJUDICATION_COLUMNS, load_groups, render_passages_for_review, round_paths,
    write_workbook,
)


# --------------------------------------------------------------------------------------
# Backend
# --------------------------------------------------------------------------------------

class OllamaBackend:
    def __init__(self, cfg: Dict[str, Any]):
        j = cfg["llm_judge"]
        self.host = j["host"].rstrip("/")
        self.model = j["model"]
        self.options = dict(j.get("options") or {})
        self.timeout = j.get("timeout_seconds", 120)

    def _post(self, path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        req = urllib.request.Request(self.host + path, data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return json.loads(resp.read().decode())

    def model_digest(self) -> str:
        with urllib.request.urlopen(self.host + "/api/tags", timeout=10) as resp:
            tags = json.loads(resp.read().decode())
        for m in tags.get("models", []):
            if m.get("name") == self.model or m.get("model") == self.model:
                return m.get("digest", "")
        raise RuntimeError(f"model {self.model!r} is not pulled. Run: ollama pull {self.model}")

    def generate(self, prompt: str) -> str:
        out = self._post("/api/generate", {"model": self.model, "prompt": prompt,
                                           "format": "json", "stream": False,
                                           "options": self.options})
        return out.get("response", "")


def parse_response(raw: str, relations) -> Tuple[str, str]:
    try:
        obj = json.loads(raw)
        rel = str(obj.get("relation", "")).strip()
        why = str(obj.get("rationale", "")).strip()
    except (json.JSONDecodeError, AttributeError):
        return "parse_error", raw[:300]
    return (rel, why) if rel in relations else ("parse_error", f"unknown label {rel!r}: {why}")


# --------------------------------------------------------------------------------------

def targets(cfg, all_labelled: bool) -> List[Dict[str, Any]]:
    candidates = load_candidates(cfg)
    labels, appeared, problems = load_labels(cfg)
    if problems:
        sys.exit("Fix the review workbooks first:\n  - " + "\n  - ".join(problems))
    _, adjud, _ = load_judge(cfg)
    out = []
    if all_labelled:
        for item in candidates:
            for c in item["candidates"]:
                if c["review_id"] in labels:
                    out.append({"item": item, "candidate": c,
                                "human_relation": labels[c["review_id"]]["relation"]})
    else:
        for s in resolve_items(cfg, candidates, labels, appeared, adjud):
            if s["status"] == "accepted":
                rid = s["candidate"]["review_id"]
                out.append({"item": s["item"], "candidate": s["candidate"],
                            "human_relation": labels.get(rid, {}).get("relation")
                            or s["final_relation"]})
    return out


def run(cfg, backend, all_labelled=False, limit: Optional[int] = None,
        dry_run=False, log: Callable[[str], None] = print) -> Dict[str, int]:
    prompt_path = resolve(cfg["llm_judge"]["prompt_file"])
    with open(prompt_path, encoding="utf-8") as fh:
        template = fh.read()
    prompt_sha = sha256_text(template)
    groups = load_groups(cfg)
    work = targets(cfg, all_labelled)
    jdir = resolve(cfg["outputs"]["judge_dir"])
    results_path = os.path.join(jdir, "results.jsonl")
    previous, adjud, _ = load_judge(cfg)

    def prompt_for(t):
        g = groups[t["item"]["source_group_id"]]
        return template.format(question=g["question"],
                               original_passages=render_passages_for_review(g["bodies"]),
                               candidate_passage=t["candidate"]["text"].strip())

    if dry_run:
        log(f"{len(work)} candidate(s) would be judged with {cfg['llm_judge']['model']} "
            f"(prompt sha256 {prompt_sha[:12]}).")
        if work:
            log("---- first prompt ----\n" + prompt_for(work[0]))
        return {"to_judge": len(work)}

    digest = backend.model_digest()
    todo = [t for t in work
            if not (p := previous.get(t["candidate"]["review_id"]))
            or p.get("model_digest") != digest or p.get("prompt_sha256") != prompt_sha]
    if limit is not None:
        todo = todo[:limit]
    log(f"judging {len(todo)} of {len(work)} (the rest already have a result for this "
        f"model digest and prompt)")
    os.makedirs(jdir, exist_ok=True)
    stats = {"judged": 0, "agree": 0, "disagree": 0, "parse_error": 0}
    with open(results_path, "a", encoding="utf-8") as fh:
        for i, t in enumerate(todo, 1):
            raw = backend.generate(prompt_for(t))
            rel, why = parse_response(raw, cfg["relations"])
            rec = {
                "review_id": t["candidate"]["review_id"], "item_id": t["item"]["item_id"],
                "level": t["item"]["level"], "human_relation": t["human_relation"],
                "relation": rel, "rationale": why, "raw_response": raw,
                "model": cfg["llm_judge"]["model"], "model_digest": digest,
                "options": cfg["llm_judge"].get("options"), "prompt_sha256": prompt_sha,
                "judged_at_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            stats["judged"] += 1
            stats["parse_error" if rel == "parse_error" else
                  ("agree" if rel == t["human_relation"] else "disagree")] += 1
            if i % 25 == 0:
                log(f"  {i}/{len(todo)}")

    # ---- adjudication sheet for disagreements not yet adjudicated ----------------------
    latest, adjud, _ = load_judge(cfg)
    already = {row_rid for _, p in round_paths(jdir, prefix="adjudication_")
               for row_rid in _ids_in(p)}
    rows = []
    for t in work:
        rid = t["candidate"]["review_id"]
        j = latest.get(rid)
        if not j or j["relation"] == t["human_relation"] or rid in adjud or rid in already:
            continue
        g = groups[t["item"]["source_group_id"]]
        rows.append({"review_id": rid, "question": g["question"],
                     "candidate_passage": t["candidate"]["text"].strip(),
                     "human_relation": t["human_relation"], "judge_relation": j["relation"],
                     "judge_rationale": j["rationale"]})
    if rows:
        n = (round_paths(jdir, prefix="adjudication_") or [(0, "")])[-1][0] + 1
        path = os.path.join(jdir, f"adjudication_{n:02d}.xlsx")
        write_workbook(path, ADJUDICATION_COLUMNS, rows, cfg["relations"],
                       "adjudicated_relation", f"Judge disagreements, round {n}",
                       ADJUDICATION_INSTRUCTIONS)
        log(f"wrote {os.path.relpath(path, PROJECT_ROOT)} ({len(rows)} disagreements)")
    stats["new_disagreements_for_adjudication"] = len(rows)
    log(f"done: {stats}")
    return stats


def _ids_in(path: str) -> List[str]:
    from irrelevant_common import read_workbook
    return [r.get("review_id", "") for r in read_workbook(path)]


ADJUDICATION_INSTRUCTIONS = [
    "Each row is a candidate where the LLM judge's label differs from the human reviewer's.",
    "Read the question and candidate, consider both labels and the judge's rationale, and put the FINAL label in the yellow 'adjudicated_relation' cell.",
    "The adjudicated label replaces the reviewer's label. If it is not one the level accepts, the item moves to its next candidate.",
    "Ideally the adjudicator is not the person who labelled the row originally.",
    "Then run: python src/irrelevant_build.py",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/irrelevant_levels.yaml")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--all-labelled", action="store_true")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    cfg = load_config(resolve(args.config))
    backend = OllamaBackend(cfg)
    try:
        run(cfg, backend, args.all_labelled, args.limit, args.dry_run)
    except (urllib.error.URLError, ConnectionError) as exc:
        print(f"ERROR: cannot reach Ollama at {cfg['llm_judge']['host']} ({exc}).\n"
              f"Install it from https://ollama.com, start it, then run:\n"
              f"  ollama pull {cfg['llm_judge']['model']}")
        return 2
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
