#!/usr/bin/env python3
"""Score answers with DeBERTa-v3 NLI, sentence by evidence chunk (member A's detector).

    ./.venv/bin/python src/run_deberta.py --run smoke --splits dev --limit 10
    ./.venv/bin/python src/run_deberta.py --run dev --splits dev
    ./.venv/bin/python src/run_deberta.py --run tune --set tune

For every (answer sentence, evidence chunk) pair the model gives P(entailment),
P(neutral) and P(contradiction) with the chunk as premise and the sentence as hypothesis.
Following the proposal:

    E = max over chunks of P(entailment)
    C = max over chunks of P(contradiction)
    sentence risk = max(1 - E, C)
    answer risk   = max over sentences of sentence risk

The C term is what makes this detector different from the support-only three: it is itself
a max over chunks, so an inserted contradicting passage CAN raise risk.

No threshold is applied here. Thresholds are chosen later, on the tuning set, and frozen.

Outputs, in outputs/deberta/<run>/:
    pairs.jsonl    one line per pair: ids, sentence and chunk index, the three probabilities
    answers.jsonl  one line per (answer, condition): sentence risks, E, C, answer risk
    meta.json      model revision, versions, device, settings, counts, timing, git commit

Raw per-pair probabilities are saved so that aggregation can be changed later -- including
the conflict-aware variants discussed in docs/analysis_plan.md -- without re-running the
model.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from typing import Any, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, git_revision, load_config, natural_sort_key, resolve, read_jsonl  # noqa: E402
from detector_inputs import (CHUNKING_VERSION, SEGMENTATION_VERSION,  # noqa: E402
                             evidence_chunks, load_records, split_sentences)


# --------------------------------------------------------------------------------------
# Record sources
# --------------------------------------------------------------------------------------

def tuning_records(cfg: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """RAGTruth QA official-train responses with original evidence, minus dev sources.

    Built from the shared base-dataset machinery (same eligibility rules, same record
    builder) so that this is the *same* tuning set MiniCheck used. `--verify-tuning-set`
    checks that claim against B's committed score file rather than assuming it.
    """
    from common import build_record
    from prepare_base_data import build_pools, load_official

    dp = load_config(resolve("configs/data_prep.yaml"))
    responses, sources = load_official(dp)
    pools, qa_sources, _ = build_pools(dp, responses, sources)
    marker = dp["evidence"]["passage_marker_regex"]

    dev_sources = set()
    if cfg["deberta"]["tuning_set"].get("exclude_dev_sources", True):
        for r in read_jsonl(resolve("data/processed/base_dev.jsonl")):
            dev_sources.add(r["source_id"])

    recs, dropped = [], 0
    for r in pools["dev"]:                      # project split "dev" == official train
        if r["source_id"] in dev_sources:
            dropped += 1
            continue
        recs.append(build_record(r, qa_sources[r["source_id"]], "tune", marker))
    recs.sort(key=lambda x: int(x["official_response_id"]))
    info = {
        "official_train_eligible": len(pools["dev"]),
        "excluded_dev_source_responses": dropped,
        "dev_sources_excluded": len(dev_sources),
        "tuning_responses": len(recs),
        "hallucinated": sum(r["official_has_hallucination"] for r in recs),
    }
    return recs, info


def verify_tuning_set(recs: List[Dict[str, Any]]) -> str:
    """Compare our tuning set against the one MiniCheck actually scored."""
    ref = resolve("Minicheck/outputs/scores/tune__evidence__c1000__rule-v1.jsonl")
    if not os.path.exists(ref):
        return "MiniCheck tuning scores not present; could not cross-check"
    theirs = {json.loads(l)["answer_id"] for l in open(ref, encoding="utf-8") if l.strip()}
    ours = {r["answer_id"] for r in recs}
    if ours == theirs:
        return f"identical to MiniCheck's tuning set ({len(ours)} responses)"
    return (f"DIFFERS from MiniCheck's tuning set: ours {len(ours)}, theirs {len(theirs)}, "
            f"only-ours {len(ours - theirs)}, only-theirs {len(theirs - ours)}")


def smoke_ids(cfg: Dict[str, Any], split: str, n: int, seed: int) -> set:
    """Seeded sample of n answers, half officially clean and half hallucinated."""
    recs = sorted(load_records(cfg, "original", split),
                  key=lambda r: natural_sort_key(r["official_response_id"], r["source_id"]))
    rng = random.Random(f"{seed}:deberta-smoke:{split}")
    clean = [r["answer_id"] for r in recs if not r["official_has_hallucination"]]
    hall = [r["answer_id"] for r in recs if r["official_has_hallucination"]]
    return set(rng.sample(clean, n - n // 2) + rng.sample(hall, n // 2))


def build_items(cfg: Dict[str, Any], which: str, splits: List[str],
                conditions: List[str], answer_ids) -> List[Dict[str, Any]]:
    """One item per (record, condition), carrying its sentences and chunks."""
    items: List[Dict[str, Any]] = []
    if which == "tune":
        recs, info = tuning_records(cfg)
        print(f"[tune] {json.dumps(info)}")
        print(f"[tune] cross-check: {verify_tuning_set(recs)}")
        if answer_ids is not None:
            # rehearsal mode: a seeded, class-balanced slice of the tuning set, so the
            # whole pipeline can be exercised in minutes before committing hours to it
            recs = [r for r in recs if r["answer_id"] in answer_ids]
            print(f"[tune] LIMITED to {len(recs)} records — rehearsal only, "
                  f"not a valid threshold")
        sources = [("original", "tune", recs)]
    else:
        sources = [(cond, split, load_records(cfg, cond, split))
                   for cond in conditions for split in splits]
    for cond, split, recs in sources:
        for r in recs:
            if answer_ids is not None and r["answer_id"] not in answer_ids:
                continue
            items.append({"answer_id": r["answer_id"], "condition": cond, "split": split,
                          "source_id": r["source_id"], "record": r,
                          "sentences": split_sentences(r["answer"]),
                          "chunks": evidence_chunks(r)})
    return items


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------

def load_model(dcfg: Dict[str, Any], device: str):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(dcfg["model"], revision=dcfg["revision"])
    model = AutoModelForSequenceClassification.from_pretrained(
        dcfg["model"], revision=dcfg["revision"])
    model.eval().to(device)
    torch.set_grad_enabled(False)

    # Resolve label positions BY NAME. Never hard-code indices: checkpoints disagree, and a
    # silent swap would invert every risk score. scripts/deberta_setup_checks.py verifies
    # the names behave as labelled.
    name_to_idx = {v.lower(): k for k, v in model.config.id2label.items()}
    missing = {"entailment", "contradiction"} - set(name_to_idx)
    if missing:
        raise SystemExit(f"ERROR: model labels {model.config.id2label} lack {missing}; "
                         f"cannot compute max(1-E, C)")
    return tok, model, name_to_idx["entailment"], name_to_idx["contradiction"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/detectors.yaml")
    ap.add_argument("--run", required=True, help="output folder name under outputs/deberta/")
    ap.add_argument("--set", dest="which", choices=["dev", "tune"], default="dev")
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--conditions", nargs="+", default=None)
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke mode: n answers, balanced on the official label")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default=None, help="override configs device (cpu / mps)")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--model", default=None, help="override the model id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="discard any existing pairs.jsonl and score from scratch")
    ap.set_defaults(resume=True)
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    dcfg = dict(cfg["deberta"])
    if args.model:
        dcfg["model"], dcfg["revision"] = args.model, args.revision
    device = args.device or dcfg.get("device", "cpu")
    batch_size = args.batch_size or dcfg.get("batch_size", 16)
    max_length = dcfg.get("max_length", 512)
    conditions = args.conditions or cfg["conditions"]

    answer_ids = None
    if args.limit and args.which == "dev":
        answer_ids = smoke_ids(cfg, args.splits[0], args.limit, args.seed)
    elif args.limit and args.which == "tune":
        recs, _ = tuning_records(cfg)
        rng = random.Random(f"{args.seed}:deberta-tune-slice")
        clean = [r["answer_id"] for r in recs if not r["official_has_hallucination"]]
        hall = [r["answer_id"] for r in recs if r["official_has_hallucination"]]
        n = args.limit
        answer_ids = set(rng.sample(clean, min(n - n // 2, len(clean))) +
                         rng.sample(hall, min(n // 2, len(hall))))

    items = build_items(cfg, args.which, args.splits, conditions, answer_ids)
    if not items:
        print("ERROR: no records selected")
        return 1

    # Flatten to pairs, remembering which item/sentence/chunk each belongs to.
    pairs: List[Tuple[str, str]] = []
    owners: List[Tuple[int, int, int]] = []
    for k, it in enumerate(items):
        for s in it["sentences"]:
            for c in it["chunks"]:
                pairs.append((c["text"], s["text"]))       # (premise, hypothesis)
                owners.append((k, s["index"], c["index"]))

    print(f"[{args.run}] {len(items)} items, {len(pairs)} pairs, device={device}, "
          f"batch={batch_size}, model={dcfg['model'].split('/')[-1]}")

    import torch
    t0 = time.time()
    tok, model, e_idx, c_idx = load_model(dcfg, device)
    load_s = time.time() - t0
    print(f"[{args.run}] model loaded in {load_s:.0f}s; "
          f"entailment=idx{e_idx}, contradiction=idx{c_idx}")

    out_dir = resolve(os.path.join("outputs", "deberta", args.run))
    os.makedirs(out_dir, exist_ok=True)
    pairs_path = os.path.join(out_dir, "pairs.jsonl")

    # --- resume -----------------------------------------------------------------------
    # Scores are appended to pairs.jsonl as they are computed, so an interrupted run (a
    # closed laptop will do it: the GPU context does not survive sleep) picks up where it
    # stopped instead of repeating an hour of work. A pair is identified by
    # (answer_id, condition, sentence_index, chunk_index).
    key_of = {i: (items[k]["answer_id"], items[k]["condition"], si, ci)
              for i, (k, si, ci) in enumerate(owners)}
    probs: List[Any] = [None] * len(pairs)
    done_keys = {}
    if args.resume and os.path.exists(pairs_path):
        for line in open(pairs_path, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                break          # a truncated final line from a hard kill; ignore the rest
            done_keys[(r["answer_id"], r["condition"], r["sentence_index"],
                       r["chunk_index"])] = r
        for i, k in key_of.items():
            if k in done_keys:
                r = done_keys[k]
                probs[i] = (r["p_entailment"], r["p_contradiction"])
        print(f"[{args.run}] resuming: {sum(p is not None for p in probs)}/{len(pairs)} "
              f"pairs already scored")
    elif os.path.exists(pairs_path):
        os.remove(pairs_path)

    todo = [i for i in range(len(pairs)) if probs[i] is None]
    if not todo:
        print(f"[{args.run}] nothing left to score")

    # Longest pairs first so padding stays small and progress estimates are pessimistic.
    order = sorted(todo, key=lambda i: -len(pairs[i][0]) - len(pairs[i][1]))
    truncated = 0
    t1 = time.time()
    sink = open(pairs_path, "a", encoding="utf-8")
    for b in range(0, len(order), batch_size):
        idx = order[b:b + batch_size]
        enc = tok([pairs[i][0] for i in idx], [pairs[i][1] for i in idx],
                  return_tensors="pt", padding=True, truncation=True, max_length=max_length)
        # The proposal forbids silent truncation, so count anything that hit the cap.
        # Cheap tensor check: a row that was truncated has exactly max_length real tokens.
        # (Re-tokenising here to measure true length would double the tokenisation cost on
        # every batch, for a case the pre-flight check shows never occurs.)
        if enc["input_ids"].shape[1] >= max_length:
            truncated += int((enc["attention_mask"].sum(dim=1) >= max_length).sum())
        enc = {k: v.to(device) for k, v in enc.items()}
        p = torch.softmax(model(**enc).logits, -1).float().cpu().tolist()
        for i, row in zip(idx, p):
            probs[i] = (row[e_idx], row[c_idx])
            aid, cond, si, ci = key_of[i]
            sink.write(json.dumps({
                "answer_id": aid, "condition": cond,
                "split": items[owners[i][0]]["split"],
                "sentence_index": si, "chunk_index": ci,
                "p_entailment": round(row[e_idx], 6),
                "p_contradiction": round(row[c_idx], 6),
                "p_neutral": round(1.0 - row[e_idx] - row[c_idx], 6),
            }) + "\n")
        sink.flush()          # survive a hard kill, not just a clean exit
        done = b + len(idx)
        if done % (batch_size * 100) < batch_size or done == len(order):
            el = time.time() - t1
            print(f"  {done}/{len(order)} pairs, {el:.0f}s, "
                  f"{done / max(el, 1e-9):.1f} pairs/s", flush=True)
    score_s = time.time() - t1

    if truncated:
        print(f"  ** WARNING: {truncated} pairs exceeded {max_length} tokens and were "
              f"truncated. The proposal forbids silent truncation — investigate before "
              f"using these scores.")

    sink.close()
    missing = sum(p is None for p in probs)
    if missing:
        print(f"ERROR: {missing} pairs were never scored; rerun with --resume")
        return 1

    # Aggregate: per sentence take max entailment and max contradiction over chunks.
    # probs[i] is (p_entailment, p_contradiction).
    per: Dict[int, Dict[int, Dict[int, Any]]] = {}
    for (k, si, ci), row in zip(owners, probs):
        per.setdefault(k, {}).setdefault(si, {})[ci] = row

    with open(os.path.join(out_dir, "answers.jsonl"), "w", encoding="utf-8") as fh:
        for k, it in enumerate(items):
            got = per.get(k, {})
            sent_e, sent_c, risks, best = [], [], [], []
            for s in it["sentences"]:
                by_chunk = got.get(s["index"], {})
                if not by_chunk:
                    continue
                E = max(v[0] for v in by_chunk.values())
                C = max(v[1] for v in by_chunk.values())
                sent_e.append(round(E, 6))
                sent_c.append(round(C, 6))
                risks.append(round(max(1 - E, C), 6))
                best.append(max(by_chunk, key=lambda ci: by_chunk[ci][0]))
            r = it["record"]
            top = max(range(len(risks)), key=risks.__getitem__) if risks else None
            fh.write(json.dumps({
                "answer_id": it["answer_id"], "condition": it["condition"],
                "split": it["split"], "source_id": it["source_id"],
                "n_sentences": len(risks), "n_chunks": len(it["chunks"]),
                "sentence_max_entailment": sent_e,
                "sentence_max_contradiction": sent_c,
                "sentence_risks": risks,
                "sentence_best_chunk": best,
                "answer_risk": max(risks) if risks else None,
                # kept separately so the two halves of max(1-E, C) can be analysed apart:
                # which condition moves risk through lost support vs through added conflict
                "answer_support_risk": round(1 - max(sent_e), 6) if sent_e else None,
                "answer_conflict_risk": max(sent_c) if sent_c else None,
                "riskiest_sentence": top,
                "riskiest_sentence_text": it["sentences"][top]["text"] if top is not None else None,
                # reference metadata, NOT ground truth for perturbed conditions
                "official_has_hallucination": r.get("official_has_hallucination"),
                "inserted_position": (r.get("perturbation") or {}).get("insert_position"),
            }, ensure_ascii=False) + "\n")

    import transformers
    meta = {
        "detector": "DeBERTa-v3-NLI", "model": dcfg["model"], "revision": dcfg["revision"],
        "device": device, "batch_size": batch_size, "max_length": max_length,
        "label_index": {"entailment": e_idx, "contradiction": c_idx},
        "premise": "evidence chunk", "hypothesis": "answer sentence",
        "segmentation": SEGMENTATION_VERSION, "chunking": CHUNKING_VERSION,
        "sentence_risk": "max(1 - max_chunk_entailment, max_chunk_contradiction)",
        "answer_risk": "max sentence risk",
        "set": args.which, "conditions": conditions, "splits": args.splits,
        "limit": args.limit, "seed": args.seed,
        "n_items": len(items), "n_pairs": len(pairs), "truncated_pairs": truncated,
        "seconds": {"load": round(load_s, 1), "score": round(score_s, 1)},
        "pairs_per_second": round(len(pairs) / max(score_s, 1e-9), 2),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "code_revision": git_revision(),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"wrote {os.path.relpath(out_dir, PROJECT_ROOT)}/ "
          f"(pairs.jsonl, answers.jsonl, meta.json); "
          f"scoring {score_s:.0f}s, {meta['pairs_per_second']} pairs/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
