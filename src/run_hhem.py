"""Score answers with HHEM-2.1-Open, sentence by chunk (member C's detector).

  ./.venv/bin/python src/run_hhem.py --run smoke --splits dev --limit 10
  ./.venv/bin/python src/run_hhem.py --run dev_s1 --splits dev --premise chunk
  ./.venv/bin/python src/run_hhem.py --run tune_s1 --set tune --premise chunk

--set tune scores the threshold-tuning set instead of our dev/test files: RAGTruth QA
official-train responses with original evidence, every dev source excluded. It is built by
run_deberta.tuning_records, so it is the same 3,776 responses DeBERTa and MiniCheck tuned on
(cross-checked against MiniCheck's score file at run time).

For every (answer sentence, evidence chunk) pair, HHEM gives P(consistent) with the chunk as
premise and the sentence as hypothesis. Following the proposal:
  sentence risk = 1 - max over chunks of P(consistent)
  answer risk   = max over sentences of sentence risk
No threshold is applied here: thresholds are chosen later on the tuning set
(src/tune_hhem.py) and frozen. Inputs come
from src/detector_inputs.py (shared by all detectors); settings from configs/detectors.yaml.

Outputs, in outputs/hhem/<run>/:
  pairs.jsonl    one line per pair: ids, sentence and chunk index, score   (raw scores)
  answers.jsonl  one line per (answer, condition): sentence risks, answer risk
  meta.json      model revision, versions, device, settings, counts, timing, git commit
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import random
import sys
import time
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import git_revision, load_config, natural_sort_key, resolve  # noqa: E402
from detector_inputs import (CHUNKING_VERSION, SEGMENTATION_VERSION,  # noqa: E402
                             evidence_chunks, iter_inputs, load_records, split_sentences)


def pick_smoke_ids(cfg: Dict[str, Any], split: str, n: int, seed: int) -> set:
    """Seeded sample of n answers, half officially clean and half hallucinated."""
    recs = sorted(load_records(cfg, "original", split),
                  key=lambda r: natural_sort_key(r["official_response_id"], r["source_id"]))
    rng = random.Random(f"{seed}:hhem-smoke:{split}")
    clean = [r["answer_id"] for r in recs if not r["official_has_hallucination"]]
    hall = [r["answer_id"] for r in recs if r["official_has_hallucination"]]
    return set(rng.sample(clean, n - n // 2) + rng.sample(hall, n // 2))


def load_model(hcfg: Dict[str, Any]):
    import torch
    from transformers import AutoModelForSequenceClassification
    model = AutoModelForSequenceClassification.from_pretrained(
        hcfg["model"], trust_remote_code=True, revision=hcfg["revision"])
    model.eval().to(hcfg["device"])
    torch.set_grad_enabled(False)
    return model


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="output folder name under outputs/hhem/")
    ap.add_argument("--config", default="configs/detectors.yaml")
    ap.add_argument("--conditions", nargs="+", help="default: all four")
    ap.add_argument("--splits", nargs="+", default=["dev"])
    ap.add_argument("--set", dest="which", choices=["dev", "tune"], default="dev",
                    help="dev: our condition files (--conditions/--splits); "
                         "tune: the threshold-tuning set (original evidence only)")
    ap.add_argument("--limit", type=int, help="seeded sample of N answers per split (smoke test)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--premise", choices=["chunk", "full"], default="chunk",
                    help="chunk: one premise per passage (proposal design, default); "
                         "full: all passages joined into one premise (ablation)")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    hcfg = cfg["hhem"]
    conditions = args.conditions or cfg["conditions"]
    out_dir = resolve(os.path.join("outputs", "hhem", args.run))
    if os.path.exists(os.path.join(out_dir, "meta.json")):
        print(f"ERROR: {os.path.relpath(out_dir)} already has a finished run; pick another --run")
        return 2
    os.makedirs(out_dir, exist_ok=True)

    ids = None
    if args.limit:
        ids = set()
        for split in args.splits:
            ids |= pick_smoke_ids(cfg, split, args.limit, args.seed)

    if args.which == "tune":
        if args.limit:
            print("ERROR: --limit is for dev smoke tests; the tuning set is always scored whole")
            return 2
        from run_deberta import tuning_records, verify_tuning_set
        recs, info = tuning_records(cfg)
        print(f"[tune] {json.dumps(info)}")
        print(f"[tune] cross-check: {verify_tuning_set(recs)}")
        conditions, args.splits = ["original"], ["tune"]
        items = [{"answer_id": r["answer_id"], "condition": "original", "split": "tune",
                  "source_id": r["source_id"], "record": r,
                  "sentences": split_sentences(r["answer"]),
                  "chunks": evidence_chunks(r)} for r in recs]
    else:
        items = list(iter_inputs(cfg, conditions, args.splits, ids))
    pairs, owners = [], []
    for k, it in enumerate(items):
        premises = it["chunks"] if args.premise == "chunk" else \
            [{"index": 0, "text": "\n\n".join(c["text"] for c in it["chunks"])}]
        for s in it["sentences"]:
            for c in premises:
                pairs.append((c["text"], s["text"]))       # (premise, hypothesis)
                owners.append((k, s["index"], c["index"]))
    print(f"{len(items)} answer-condition records, {len(pairs)} sentence x chunk pairs, "
          f"conditions={conditions}, splits={args.splits}")

    t0 = time.time()
    model = load_model(hcfg)
    load_s = time.time() - t0

    # Score in batches, longest first so padding stays small and early timing is pessimistic.
    order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][0]) - len(pairs[i][1]))
    scores = [None] * len(pairs)
    bs = hcfg["batch_size"]
    t1 = time.time()
    for b in range(0, len(order), bs):
        idx = order[b:b + bs]
        out = model.predict([pairs[i] for i in idx])
        for i, v in zip(idx, out):
            scores[i] = float(v)
        done = b + len(idx)
        if done % (bs * 50) < bs or done == len(order):
            el = time.time() - t1
            print(f"  {done}/{len(order)} pairs, {el:.0f}s, {done / max(el, 1e-9):.1f} pairs/s",
                  flush=True)
    score_s = time.time() - t1

    with open(os.path.join(out_dir, "pairs.jsonl"), "w", encoding="utf-8") as fh:
        for (k, si, ci), v in zip(owners, scores):
            it = items[k]
            fh.write(json.dumps({"answer_id": it["answer_id"], "condition": it["condition"],
                                 "split": it["split"], "sentence_index": si,
                                 "chunk_index": ci, "p_consistent": round(v, 6)}) + "\n")

    per = {}
    for (k, si, ci), v in zip(owners, scores):
        per.setdefault(k, {}).setdefault(si, {})[ci] = v
    with open(os.path.join(out_dir, "answers.jsonl"), "w", encoding="utf-8") as fh:
        for k, it in enumerate(items):
            sent_scores = per.get(k, {})
            risks = [round(1 - max(sent_scores[s["index"]].values()), 6) for s in it["sentences"]]
            best = [max(sent_scores[s["index"]], key=sent_scores[s["index"]].get)
                    for s in it["sentences"]]
            r = it["record"]
            top = max(range(len(risks)), key=risks.__getitem__) if risks else None
            fh.write(json.dumps({
                "answer_id": it["answer_id"], "condition": it["condition"],
                "split": it["split"], "source_id": it["source_id"],
                "n_sentences": len(risks), "n_chunks": len(it["chunks"]),
                "sentence_risks": risks, "sentence_best_chunk": best,
                "answer_risk": max(risks) if risks else None,
                "riskiest_sentence": top,
                "riskiest_sentence_text": it["sentences"][top]["text"] if top is not None else None,
                # reference only, NOT ground truth for this condition
                "official_has_hallucination": r["official_has_hallucination"],
                "inserted_position": (r.get("perturbation") or {}).get("insert_position"),
            }, ensure_ascii=False) + "\n")

    import torch
    import transformers
    meta = {
        "detector": "HHEM-2.1-Open", "model": hcfg["model"], "revision": hcfg["revision"],
        "device": hcfg["device"], "batch_size": bs, "truncation": None,
        "premise": "evidence chunk", "hypothesis": "answer sentence",
        "segmentation": SEGMENTATION_VERSION,
        "chunking": CHUNKING_VERSION if args.premise == "chunk" else "full-evidence (ablation)",
        "premise_mode": args.premise,
        "sentence_risk": "1 - max_chunk p_consistent", "answer_risk": "max sentence risk",
        "set": args.which, "conditions": conditions, "splits": args.splits, "limit": args.limit, "seed": args.seed,
        "n_records": len(items), "n_pairs": len(pairs),
        "seconds": {"load": round(load_s, 1), "score": round(score_s, 1)},
        "pairs_per_second": round(len(pairs) / max(score_s, 1e-9), 2),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "python": platform.python_version(), "platform": platform.platform(),
        "code_revision": git_revision(),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"wrote {os.path.relpath(out_dir)}/ (pairs.jsonl, answers.jsonl, meta.json); "
          f"scoring {score_s:.0f}s, {meta['pairs_per_second']} pairs/s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
