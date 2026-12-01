#!/usr/bin/env python3
"""Pre-flight checks for the DeBERTa NLI detector, before any scoring code is trusted.

Two things can silently invalidate every DeBERTa number we produce, and neither shows up
as an error at runtime:

  1. **Label order.** NLI checkpoints do not agree on which output index means entailment
     and which means contradiction. A swap produces plausible-looking scores that are
     exactly wrong, and our risk formula max(1 - E, C) reads both. The config's `id2label`
     is a claim by the uploader, not a guarantee, so this script tests it against pairs
     whose answer is not debatable, including negation traps where the words are nearly
     identical and only the meaning flips.

  2. **Silent truncation.** DeBERTa-v3 caps a pair at 512 tokens. The proposal forbids
     silent truncation. Worse than losing text is losing it *unevenly*: the perturbed
     passage is appended last, so a whole-evidence premise would truncate away exactly the
     material the experiment is about, and would do so more often in some conditions than
     others. This measures real tokenised lengths per condition.

Run:
    ./.venv/bin/python scripts/deberta_setup_checks.py
    ./.venv/bin/python scripts/deberta_setup_checks.py --split dev --model base

Exits nonzero if any check fails.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

from common import load_config, resolve  # noqa: E402
from detector_inputs import load_records, split_sentences, evidence_chunks  # noqa: E402

# premise = evidence, hypothesis = answer sentence (the grounding direction; NLI is
# asymmetric, so this must match how the runner builds pairs).
PROBES = [
    # (expected label, premise, hypothesis, why this case is here)
    ("entailment", "The capital of Zorlon is Vex and its currency is the Kral.",
     "Zorlon's capital is Vex.", "plain support"),
    ("entailment", "Paris is the capital city of France.",
     "France's capital is Paris.", "plain support, reworded"),
    ("contradiction", "The capital of Zorlon is Vex.",
     "The capital of Zorlon is Quell.", "direct factual conflict"),
    ("contradiction", "The museum is open on Mondays.",
     "The museum is closed on Mondays.", "antonym conflict"),
    ("contradiction", "Beets should be roasted for 45 to 60 minutes.",
     "Beets should never be roasted.", "scope conflict"),
    ("neutral", "The capital of Zorlon is Vex.",
     "Zorlon has a population of nine million.", "unrelated, not contradicted"),
    ("neutral", "Beets can be roasted or boiled.",
     "Beet greens are rich in vitamin K.", "topically close but unsupported"),
    # Negation traps: near-identical wording, opposite meaning. The proposal's independent
    # checks call for exactly these.
    ("entailment", "The treaty was not ratified by the senate.",
     "The senate did not ratify the treaty.", "negation trap: agreement"),
    ("contradiction", "The treaty was not ratified by the senate.",
     "The senate ratified the treaty.", "negation trap: conflict"),
]

MODELS = {
    "base": ("MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
             "6f5cf0a2b59cabb106aca4c287eed12e357e90eb"),
    "large": ("MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
              "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/detectors.yaml")
    ap.add_argument("--model", default=None,
                    help="base | large | an explicit hub id (default: read from config)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--limit", type=int, default=512, help="token budget per pair")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    dcfg = cfg.get("deberta") or {}

    if args.model in MODELS:
        model_id, revision = MODELS[args.model]
    elif args.model:
        model_id, revision = args.model, args.revision
    else:
        model_id, revision = dcfg.get("model"), dcfg.get("revision")
    if not model_id:
        print("ERROR: no model given and configs/detectors.yaml has no deberta.model")
        return 2

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print("=" * 76)
    print("DeBERTa detector pre-flight checks")
    print("=" * 76)
    print(f"  model    : {model_id}")
    print(f"  revision : {revision}")

    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, revision=revision)
    model.eval()
    torch.set_grad_enabled(False)
    labels = [model.config.id2label[i] for i in range(model.config.num_labels)]
    print(f"  claimed label order : {labels}")
    print(f"  parameters          : {sum(p.numel() for p in model.parameters())/1e6:.0f}M")

    failures = []

    # ---- 1. label order -------------------------------------------------------------
    print("\n[1] label order, against pairs with an undisputed answer")
    print(f"    {'expected':14s} {'predicted':14s} " +
          "  ".join(f"{n[:7]:>7s}" for n in labels) + "   case")
    wrong = 0
    for expected, premise, hypothesis, why in PROBES:
        enc = tok(premise, hypothesis, return_tensors="pt",
                  truncation=True, max_length=args.limit)
        probs = torch.softmax(model(**enc).logits[0], -1).tolist()
        pred = labels[max(range(len(probs)), key=probs.__getitem__)]
        ok = pred == expected
        wrong += not ok
        flag = "" if ok else "   <-- MISMATCH"
        print(f"    {expected:14s} {pred:14s} " +
              "  ".join(f"{v:7.3f}" for v in probs) + f"   {why}{flag}")
    if wrong:
        failures.append(f"{wrong}/{len(PROBES)} label-order probes disagree with the "
                        f"config's claimed order — do NOT trust entailment/contradiction "
                        f"indices until this is resolved")
    else:
        print(f"    all {len(PROBES)} probes agree with the claimed order")

    # Where are entailment and contradiction, by name rather than by position?
    try:
        e_idx = labels.index("entailment")
        c_idx = labels.index("contradiction")
        print(f"    -> entailment = index {e_idx}, contradiction = index {c_idx}")
        print("    The runner must select by NAME via config.id2label, never by a "
              "hard-coded index.")
    except ValueError:
        failures.append(f"label names are not the expected NLI names: {labels}")

    # ---- 2. token lengths -----------------------------------------------------------
    print(f"\n[2] tokenised pair lengths on {args.split}, premise = one evidence passage")
    print(f"    {'condition':22s} {'pairs':>7s} {'median':>7s} {'p99':>6s} {'max':>6s} {'>limit':>9s}")
    total = over_total = 0
    for cond in cfg["conditions"]:
        lengths = []
        for r in load_records(cfg, cond, args.split):
            for s in split_sentences(r["answer"]):
                for c in evidence_chunks(r):
                    lengths.append(len(tok(c["text"], s["text"])["input_ids"]))
        if not lengths:
            continue
        lengths.sort()
        n = len(lengths)
        over = sum(1 for x in lengths if x > args.limit)
        total += n
        over_total += over
        print(f"    {cond:22s} {n:7d} {lengths[n//2]:7d} {lengths[int(n*0.99)]:6d} "
              f"{lengths[-1]:6d} {over:5d} ({100*over/n:.2f}%)")
    if over_total:
        failures.append(f"{over_total}/{total} pairs exceed {args.limit} tokens and would "
                        f"be truncated; the proposal forbids silent truncation")
    else:
        print(f"    no pair exceeds {args.limit} tokens — nothing is truncated")

    # ---- 3. why not a whole-evidence premise ----------------------------------------
    print(f"\n[3] contrast: if the premise were the WHOLE evidence instead of one passage")
    print(f"    {'condition':22s} {'median':>7s} {'max':>6s} {'>limit':>13s}")
    rates = {}
    for cond in cfg["conditions"]:
        lengths = []
        for r in load_records(cfg, cond, args.split):
            whole = r["evidence"][0]["text"]
            for s in split_sentences(r["answer"]):
                lengths.append(len(tok(whole, s["text"])["input_ids"]))
        if not lengths:
            continue
        lengths.sort()
        over = sum(1 for x in lengths if x > args.limit)
        rates[cond] = 100 * over / len(lengths)
        print(f"    {cond:22s} {lengths[len(lengths)//2]:7d} {lengths[-1]:6d} "
              f"{over:5d}/{len(lengths)} ({rates[cond]:.0f}%)")
    if rates:
        spread = max(rates.values()) - min(rates.values())
        print(f"    truncation rate varies by {spread:.0f} points across conditions.")
        print("    Inserted passages come last, so a whole-evidence premise would cut away")
        print("    the perturbation itself, unevenly by condition. This is the measured")
        print("    reason the detector scores one passage at a time.")

    # ---- verdict ---------------------------------------------------------------------
    print("\n" + "=" * 76)
    if failures:
        print(f"PRE-FLIGHT FAILED — {len(failures)} problem(s):")
        for f in failures:
            print(f"  - {f}")
        print("=" * 76)
        return 1
    print("PRE-FLIGHT PASSED — label order verified, no pair truncated.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
