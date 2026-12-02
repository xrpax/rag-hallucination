#!/usr/bin/env python3
"""Choose and freeze the DeBERTa decision threshold, before dev is ever looked at.

    ./.venv/bin/python src/tune_deberta.py

Reads the tuning-set scores produced by run_deberta.py (RAGTruth QA official train,
original evidence, every source that appears in our dev set excluded) and picks one
threshold on answer risk. The result is written to outputs/deberta/frozen.json and is not
revisited: evaluate_deberta.py applies it unchanged to every dev condition.

Why a separate tuning set rather than dev: it keeps dev a genuine held-out check, and it
is what MiniCheck did, so the two detectors' thresholds are comparable. See
configs/detectors.yaml -> deberta.tuning_set.

Two criteria are computed because the team has not fixed one (docs/analysis_plan.md
decision 2):

  * balanced accuracy -- insensitive to how many positives there are. The tuning set is
    31.9% hallucinated but dev and test are 50% by construction, so a threshold chosen
    this way transfers across that gap. MiniCheck used it.
  * F1 -- named in the proposal, but it moves with prevalence, so a threshold tuned at
    31.9% positives is not the F1-optimal threshold at 50%.

Both are reported; `criterion` in the config decides which is frozen.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, git_revision, load_config, read_jsonl, resolve  # noqa: E402


# --------------------------------------------------------------------------------------
# Metrics (kept dependency-free: no numpy/sklearn needed)
# --------------------------------------------------------------------------------------

def auroc(y: Sequence[int], score: Sequence[float]) -> float:
    """Area under the ROC curve, by rank, with ties averaged."""
    pairs = sorted(zip(score, y))
    n = len(pairs)
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg
        i = j + 1
    pos = sum(1 for _, yy in pairs if yy == 1)
    neg = n - pos
    if pos == 0 or neg == 0:
        return float("nan")
    rank_sum = sum(r for r, (_, yy) in zip(ranks, pairs) if yy == 1)
    return (rank_sum - pos * (pos + 1) / 2.0) / (pos * neg)


def confusion(y: Sequence[int], score: Sequence[float], tau: float) -> Dict[str, Any]:
    """Flag as hallucinated when risk >= tau."""
    tp = fp = tn = fn = 0
    for yy, s in zip(y, score):
        pred = 1 if s >= tau else 0
        if yy == 1 and pred == 1:
            tp += 1
        elif yy == 0 and pred == 1:
            fp += 1
        elif yy == 0 and pred == 0:
            tn += 1
        else:
            fn += 1
    recall = tp / (tp + fn) if tp + fn else float("nan")      # sensitivity / TPR
    spec = tn / (tn + fp) if tn + fp else float("nan")        # specificity / TNR
    prec = tp / (tp + fp) if tp + fp else float("nan")
    f1 = (2 * prec * recall / (prec + recall)
          if prec == prec and recall == recall and prec + recall else 0.0)
    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": prec, "recall": recall, "specificity": spec,
        "fpr": 1 - spec if spec == spec else float("nan"),
        "fnr": 1 - recall if recall == recall else float("nan"),
        "f1": f1,
        "balanced_accuracy": (recall + spec) / 2 if recall == recall and spec == spec else float("nan"),
        "accuracy": (tp + tn) / max(1, tp + fp + tn + fn),
    }


def candidate_thresholds(scores: Sequence[float]) -> List[float]:
    """Midpoints between consecutive distinct scores, plus the ends."""
    uniq = sorted(set(scores))
    mids = [(a + b) / 2 for a, b in zip(uniq, uniq[1:])]
    return [uniq[0] - 1e-9] + mids + [uniq[-1] + 1e-9]


def best_threshold(y: Sequence[int], score: Sequence[float],
                   criterion: str) -> Tuple[float, float]:
    """Threshold maximising the criterion; ties broken toward the lower threshold.

    Single sweep over the sorted scores rather than re-scoring every candidate against
    every item. The naive version is O(n^2), which is ~1.3 s at n=3776 and therefore
    ~20 minutes across a 1000-sample bootstrap; this is O(n log n). Verified to return
    exactly the same thresholds as the naive version, including with tied scores.
    """
    n = len(y)
    if n == 0:
        return None, float("nan")
    P = sum(y)
    N = n - P

    # Thresholds ascend; the number predicted positive descends. Walk the distinct score
    # values from low to high, tracking how many items (and how many positives) remain at
    # or above the current cut.
    order = sorted(range(n), key=lambda i: score[i])
    uniq = sorted(set(score))

    # counts of items / positives at or above each distinct value
    at_or_above_n = {}
    at_or_above_p = {}
    cum_n = 0
    cum_p = 0
    for i in reversed(order):
        cum_n += 1
        cum_p += y[i]
        at_or_above_n[score[i]] = cum_n
        at_or_above_p[score[i]] = cum_p

    def metric(tp: int, fp: int) -> float:
        recall = tp / P if P else float("nan")
        spec = (N - fp) / N if N else float("nan")
        if criterion == "balanced_accuracy":
            if recall != recall or spec != spec:
                return float("nan")
            return (recall + spec) / 2
        prec = tp / (tp + fp) if tp + fp else float("nan")
        if prec != prec or recall != recall or prec + recall == 0:
            return 0.0
        return 2 * prec * recall / (prec + recall)

    # Start from "nothing chosen", exactly like the reference: a candidate is only
    # accepted if its metric is a real number. With a single-class input every metric is
    # NaN and both versions return (None, -1.0) rather than an arbitrary threshold.
    best_tau, best_val = None, -1.0
    # candidate 1: below everything -> all predicted positive
    val = metric(P, N)
    if val == val and val > best_val:
        best_tau, best_val = uniq[0] - 1e-9, val
    # candidates 2..m: midpoints; predicted positive = scores >= uniq[i]
    for i in range(1, len(uniq)):
        k = at_or_above_n[uniq[i]]
        tp = at_or_above_p[uniq[i]]
        val = metric(tp, k - tp)
        if val == val and val > best_val:
            best_tau, best_val = (uniq[i - 1] + uniq[i]) / 2, val
    # candidate m+1: above everything -> nothing predicted positive
    val = metric(0, 0)
    if val == val and val > best_val:
        best_tau, best_val = uniq[-1] + 1e-9, val
    return best_tau, best_val


def best_threshold_naive(y: Sequence[int], score: Sequence[float],
                         criterion: str) -> Tuple[float, float]:
    """Reference implementation, kept so the fast path can be checked against it."""
    best_tau, best_val = None, -1.0
    for tau in candidate_thresholds(score):
        val = confusion(y, score, tau)[criterion]
        if val == val and val > best_val:
            best_tau, best_val = tau, val
    return best_tau, best_val


def bootstrap_threshold(y: Sequence[int], score: Sequence[float], groups: Sequence[str],
                        criterion: str, samples: int, seed: int) -> Tuple[float, float]:
    """Percentile interval for the chosen threshold, resampling whole sources.

    Responses from one question are correlated (six models answer each), so resampling
    individual responses would understate the uncertainty.
    """
    by_group: Dict[str, List[int]] = {}
    for i, g in enumerate(groups):
        by_group.setdefault(g, []).append(i)
    keys = list(by_group)
    rng = random.Random(seed)
    taus = []
    for _ in range(samples):
        idx = [i for k in (rng.choice(keys) for _ in keys) for i in by_group[k]]
        yy = [y[i] for i in idx]
        ss = [score[i] for i in idx]
        if len(set(yy)) < 2:
            continue
        t, _ = best_threshold(yy, ss, criterion)
        taus.append(t)
    taus.sort()
    if not taus:
        return float("nan"), float("nan")
    return taus[int(0.05 * len(taus))], taus[min(len(taus) - 1, int(0.95 * len(taus)))]


# --------------------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/detectors.yaml")
    ap.add_argument("--run", default="tune", help="run folder under outputs/deberta/")
    ap.add_argument("--criterion", default=None,
                    choices=["balanced_accuracy", "f1"],
                    help="override configs deberta.threshold_criterion")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="outputs/deberta/frozen.json",
                    help="where to write the frozen settings (rehearsals should not "
                         "overwrite the real one)")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    dcfg = cfg["deberta"]
    criterion = args.criterion or dcfg.get("threshold_criterion", "balanced_accuracy")

    path = resolve(os.path.join("outputs", "deberta", args.run, "answers.jsonl"))
    if not os.path.exists(path):
        print(f"ERROR: {os.path.relpath(path, PROJECT_ROOT)} not found.\n"
              f"Run: ./.venv/bin/python src/run_deberta.py --run {args.run} --set tune")
        return 1
    rows = read_jsonl(path)
    rows = [r for r in rows if r.get("answer_risk") is not None]

    y = [int(bool(r["official_has_hallucination"])) for r in rows]
    risk = [r["answer_risk"] for r in rows]
    groups = [r["source_id"] for r in rows]

    print("=" * 76)
    print("DeBERTa threshold selection (tuning set only; dev is not touched)")
    print("=" * 76)
    print(f"  responses      : {len(rows)}")
    print(f"  hallucinated   : {sum(y)} ({100*sum(y)/len(y):.1f}%)")
    print(f"  unique sources : {len(set(groups))}")
    print(f"  criterion      : {criterion}")

    a = auroc(y, risk)
    print(f"\n  AUROC on answer risk : {a:.3f}")

    # Both criteria, so the choice can be revisited without re-scoring.
    results = {}
    for crit in ("balanced_accuracy", "f1"):
        tau, val = best_threshold(y, risk, crit)
        c = confusion(y, risk, tau)
        results[crit] = {"tau": tau, "value": val, "confusion": c}
        print(f"\n  [{crit}] best tau = {tau:.4f}  ->  {crit} {val:.3f}")
        print(f"      precision {c['precision']:.3f}  recall {c['recall']:.3f}  "
              f"specificity {c['specificity']:.3f}  F1 {c['f1']:.3f}  "
              f"BAcc {c['balanced_accuracy']:.3f}")

    tau = results[criterion]["tau"]
    lo, hi = bootstrap_threshold(y, risk, groups, criterion, args.bootstrap, args.seed)
    print(f"\n  FROZEN threshold = {tau:.4f}   (bootstrap 5-95%: {lo:.4f} - {hi:.4f})")
    print(f"  Flag an answer as hallucinated when answer_risk >= {tau:.4f}")

    # A saturation warning: if answer risk piles up near 1, max-over-sentences is
    # swamping the signal and the threshold will sit in a dense region.
    near_one = sum(1 for s in risk if s > 0.99)
    print(f"\n  diagnostic: {near_one}/{len(risk)} ({100*near_one/len(risk):.0f}%) "
          f"answers have risk > 0.99")
    if near_one > 0.5 * len(risk):
        print("    ** more than half the tuning answers are saturated at the top of the "
              "scale.\n       max-over-sentences may be limiting this detector; worth "
              "reporting alongside\n       the headline numbers.")

    frozen = {
        "detector": "DeBERTa-v3-NLI",
        "model": dcfg["model"], "revision": dcfg["revision"], "device": dcfg["device"],
        "tuning_run": args.run,
        "tuning_responses": len(rows), "tuning_hallucinated": sum(y),
        "tuning_prevalence": round(sum(y) / len(y), 4),
        "tuning_sources": len(set(groups)),
        "criterion": criterion,
        "threshold": tau,
        "threshold_bootstrap_5_95": [lo, hi],
        "tuning_auroc": a,
        "tuning_metrics_at_threshold": results[criterion]["confusion"],
        "both_criteria": results,
        "sentence_risk": dcfg["sentence_risk"], "answer_risk": dcfg["answer_risk"],
        "decision_rule": "flag as hallucinated when answer_risk >= threshold",
        "saturated_above_0_99": near_one,
        "bootstrap_samples": args.bootstrap, "seed": args.seed,
        "code_revision": git_revision(),
    }
    out = resolve(args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as fh:
        json.dump(frozen, fh, indent=2)
    print(f"\nwrote {os.path.relpath(out, PROJECT_ROOT)}")
    print("This threshold is now frozen. Do not re-tune after seeing dev or test.")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
