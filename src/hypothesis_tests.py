#!/usr/bin/env python3
"""The frozen H1 and H2 decision rules, shared by all three detectors.

This file is the *only* place either hypothesis is decided. It exists because three people
computing "the same" contrast separately will not compute the same contrast — one will use
unadjusted CIs, another will bootstrap over answers instead of sources, a third will round
differently — and the disagreement will surface after the test run, when it is too late.

Inputs are deliberately detector-agnostic: both hypotheses need only a **binary prediction**
and the **original label**, never a risk score. That removes the direction problem (DeBERTa
risk is higher-is-worse, MiniCheck support is lower-is-worse) and means every detector
feeds in the same four columns.

Prediction file format, one JSON object per (answer, condition):

    {"answer_id": "...", "source_id": "...", "condition": "original",
     "flagged": 0, "original_label": 1}

  flagged         the detector's decision at its own frozen threshold, 1 = hallucinated
  original_label  RAGTruth official label of the answer under ORIGINAL evidence.
                  Used for H1's F1 and to define H2's grounded stratum. The contradictory
                  condition's all-positive policy label is NOT used here: H1 is only
                  defined on the irrelevant levels, and H2 is a paired transition that
                  needs no perturbed-condition label.

Usage:
    python src/hypothesis_tests.py --predictions outputs/deberta/predictions.jsonl
    python src/hypothesis_tests.py --predictions ... --json out.json

Rules are from docs/analysis_plan.md sections 4 and 5, agreed 2026-12-02. Changing a rule
here changes what the team pre-registered; do not edit without the team.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Any, Dict, List, Sequence, Tuple

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import read_jsonl, resolve  # noqa: E402

# ---- frozen constants; see docs/analysis_plan.md -------------------------------------
DELTA = 0.05                 # minimum effect of interest
BOOTSTRAP = 10_000           # resamples, over SOURCES
ALPHA = 0.05
SEED = 42
H1_LEVELS = ("irrelevant_random", "irrelevant_topical")
H2_CONFLICT = "contradictory"
H2_CONTROL = "irrelevant_random"      # the matched control: verified identical insert slots


# --------------------------------------------------------------------------------------
# primitives
# --------------------------------------------------------------------------------------

def f1(flagged: Sequence[int], label: Sequence[int]) -> float:
    tp = sum(1 for f, y in zip(flagged, label) if f == 1 and y == 1)
    fp = sum(1 for f, y in zip(flagged, label) if f == 1 and y == 0)
    fn = sum(1 for f, y in zip(flagged, label) if f == 0 and y == 1)
    if tp == 0:
        return 0.0
    prec = tp / (tp + fp)
    rec = tp / (tp + fn)
    return 2 * prec * rec / (prec + rec)


def percentile_ci(values: List[float], level: float) -> Tuple[float, float]:
    """Two-sided percentile interval at the given confidence level."""
    v = sorted(values)
    if not v:
        return float("nan"), float("nan")
    lo_q = (1 - level) / 2
    hi_q = 1 - lo_q
    return v[int(lo_q * len(v))], v[min(len(v) - 1, int(hi_q * len(v)))]


def bootstrap_p(values: Sequence[float]) -> float:
    """Two-sided bootstrap p-value against a null of zero difference.

    Uses the (k+1)/(B+1) form so a p-value is never exactly 0, which would otherwise
    overstate certainty from a finite number of resamples.
    """
    b = len(values)
    if b == 0:
        return float("nan")
    ge = sum(1 for v in values if v >= 0)
    le = sum(1 for v in values if v <= 0)
    return min(1.0, 2 * min((ge + 1) / (b + 1), (le + 1) / (b + 1)))


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm step-down adjustment, with the usual monotonicity enforcement."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    out: Dict[str, float] = {}
    running = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, (m - i) * p)
        running = max(running, adj)          # adjusted p-values must not decrease
        out[k] = running
    return out


def resample_sources(groups: Dict[str, List[int]], rng: random.Random) -> List[int]:
    keys = list(groups)
    return [i for k in (rng.choice(keys) for _ in keys) for i in groups[k]]


# --------------------------------------------------------------------------------------
# H1
# --------------------------------------------------------------------------------------

def h1(by_cond: Dict[str, Dict[str, Dict]], levels=H1_LEVELS, delta=DELTA,
       n_boot=BOOTSTRAP, seed=SEED) -> Dict[str, Any]:
    """ΔF1 against original, per irrelevant level, Holm-corrected across levels.

    Supported   : Holm-adjusted p < alpha AND point estimate <= -delta
    Refuted     : the 95% CI lies entirely above -delta
    Inconclusive: otherwise

    The strict sensitivity reading is also returned: supported only if the entire
    multiplicity-adjusted CI lies below -delta. Holm has no standard confidence-interval
    analogue, so the adjusted CI uses the conservative Bonferroni level
    (1 - alpha/len(levels)); this is stated rather than hidden because it makes the strict
    reading slightly stricter than a literal Holm would be.
    """
    base = by_cond["original"]
    ids = sorted(base)
    groups: Dict[str, List[int]] = {}
    for i, a in enumerate(ids):
        groups.setdefault(base[a]["source_id"], []).append(i)

    y = [base[a]["original_label"] for a in ids]
    f0 = [base[a]["flagged"] for a in ids]
    present = [L for L in levels if L in by_cond]

    draws: Dict[str, List[float]] = {L: [] for L in present}
    point: Dict[str, float] = {}
    for L in present:
        f1_L = [by_cond[L][a]["flagged"] for a in ids]
        point[L] = f1(f1_L, y) - f1(f0, y)

    # One shared resample sequence, so the levels are compared on the same bootstrap
    # worlds rather than on independently drawn ones.
    rng = random.Random(seed)
    for _ in range(n_boot):
        idx = resample_sources(groups, rng)
        yy = [y[i] for i in idx]
        b0 = f1([f0[i] for i in idx], yy)
        for L in present:
            fL = [by_cond[L][ids[i]]["flagged"] for i in idx]
            draws[L].append(f1(fL, yy) - b0)

    raw_p = {L: bootstrap_p(draws[L]) for L in present}
    adj_p = holm(raw_p)
    adj_level = 1 - ALPHA / max(1, len(present))

    out: Dict[str, Any] = {"delta": delta, "bootstrap": n_boot, "seed": seed,
                           "f1_original": f1(f0, y), "levels": {}}
    for L in present:
        lo, hi = percentile_ci(draws[L], 1 - ALPHA)
        slo, shi = percentile_ci(draws[L], adj_level)
        supported = adj_p[L] < ALPHA and point[L] <= -delta
        refuted = lo > -delta
        verdict = "supported" if supported else ("refuted" if refuted else "inconclusive")
        out["levels"][L] = {
            "f1_condition": f1([by_cond[L][a]["flagged"] for a in ids], y),
            "delta_f1": point[L],
            "ci95": [lo, hi],
            "p_raw": raw_p[L], "p_holm": adj_p[L],
            "verdict": verdict,
            "strict": {
                "adjusted_ci_level": adj_level,
                "adjusted_ci": [slo, shi],
                "verdict": "supported" if shi < -delta
                           else ("refuted" if slo > -delta else "inconclusive"),
            },
        }
    return out


# --------------------------------------------------------------------------------------
# H2
# --------------------------------------------------------------------------------------

def h2(by_cond: Dict[str, Dict[str, Dict]], conflict=H2_CONFLICT, control=H2_CONTROL,
       delta=DELTA, n_boot=BOOTSTRAP, seed=SEED) -> Dict[str, Any]:
    """Δflip on grounded answers the detector passed on original evidence.

    Δflip = P(flag | conflict) − P(flag | control), over answers that are originally
    grounded (label 0) and were not flagged on original evidence.

    Supported   : CI excludes 0 AND point estimate >= delta
    Refuted     : the CI lies within (-delta, delta)
    Inconclusive: otherwise

    A flip means opposite things in the two conditions - a correct detection under
    conflict, a false alarm under the control - which is the whole point of the contrast.
    """
    base = by_cond["original"]
    if conflict not in by_cond or control not in by_cond:
        return {"error": f"need both {conflict!r} and {control!r}"}

    eligible = [a for a in sorted(base)
                if base[a]["original_label"] == 0 and base[a]["flagged"] == 0]
    groups: Dict[str, List[int]] = {}
    for i, a in enumerate(eligible):
        groups.setdefault(base[a]["source_id"], []).append(i)

    fc = [by_cond[conflict][a]["flagged"] for a in eligible]
    fk = [by_cond[control][a]["flagged"] for a in eligible]

    def rate(v, idx):
        return sum(v[i] for i in idx) / len(idx) if idx else float("nan")

    allidx = list(range(len(eligible)))
    point = rate(fc, allidx) - rate(fk, allidx)

    rng = random.Random(seed)
    draws = []
    for _ in range(n_boot):
        idx = resample_sources(groups, rng)
        draws.append(rate(fc, idx) - rate(fk, idx))
    lo, hi = percentile_ci(draws, 1 - ALPHA)
    p = bootstrap_p(draws)

    supported = (lo > 0 or hi < 0) and point >= delta
    refuted = lo > -delta and hi < delta
    return {
        "delta": delta, "bootstrap": n_boot, "seed": seed,
        "conflict_condition": conflict, "control_condition": control,
        "eligible_n": len(eligible),
        "caught_conflict": sum(fc), "flagged_control": sum(fk),
        "rate_conflict": rate(fc, allidx), "rate_control": rate(fk, allidx),
        "delta_flip": point, "ci95": [lo, hi], "p_raw": p,
        "verdict": "supported" if supported else ("refuted" if refuted else "inconclusive"),
    }


# --------------------------------------------------------------------------------------

def load(path: str) -> Dict[str, Dict[str, Dict]]:
    rows = read_jsonl(resolve(path))
    need = {"answer_id", "source_id", "condition", "flagged", "original_label"}
    missing = need - set(rows[0]) if rows else need
    if missing:
        raise SystemExit(f"ERROR: predictions file is missing fields {sorted(missing)}")
    by: Dict[str, Dict[str, Dict]] = {}
    for r in rows:
        by.setdefault(r["condition"], {})[r["answer_id"]] = r
    return by


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--label", default=None, help="detector name for the printout")
    ap.add_argument("--json", default=None, help="also write the verdicts here")
    ap.add_argument("--bootstrap", type=int, default=BOOTSTRAP)
    args = ap.parse_args()

    by = load(args.predictions)
    name = args.label or os.path.basename(os.path.dirname(resolve(args.predictions)))

    r1 = h1(by, n_boot=args.bootstrap)
    r2 = h2(by, n_boot=args.bootstrap)

    print("=" * 78)
    print(f"Frozen hypothesis tests — {name}")
    print(f"  delta={DELTA}  bootstrap={args.bootstrap} over sources  seed={SEED}")
    print("=" * 78)
    print(f"\nH1  (F1 on original = {r1['f1_original']:.3f})")
    print(f"  {'level':22s} {'dF1':>8s} {'95% CI':>20s} {'p(Holm)':>9s}  {'verdict':13s} strict")
    for L, v in r1["levels"].items():
        ci = f"[{v['ci95'][0]:+.3f},{v['ci95'][1]:+.3f}]"
        print(f"  {L:22s} {v['delta_f1']:+8.4f} {ci:>20s} {v['p_holm']:9.4f}  "
              f"{v['verdict']:13s} {v['strict']['verdict']}")

    print(f"\nH2  ({r2['conflict_condition']} vs {r2['control_condition']}, "
          f"grounded answers passed on original: n={r2['eligible_n']})")
    print(f"  caught under conflict : {r2['caught_conflict']}/{r2['eligible_n']} "
          f"= {r2['rate_conflict']:.3f}")
    print(f"  flagged under control : {r2['flagged_control']}/{r2['eligible_n']} "
          f"= {r2['rate_control']:.3f}")
    print(f"  delta_flip {r2['delta_flip']:+.4f}  95% CI "
          f"[{r2['ci95'][0]:+.4f},{r2['ci95'][1]:+.4f}]  p={r2['p_raw']:.4f}")
    print(f"  VERDICT: {r2['verdict']}")
    print("=" * 78)

    if args.json:
        with open(resolve(args.json), "w") as fh:
            json.dump({"detector": name, "h1": r1, "h2": r2}, fh, indent=2)
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
