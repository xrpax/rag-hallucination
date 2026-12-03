#!/usr/bin/env python3
"""Choose and freeze the HHEM decision threshold on the tuning set, one per setting.

    ./.venv/bin/python src/tune_hhem.py --setting s1     # reads outputs/hhem/tune_s1/
    ./.venv/bin/python src/tune_hhem.py --setting s2     # reads outputs/hhem/tune_s2/

The tuning set is the one DeBERTa and MiniCheck tuned on: RAGTruth QA official train,
original evidence, every source that appears in our dev set excluded (3,776 responses).
It is scored by `run_hhem.py --set tune`. Dev is never read here.

Same procedure as src/tune_deberta.py, whose functions are reused so the three detectors
pick thresholds identically: threshold on answer risk maximising the criterion (default
balanced accuracy, as A and B used; F1 is reported alongside), source-level bootstrap for
the threshold's 5-95% range. S1 and S2 get separate thresholds because their answer risks
are on different scales.

Writes outputs/hhem/frozen_<setting>.json. Do not re-tune after seeing dev or test.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, git_revision, load_config, read_jsonl, resolve  # noqa: E402
from tune_deberta import auroc, best_threshold, bootstrap_threshold, confusion  # noqa: E402

PREMISE = {"s1": "each evidence chunk separately (passage-v1)",
           "s2": "all evidence chunks joined into one premise"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/detectors.yaml")
    ap.add_argument("--setting", choices=["s1", "s2"], required=True)
    ap.add_argument("--run", default=None, help="default: tune_<setting>")
    ap.add_argument("--criterion", default=None, choices=["balanced_accuracy", "f1"],
                    help="override configs hhem.threshold_criterion")
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None, help="default: outputs/hhem/frozen_<setting>.json")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    hcfg = cfg["hhem"]
    criterion = args.criterion or hcfg.get("threshold_criterion", "balanced_accuracy")
    run = args.run or f"tune_{args.setting}"
    run_dir = resolve(os.path.join("outputs", "hhem", run))

    meta_path = os.path.join(run_dir, "meta.json")
    if not os.path.exists(meta_path):
        print(f"ERROR: {os.path.relpath(meta_path, PROJECT_ROOT)} not found. Run:\n"
              f"  ./.venv/bin/python src/run_hhem.py --run {run} --set tune "
              f"--premise {'chunk' if args.setting == 's1' else 'full'}")
        return 1
    meta = json.load(open(meta_path))
    want = "chunk" if args.setting == "s1" else "full"
    if meta.get("set") != "tune" or meta.get("premise_mode") != want:
        print(f"ERROR: {run} is set={meta.get('set')} premise={meta.get('premise_mode')}; "
              f"expected set=tune premise={want}")
        return 1

    rows = [r for r in read_jsonl(os.path.join(run_dir, "answers.jsonl"))
            if r.get("answer_risk") is not None]
    y = [int(bool(r["official_has_hallucination"])) for r in rows]
    risk = [r["answer_risk"] for r in rows]
    groups = [r["source_id"] for r in rows]

    print("=" * 76)
    print(f"HHEM threshold selection, {args.setting.upper()} (tuning set only; dev not touched)")
    print("=" * 76)
    print(f"  responses {len(rows)}, hallucinated {sum(y)} ({100*sum(y)/len(y):.1f}%), "
          f"sources {len(set(groups))}, criterion {criterion}")
    a = auroc(y, risk)
    print(f"  AUROC on answer risk: {a:.3f}")

    results = {}
    for crit in ("balanced_accuracy", "f1"):
        tau, val = best_threshold(y, risk, crit)
        c = confusion(y, risk, tau)
        results[crit] = {"tau": tau, "value": val, "confusion": c}
        print(f"  [{crit}] tau = {tau:.4f} -> {val:.3f}   precision {c['precision']:.3f} "
              f"recall {c['recall']:.3f} specificity {c['specificity']:.3f} "
              f"F1 {c['f1']:.3f} BAcc {c['balanced_accuracy']:.3f}")

    tau = results[criterion]["tau"]
    lo, hi = bootstrap_threshold(y, risk, groups, criterion, args.bootstrap, args.seed)
    near_one = sum(1 for s in risk if s > 0.99)
    print(f"\n  FROZEN threshold = {tau:.4f} (bootstrap 5-95%: {lo:.4f} - {hi:.4f}); "
          f"flag when answer_risk >= threshold")
    print(f"  diagnostic: {near_one}/{len(risk)} answers have risk > 0.99")

    frozen = {
        "detector": "HHEM-2.1-Open", "setting": args.setting.upper(),
        "premise": PREMISE[args.setting],
        "model": hcfg["model"], "revision": hcfg["revision"], "device": hcfg["device"],
        "tuning_run": run, "tuning_set": "RAGTruth QA official train, original evidence, "
                                         "dev sources excluded (same as DeBERTa, MiniCheck)",
        "tuning_responses": len(rows), "tuning_hallucinated": sum(y),
        "tuning_prevalence": round(sum(y) / len(y), 4),
        "tuning_sources": len(set(groups)),
        "criterion": criterion, "threshold": tau,
        "threshold_bootstrap_5_95": [lo, hi],
        "tuning_auroc": a,
        "tuning_metrics_at_threshold": results[criterion]["confusion"],
        "both_criteria": results,
        "sentence_risk": "1 - max over premises of P(consistent)",
        "answer_risk": "max_sentence_risk",
        "decision_rule": "flag as hallucinated when answer_risk >= threshold",
        "saturated_above_0_99": near_one,
        "bootstrap_samples": args.bootstrap, "seed": args.seed,
        "scoring_code_revision": meta.get("code_revision"),
        "code_revision": git_revision(),
    }
    out = resolve(args.out or os.path.join("outputs", "hhem", f"frozen_{args.setting}.json"))
    with open(out, "w") as fh:
        json.dump(frozen, fh, indent=2)
    print(f"\nwrote {os.path.relpath(out, PROJECT_ROOT)}. Frozen: do not re-tune after "
          f"seeing dev or test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
