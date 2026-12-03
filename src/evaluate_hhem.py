#!/usr/bin/env python3
"""Apply the frozen HHEM threshold to each dev condition, per setting.

    ./.venv/bin/python src/evaluate_hhem.py --setting s1    # dev_s1 + frozen_s1.json
    ./.venv/bin/python src/evaluate_hhem.py --setting s2    # dev_s2 + frozen_s2.json

Mirrors src/evaluate_deberta.py (same metrics, same source-level bootstrap, same
transition definitions) so the detectors' dev results read alike. Conditions come from
--conditions if given, otherwise from configs/detectors.yaml -> conditions. The pipeline
(scripts/run_hhem_pipeline.sh) passes all four, including `irrelevant_topical`, which is
back in scope (docs/analysis_plan.md section 2) while the config list still omits it.

  * Per condition, against the ground truth in configs/detectors.yaml -> hhem.ground_truth
    (same convention as DeBERTa): RAGTruth official labels, except that a condition with
    conflicting evidence is all-positive by the proposal's rule. There AUROC, balanced
    accuracy, F1 and FPR are undefined and are not reported; only the flag rate is.
  * Paired transitions against HHEM's own prediction on original evidence. Under
    irrelevant evidence a clean answer flipping to flagged is a false alarm; under
    contradictory evidence it is a caught conflict, and staying unflagged is a miss.
  * The two pre-specified contrasts, computed on dev for information only (the decision
    is made on test): H1 dF1 = F1(irrelevant_random) - F1(original); H2 dflip =
    P(flag | contradictory) - P(flag | irrelevant_random) on officially clean answers
    that HHEM passed on original evidence.

Writes outputs/hhem/dev_<setting>_results.json and outputs/hhem/dev_<setting>_scores.csv.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, git_revision, load_config, read_jsonl, resolve  # noqa: E402
from evaluate_deberta import boot_ci, fmt, mcnemar_exact  # noqa: E402
from tune_deberta import auroc, confusion  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/detectors.yaml")
    ap.add_argument("--setting", choices=["s1", "s2"], required=True)
    ap.add_argument("--split", default="dev", choices=["dev", "test"],
                    help="which split to evaluate; the frozen threshold is unchanged")
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="conditions to evaluate (default: configs/detectors.yaml -> "
                         "conditions); same option as evaluate_deberta.py")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    s = args.setting
    sp = args.split
    frozen_path = resolve(f"outputs/hhem/frozen_{s}.json")
    ans_path = resolve(f"outputs/hhem/{sp}_{s}/answers.jsonl")
    for p, fix in ((frozen_path, f"src/tune_hhem.py --setting {s}"),
                   (ans_path, f"src/run_hhem.py --run {sp}_{s} --splits {sp}")):
        if not os.path.exists(p):
            print(f"ERROR: {os.path.relpath(p, PROJECT_ROOT)} not found. Run {fix}")
            return 1
    frozen = json.load(open(frozen_path))
    tau = frozen["threshold"]
    rows = read_jsonl(ans_path)

    wanted = args.conditions or cfg["conditions"]
    missing = [c for c in wanted if not any(r["condition"] == c for r in rows)]
    if missing:
        print(f"ERROR: {os.path.relpath(ans_path, PROJECT_ROOT)} has no scores for "
              f"{missing}; score them with run_hhem.py first")
        return 1
    conditions = list(wanted)
    if conditions[0] != "original":
        print("ERROR: --conditions must start with original (transitions are against it)")
        return 1
    by: Dict[str, Dict[str, Dict]] = {c: {} for c in conditions}
    for r in rows:
        if r["condition"] in by:
            by[r["condition"]][r["answer_id"]] = r
    base = by["original"]
    ids = sorted(base)
    y = [int(bool(base[i]["official_has_hallucination"])) for i in ids]
    groups: Dict[str, List[int]] = {}
    for k, i in enumerate(ids):
        groups.setdefault(base[i]["source_id"], []).append(k)
    gt = cfg["hhem"]["ground_truth"]
    conflict = set(gt.get("conditions_with_conflicting_evidence") or []) \
        if gt.get("apply_conflict_policy") else set()
    risk = {c: [by[c][i]["answer_risk"] for i in ids] for c in conditions}
    pred = {c: [int(x >= tau) for x in risk[c]] for c in conditions}

    print("=" * 76)
    print(f"HHEM {s.upper()} on {sp}, frozen threshold {tau:.4f} ({frozen['criterion']}, "
          f"chosen on {frozen['tuning_responses']} tuning responses)")
    print("=" * 76)
    res: Dict[str, Any] = {"setting": s.upper(), "frozen": frozen, "n_answers": len(ids),
                           "conditions": conditions,
                           "ground_truth": gt,
                           "per_condition": {}, "vs_original": {}, "contrasts": {},
                           "checks": []}

    print("\n[per condition; conditions with conflicting evidence are all-positive, "
          "so only the flag rate is defined there]")
    print(f"  {'condition':20s} {'AUROC':>7s} {'BAcc':>7s} {'F1':>6s} {'recall':>7s} "
          f"{'FPR':>6s} {'flagged':>8s}")
    for c in conditions:
        sc = risk[c]
        if c in conflict:
            res["per_condition"][c] = {"n": len(ids), "positives": len(ids), "negatives": 0,
                                       "single_class": True, "flagged": sum(pred[c]),
                                       "flag_rate": sum(pred[c]) / len(ids),
                                       "mean_risk": sum(sc) / len(sc)}
            print(f"  {c:20s} {'—':>7s} {'—':>7s} {'—':>6s} "
                  f"{fmt(sum(pred[c]) / len(ids)):>7s} {'—':>6s} {sum(pred[c]):5d}/{len(ids)}"
                  f"   (single class: recall = flag rate)")
            continue
        cm = confusion(y, sc, tau)
        a_ci = boot_ci(lambda idx: auroc([y[i] for i in idx], [sc[i] for i in idx]),
                       groups, args.bootstrap, args.seed)
        b_ci = boot_ci(lambda idx: confusion([y[i] for i in idx], [sc[i] for i in idx],
                                             tau)["balanced_accuracy"],
                       groups, args.bootstrap, args.seed)
        res["per_condition"][c] = {"n": len(ids), "positives": sum(y),
                                   "auroc": auroc(y, sc), "auroc_ci": a_ci,
                                   "balanced_accuracy_ci": b_ci, **cm,
                                   "flagged": sum(pred[c]),
                                   "flag_rate": sum(pred[c]) / len(ids),
                                   "mean_risk": sum(sc) / len(sc)}
        print(f"  {c:20s} {fmt(auroc(y, sc)):>7s} {fmt(cm['balanced_accuracy']):>7s} "
              f"{fmt(cm['f1']):>6s} {fmt(cm['recall']):>7s} {fmt(cm['fpr']):>6s} "
              f"{sum(pred[c]):5d}/{len(ids)}")

    print("\n[paired change from original evidence]  flipUp = passed on original, flagged here;"
          "\n  G 0->1 is a false alarm under irrelevant evidence, a caught conflict under "
          "contradictory")
    print(f"  {'condition':20s} {'dRisk':>8s} {'risk↑':>6s} {'risk↓':>6s} {'flipUp':>7s} "
          f"{'flipDn':>7s} {'G 0->1':>9s} {'U 1->0':>9s} {'McNemar':>8s}")
    p0, s0 = pred["original"], risk["original"]
    G = [k for k in range(len(ids)) if y[k] == 0 and p0[k] == 0]
    U = [k for k in range(len(ids)) if y[k] == 1 and p0[k] == 1]
    for c in conditions:
        if c == "original":
            continue
        p1, s1 = pred[c], risk[c]
        up = sum(a == 0 and b == 1 for a, b in zip(p0, p1))
        dn = sum(a == 1 and b == 0 for a, b in zip(p0, p1))
        r_up = sum(b > a + 1e-6 for a, b in zip(s0, s1))
        r_dn = sum(b < a - 1e-6 for a, b in zip(s0, s1))
        fa = sum(p1[k] for k in G)
        im = sum(1 - p1[k] for k in U)
        d_risk = sum(b - a for a, b in zip(s0, s1)) / len(s0)
        cc = c in conflict
        res["vs_original"][c] = {
            "n": len(ids), "mean_delta_risk": d_risk,
            "risk_increased": r_up, "risk_decreased": r_dn,
            "flip_up": up, "flip_down": dn, "mcnemar_p": mcnemar_exact(up, dn),
            "grounded_eligible": len(G),
            "grounded_flip_means": ("correct detection; staying 0 is a missed conflict"
                                    if cc else "false alarm"),
            ("grounded_caught" if cc else "grounded_false_alarm"): fa,
            "grounded_missed_conflict": (len(G) - fa) if cc else None,
            "ungrounded_induced_miss": im, "ungrounded_eligible": len(U),
        }
        print(f"  {c:20s} {d_risk:+8.4f} {r_up:6d} {r_dn:6d} {up:7d} {dn:7d} "
              f"{fa:4d}/{len(G):<4d} {im:4d}/{len(U):<4d} {mcnemar_exact(up, dn):8.3f}")
        if cc:
            print(f"  {'':20s} clean answers: caught {fa}/{len(G)}, "
                  f"missed conflict {len(G) - fa}/{len(G)}")

    print("\n[pre-specified contrasts, dev only — information, not the decision]")
    if "irrelevant_random" in conditions:
        def d_f1(idx):
            yy = [y[i] for i in idx]
            return (confusion(yy, [risk["irrelevant_random"][i] for i in idx], tau)["f1"]
                    - confusion(yy, [s0[i] for i in idx], tau)["f1"])
        v = d_f1(list(range(len(ids))))
        ci = boot_ci(d_f1, groups, args.bootstrap, args.seed)
        res["contrasts"]["H1_delta_f1"] = {"value": v, "ci95": ci}
        print(f"  H1  dF1 (irrelevant_random - original) = {v:+.3f}  "
              f"95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    if {"irrelevant_random", "contradictory"} <= set(conditions):
        Gset = set(G)

        def d_flip(idx):
            g = [i for i in idx if i in Gset]
            if not g:
                return float("nan")
            return (sum(pred["contradictory"][i] for i in g)
                    - sum(pred["irrelevant_random"][i] for i in g)) / len(g)
        v = d_flip(list(range(len(ids))))
        ci = boot_ci(d_flip, groups, args.bootstrap, args.seed)
        nc = sum(pred["contradictory"][k] for k in G)
        ni = sum(pred["irrelevant_random"][k] for k in G)
        res["contrasts"]["H2_delta_flip"] = {"value": v, "ci95": ci, "eligible": len(G),
                                             "flagged_contradictory": nc,
                                             "flagged_irrelevant_random": ni}
        print(f"  H2  dflip (contradictory - irrelevant_random), {len(G)} eligible: "
              f"{nc} vs {ni} flagged -> {v:+.3f}  95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")

    print("\n[checks]")

    def chk(ok, name, detail=""):
        res["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))
    for c in conditions:
        chk(len(by[c]) == len(ids), f"{c}: every dev answer scored", f"{len(by[c])}/{len(ids)}")
    chk(all(by[c][i]["n_sentences"] == base[i]["n_sentences"] for c in conditions for i in ids),
        "sentence count identical across conditions (answer held fixed)")
    if s == "s1":
        rose = sum(risk[c][k] > s0[k] + 1e-6 for c in conditions for k in range(len(ids)))
        chk(rose == 0, "S1: answer risk never rises when a passage is added (max-support)",
            f"{rose} rises")
    sat = sum(x > 0.99 for x in s0)
    chk(True, "answers saturated above 0.99 on original", f"{sat}/{len(ids)}")

    res["code_revision"] = git_revision()
    out_json = resolve(f"outputs/hhem/{sp}_{s}_results.json")
    with open(out_json, "w") as fh:
        json.dump(res, fh, indent=2)
    out_csv = resolve(f"outputs/hhem/{sp}_{s}_scores.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        cols = ["answer_id", "source_id", "official_has_hallucination"] + \
               [f"{c}_{k}" for c in conditions for k in ("risk", "pred")]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for k, i in enumerate(ids):
            row = {"answer_id": i, "source_id": base[i]["source_id"],
                   "official_has_hallucination": y[k]}
            for c in conditions:
                row[f"{c}_risk"] = round(risk[c][k], 6)
                row[f"{c}_pred"] = pred[c][k]
            w.writerow(row)
    print(f"\nwrote {os.path.relpath(out_json, PROJECT_ROOT)}, "
          f"{os.path.relpath(out_csv, PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
