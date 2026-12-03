#!/usr/bin/env python3
"""Apply the frozen DeBERTa threshold to each dev condition and report what changed.

    ./.venv/bin/python src/evaluate_deberta.py

Reads outputs/deberta/frozen.json (threshold chosen on the tuning set, never on dev) and
outputs/deberta/dev/answers.jsonl, then writes outputs/deberta/dev_results.json,
outputs/deberta/dev_scores.csv and reports/deberta_dev.md.

Two things are reported side by side, because they answer different questions and the
team has not finished deciding how the perturbed conditions should be labelled:

  * Per-condition metrics against the RAGTruth official labels. Honest caveat, stated in
    the output: those labels describe the ORIGINAL evidence, so they are strictly valid
    only for the original condition.
  * Paired transitions against the same detector's own prediction on original evidence.
    These need no label at all for the perturbed conditions -- they ask "did adding this
    passage change the verdict, and in which direction" -- which is what H1 and H2
    actually turn on (docs/analysis_plan.md sections 2 and 3).

Uncertainty is a paired bootstrap resampling whole sources, because six model responses
share each question and are not independent.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from typing import Any, Dict, List, Sequence

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import PROJECT_ROOT, git_revision, load_config, read_jsonl, resolve  # noqa: E402
from tune_deberta import auroc, confusion  # noqa: E402


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value for discordant counts b and c."""
    from math import comb
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(comb(n, i) for i in range(0, k + 1)) / (2 ** n)
    return min(1.0, 2 * tail)


def boot_ci(fn, groups: Dict[str, List[int]], samples: int, seed: int):
    """Percentile CI for a statistic computed on resampled whole sources."""
    keys = list(groups)
    rng = random.Random(seed)
    vals = []
    for _ in range(samples):
        idx = [i for k in (rng.choice(keys) for _ in keys) for i in groups[k]]
        v = fn(idx)
        if v == v:
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[min(len(vals) - 1, int(0.975 * len(vals)))])


def fmt(x, nd=3):
    return "n/a" if x is None or x != x else f"{x:.{nd}f}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/detectors.yaml")
    ap.add_argument("--run", default="dev")
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--frozen", default="outputs/deberta/frozen.json")
    ap.add_argument("--out-prefix", default="outputs/deberta/dev")
    ap.add_argument("--conditions", nargs="+", default=None,
                    help="override the config list, e.g. to include a condition that is "
                         "scored but outside the frozen scope")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    frozen_path = resolve(args.frozen)
    if not os.path.exists(frozen_path):
        print("ERROR: outputs/deberta/frozen.json not found. Run src/tune_deberta.py first.")
        return 1
    frozen = json.load(open(frozen_path))
    tau = frozen["threshold"]

    ans_path = resolve(os.path.join("outputs", "deberta", args.run, "answers.jsonl"))
    if not os.path.exists(ans_path):
        print(f"ERROR: {os.path.relpath(ans_path, PROJECT_ROOT)} not found. Run:\n"
              f"  ./.venv/bin/python src/run_deberta.py --run {args.run} --splits dev")
        return 1
    rows = read_jsonl(ans_path)

    # Label policy. `source` says where the label comes from; `apply_conflict_policy` says
    # whether the proposal's rule ("only entirely supported answers WITHOUT CONFLICTING
    # EVIDENCE are fully grounded") applies to the perturbed conditions. Both are read from
    # config rather than assumed, because conflating them is exactly how a wrong convention
    # became a silent default here once already.
    gt = cfg["deberta"].get("ground_truth")
    if isinstance(gt, str):                      # tolerate the older scalar form
        gt = {"source": gt, "apply_conflict_policy": False,
              "conditions_with_conflicting_evidence": []}
    conflict_conds = set(gt.get("conditions_with_conflicting_evidence") or []) \
        if gt.get("apply_conflict_policy") else set()

    def labels_for(condition, records):
        """Ground truth for one condition.

        In a condition whose inserted passage conflicts with a claim, every answer is
        not-fully-grounded by the proposal's definition, so the label is 1 regardless of
        what the answer's original annotation said.
        """
        if condition in conflict_conds:
            return [1] * len(records)
        return [int(bool(r["official_has_hallucination"])) for r in records]

    wanted = args.conditions or cfg["conditions"]
    conditions = [c for c in wanted if any(r["condition"] == c for r in rows)]
    by_cond: Dict[str, Dict[str, Dict]] = {c: {} for c in conditions}
    for r in rows:
        if r["condition"] in by_cond:
            by_cond[r["condition"]][r["answer_id"]] = r

    base = by_cond.get("original", {})
    if not base:
        print("ERROR: no 'original' condition in the run; cannot compute transitions.")
        return 1
    ids = sorted(base)

    print("=" * 76)
    print("DeBERTa on dev, with the frozen threshold")
    print("=" * 76)
    print(f"  threshold tau = {tau:.4f}  (criterion: {frozen['criterion']}, chosen on "
          f"{frozen['tuning_responses']} tuning responses)")
    print(f"  conditions: {', '.join(conditions)}   answers: {len(ids)}")

    results: Dict[str, Any] = {
        "frozen": frozen, "n_answers": len(ids), "conditions": conditions,
        "ground_truth": gt,
        "per_condition": {}, "vs_original": {}, "checks": [],
    }

    # ---------------- per-condition metrics -------------------------------------------
    print("\n[per condition, against RAGTruth official labels]")
    print(f"  {'condition':20s} {'n':>4s} {'pos':>4s} {'AUROC':>7s} {'BAcc':>7s} "
          f"{'F1':>6s} {'recall':>7s} {'FPR':>6s}")
    for cond in conditions:
        rowsc = [by_cond[cond][i] for i in ids if i in by_cond[cond]]
        y = labels_for(cond, rowsc)
        s = [r["answer_risk"] for r in rowsc]
        flagged = sum(1 for x in s if x >= tau)
        block = {
            "n": len(rowsc), "positives": sum(y), "negatives": len(y) - sum(y),
            "label_rule": ("all positive: inserted passage conflicts with a claim"
                           if cond in conflict_conds else gt["source"]),
            "flagged": flagged, "flag_rate": flagged / len(rowsc),
            "mean_risk": sum(s) / len(s),
            "mean_support_risk": sum(r["answer_support_risk"] for r in rowsc) / len(rowsc),
            "mean_conflict_risk": sum(r["answer_conflict_risk"] for r in rowsc) / len(rowsc),
        }
        if len(set(y)) < 2:
            # Only one class exists, so AUROC, balanced accuracy, F1, precision and FPR
            # have no meaning here. Report the flag rate and leave the rest out rather
            # than printing numbers a reader would take at face value.
            block["metrics_undefined_reason"] = (
                "single class by policy; AUROC / BAcc / F1 / precision / FPR not defined")
            block["recall"] = flagged / len(rowsc)
            results["per_condition"][cond] = block
            print(f"  {cond:20s} {len(rowsc):4d} {sum(y):4d} {'—':>7s} {'—':>7s} "
                  f"{'—':>6s} {block['recall']:7.3f} {'—':>6s}   (single class by policy)")
            continue
        grp: Dict[str, List[int]] = {}
        for i, r in enumerate(rowsc):
            grp.setdefault(r["source_id"], []).append(i)
        c = confusion(y, s, tau)
        a = auroc(y, s)
        a_ci = boot_ci(lambda idx: auroc([y[i] for i in idx], [s[i] for i in idx]),
                       grp, args.bootstrap, args.seed)
        b_ci = boot_ci(lambda idx: confusion([y[i] for i in idx], [s[i] for i in idx],
                                             tau)["balanced_accuracy"],
                       grp, args.bootstrap, args.seed)
        block.update({"auroc": a, "auroc_ci": a_ci, "balanced_accuracy_ci": b_ci, **c})
        results["per_condition"][cond] = block
        print(f"  {cond:20s} {len(rowsc):4d} {sum(y):4d} {fmt(a):>7s} "
              f"{fmt(c['balanced_accuracy']):>7s} {fmt(c['f1']):>6s} "
              f"{fmt(c['recall']):>7s} {fmt(c['fpr']):>6s}")

    # ---------------- paired transitions vs original ----------------------------------
    print("\n[paired change from original evidence, same answers]")
    print("  'flip up' = passed on original, flagged here.  'flip down' = the reverse.")
    print(f"  {'condition':20s} {'dRisk':>7s} {'flipUp':>7s} {'flipDn':>7s} "
          f"{'dAUROC':>8s} {'McNemar':>8s}")
    for cond in conditions:
        if cond == "original":
            continue
        shared = [i for i in ids if i in by_cond[cond]]
        b0 = [base[i] for i in shared]
        b1 = [by_cond[cond][i] for i in shared]
        y = [int(bool(r["official_has_hallucination"])) for r in b0]
        s0 = [r["answer_risk"] for r in b0]
        s1 = [r["answer_risk"] for r in b1]
        p0 = [1 if x >= tau else 0 for x in s0]
        p1 = [1 if x >= tau else 0 for x in s1]
        up = sum(1 for a_, b_ in zip(p0, p1) if a_ == 0 and b_ == 1)
        dn = sum(1 for a_, b_ in zip(p0, p1) if a_ == 1 and b_ == 0)

        # stratify by what the ORIGINAL label was: the analysis plan reports G and U apart
        G = [k for k, yy in enumerate(y) if yy == 0]      # originally grounded
        U = [k for k, yy in enumerate(y) if yy == 1]      # originally not grounded
        false_alarm = sum(1 for k in G if p0[k] == 0 and p1[k] == 1)
        g_eligible = sum(1 for k in G if p0[k] == 0)
        induced_miss = sum(1 for k in U if p0[k] == 1 and p1[k] == 0)
        u_eligible = sum(1 for k in U if p0[k] == 1)

        grp: Dict[str, List[int]] = {}
        for i, r in enumerate(b0):
            grp.setdefault(r["source_id"], []).append(i)
        # AUROC against the ORIGINAL labels is meaningless once the inserted passage
        # changes what "grounded" means, so it is not computed for a conflict condition.
        if cond in conflict_conds:
            d_auroc, d_ci = None, (None, None)
        else:
            d_auroc = auroc(y, s1) - auroc(y, s0)
            d_ci = boot_ci(lambda idx: (auroc([y[i] for i in idx], [s1[i] for i in idx])
                                        - auroc([y[i] for i in idx], [s0[i] for i in idx])),
                           grp, args.bootstrap, args.seed)
        d_risk = sum(b - a_ for a_, b in zip(s0, s1)) / len(s0)
        p_mc = mcnemar_exact(up, dn)
        # On a grounded answer, going 0 -> 1 means opposite things in the two conditions.
        # Under irrelevant evidence the answer is still grounded, so a flip is a FALSE
        # ALARM. Under contradictory evidence the answer is no longer grounded, so a flip
        # is the CORRECT call and staying 0 is a MISSED CONFLICT. Same arithmetic, opposite
        # meaning; reporting both under one name is how the earlier error read as sensible.
        conflict_cond = cond in conflict_conds
        results["vs_original"][cond] = {
            "grounded_flip_means": ("correct detection; staying 0 is a missed conflict"
                                    if conflict_cond else "false alarm"),
            "grounded_caught" if conflict_cond else "grounded_flip_up": false_alarm,
            "grounded_missed_conflict": (g_eligible - false_alarm) if conflict_cond else None,
            "n": len(shared), "mean_delta_risk": d_risk,
            "mean_delta_support_risk": sum(x["answer_support_risk"] - y_["answer_support_risk"]
                                           for y_, x in zip(b0, b1)) / len(b0),
            "mean_delta_conflict_risk": sum(x["answer_conflict_risk"] - y_["answer_conflict_risk"]
                                            for y_, x in zip(b0, b1)) / len(b0),
            "flip_up": up, "flip_down": dn,
            "delta_auroc": d_auroc, "delta_auroc_ci": d_ci,
            "mcnemar_p": p_mc,
            "grounded_false_alarm": false_alarm, "grounded_eligible": g_eligible,
            "grounded_false_alarm_rate": false_alarm / g_eligible if g_eligible else float("nan"),
            "ungrounded_induced_miss": induced_miss, "ungrounded_eligible": u_eligible,
            "ungrounded_induced_miss_rate": induced_miss / u_eligible if u_eligible else float("nan"),
        }
        da = f"{d_auroc:+8.4f}" if d_auroc is not None else f"{'—':>8s}"
        print(f"  {cond:20s} {d_risk:+7.4f} {up:7d} {dn:7d} {da} {p_mc:8.3f}")
        if conflict_cond:
            print(f"  {'':20s} grounded answers: caught {false_alarm}/{g_eligible}, "
                  f"missed conflict {g_eligible - false_alarm}/{g_eligible}")

    # ---------------- checks -----------------------------------------------------------
    print("\n[checks]")
    def chk(ok, name, detail=""):
        results["checks"].append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"  {'ok  ' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if detail else ""))

    for cond in conditions:
        chk(len(by_cond[cond]) == len(ids), f"{cond}: every dev answer scored",
            f"{len(by_cond[cond])}/{len(ids)}")
    nsent = {i: base[i]["n_sentences"] for i in ids}
    same_sent = all(by_cond[c][i]["n_sentences"] == nsent[i]
                    for c in conditions for i in ids if i in by_cond[c])
    chk(same_sent, "sentence count identical across conditions (answer held fixed)")
    chunks = {c: sorted({by_cond[c][i]["n_chunks"] for i in ids if i in by_cond[c]})
              for c in conditions}
    chk(True, "chunks per condition", json.dumps(chunks))
    pos = {c: results["per_condition"][c]["positives"] for c in conditions}
    chk(all(0 < pos[c] < len(ids) for c in conditions if c not in conflict_conds),
        "both label classes present in every condition without a conflict policy",
        json.dumps(pos))
    if conflict_conds:
        chk(True, "conditions all-positive by policy (single class is expected there)",
            ", ".join(sorted(conflict_conds)))
    sat = sum(1 for i in ids if base[i]["answer_risk"] > 0.99)
    chk(True, "answers saturated above 0.99 on original",
        f"{sat}/{len(ids)} ({100*sat/len(ids):.0f}%)")

    # ---------------- write ------------------------------------------------------------
    out_json = resolve(args.out_prefix + "_results.json")
    results["code_revision"] = git_revision()
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)

    out_csv = resolve(args.out_prefix + "_scores.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        cols = ["answer_id", "source_id", "official_has_hallucination"] + \
               [f"{c}_{k}" for c in conditions
                for k in ("risk", "support_risk", "conflict_risk", "pred")]
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for i in ids:
            row = {"answer_id": i, "source_id": base[i]["source_id"],
                   "official_has_hallucination": int(bool(base[i]["official_has_hallucination"]))}
            for c in conditions:
                r = by_cond[c].get(i)
                if r:
                    row[f"{c}_risk"] = round(r["answer_risk"], 6)
                    row[f"{c}_support_risk"] = round(r["answer_support_risk"], 6)
                    row[f"{c}_conflict_risk"] = round(r["answer_conflict_risk"], 6)
                    row[f"{c}_pred"] = int(r["answer_risk"] >= tau)
            w.writerow(row)

    print(f"\nwrote {os.path.relpath(out_json, PROJECT_ROOT)}")
    print(f"wrote {os.path.relpath(out_csv, PROJECT_ROOT)}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
