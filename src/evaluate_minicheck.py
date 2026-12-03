"""Apply the frozen MiniCheck setup to every dev condition and write the report.

Nothing here is tuned: settings and threshold come from outputs/minicheck/frozen.json (tune_minicheck.py).
Outputs:
    outputs/minicheck/dev_results.json   every number in the report
    outputs/minicheck/dev_scores.csv     one row per (condition, response): support score, prediction
    reports/minicheck_dev.md            the written report

    ./.venv/bin/python src/evaluate_minicheck.py

Second version, for comparison with HHEM's first dev summary (scripts/hhem_dev_summary.py):
the same frozen aggregation, but the threshold is chosen on dev `original` itself (max F1,
in-sample). Not a held-out result. Writes outputs/minicheck/devtuned/ and reports/minicheck_devtuned.md;
the frozen-threshold outputs above are left untouched.

    ./.venv/bin/python src/evaluate_minicheck.py --threshold dev-maxf1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import numpy as np

from minicheck_common import (REPORTS_DIR, SEGMENTATION, auroc, best_threshold, best_threshold_f1, bootstrap_ci,
                       check_segmentation, claims_of, confusion, fmt, load_config,
                       mcnemar_exact, out_dir, overlaps_span, read_jsonl, response_support,
                       rpath, score_path, write_json)


def load_scores(od: str, cond: str, chunk: int, split: str = "dev") -> Dict[str, Dict[str, Any]]:
    p = score_path(od, f"{split}_{cond}", chunk)
    if not os.path.exists(p):
        return {}
    rows = read_jsonl(p)
    check_segmentation(rows, p)
    return {r["answer_id"]: r for r in rows}


def support_of(row, sel) -> float:
    return response_support([c["prob"] for c in row["claims"]], sel["aggregation"])


def metrics_block(y, sup, tau, boot, seed) -> Dict[str, Any]:
    y = np.asarray(y)
    sup = np.asarray(sup)
    m = {
        "n": int(len(y)), "n_hallucinated": int(y.sum()),
        "auroc": auroc(y, 1 - sup),
        "auroc_95ci": bootstrap_ci(lambda i: auroc(y[i], 1 - sup[i]), len(y), boot, seed),
        "at_frozen_tau": confusion(y, sup, tau),
        "at_0.5": confusion(y, sup, 0.5),
        "support_median_hallucinated": float(np.median(sup[y == 1])),
        "support_median_clean": float(np.median(sup[y == 0])),
    }
    m["at_frozen_tau"]["balanced_accuracy_95ci"] = bootstrap_ci(
        lambda i: confusion(y[i], sup[i], tau)["balanced_accuracy"] if 0 < y[i].sum() < len(i) else float("nan"),
        len(y), boot, seed)
    # Oracle: the best threshold for THIS condition. Not a result (it peeks at labels);
    # only shows how much of any drop is threshold drift rather than lost ranking.
    t_or, ba_or = best_threshold(y, sup)
    m["oracle_tau_diagnostic"] = {"tau": t_or, "balanced_accuracy": ba_or}
    return m


H1_DELTA = 0.05          # minimum effect of interest (docs/analysis_plan.md section 4)
H1_BOOT = 10000          # resamples for the H1 contrast, as the plan specifies


def source_bootstrap_ci(fn, groups: List[np.ndarray], samples: int, seed: int) -> Tuple[float, float]:
    """Percentile 95% CI of fn(idx), resampling whole sources (clusters of answers)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(samples):
        pick = rng.integers(0, len(groups), len(groups))
        v = fn(np.concatenate([groups[k] for k in pick]))
        if v == v:
            vals.append(v)
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def h1_verdict(d: float, ci: Tuple[float, float], delta: float = H1_DELTA) -> Dict[str, str]:
    """Both decision wordings in docs/analysis_plan.md section 4; the team picks one."""
    def refuted():
        return ci[0] > -delta
    strict = "supported" if ci[1] < -delta else ("refuted" if refuted() else "inconclusive")
    standard = "supported" if (ci[1] < 0 and d <= -delta) else ("refuted" if refuted() else "inconclusive")
    return {"strict": strict, "standard": standard}


def paired_vs_original(y, s0, s1, tau, boot, seed, groups=None) -> Dict[str, Any]:
    y, s0, s1 = map(np.asarray, (y, s0, s1))
    p0, p1 = s0 < tau, s1 < tau
    c0, c1 = p0 == (y == 1), p1 == (y == 1)
    d = s1 - s0
    idx_all = np.arange(len(y))
    dauc = auroc(y, 1 - s1) - auroc(y, 1 - s0)
    ci = bootstrap_ci(lambda i: auroc(y[i], 1 - s1[i]) - auroc(y[i], 1 - s0[i]), len(y), boot, seed)
    f1 = lambda i, s: confusion(y[i], s[i], tau)["f1"]
    df1 = f1(idx_all, s1) - f1(idx_all, s0)
    if groups is None:
        groups = [np.array([k]) for k in idx_all]
    df1_ci = source_bootstrap_ci(lambda i: f1(i, s1) - f1(i, s0), groups, H1_BOOT, seed)
    return {
        "f1_original": f1(idx_all, s0), "f1_condition": f1(idx_all, s1),
        "f1_change": df1, "f1_change_95ci": df1_ci,
        "f1_change_ci_method": f"paired bootstrap over {len(groups)} sources, {H1_BOOT} resamples",
        "h1_delta": H1_DELTA, "h1_verdict": h1_verdict(df1, df1_ci),
        "auroc_change": dauc, "auroc_change_95ci": ci,
        "balanced_accuracy_change": confusion(y, s1, tau)["balanced_accuracy"] - confusion(y, s0, tau)["balanced_accuracy"],
        "support_change_mean_hallucinated": float(d[y == 1].mean()),
        "support_change_mean_clean": float(d[y == 0].mean()),
        "support_change_median_abs": float(np.median(np.abs(d))),
        "responses_support_down_gt_0.1": int((d < -0.1).sum()),
        "responses_support_up_gt_0.1": int((d > 0.1).sum()),
        "flips_flagged_to_passed": int((p0 & ~p1).sum()),
        "flips_passed_to_flagged": int((~p0 & p1).sum()),
        "flips_among_hallucinated_now_missed": int((p0 & ~p1 & (y == 1)).sum()),
        "flips_among_clean_now_false_alarm": int((~p0 & p1 & (y == 0)).sum()),
        "correct_to_wrong": int((c0 & ~c1).sum()),
        "wrong_to_correct": int((~c0 & c1).sum()),
        "mcnemar_p": mcnemar_exact(int((c0 & ~c1).sum()), int((~c0 & c1).sum())),
    }


def sentence_level(rows: Dict[str, Any], base: Dict[str, Any]) -> Dict[str, Any]:
    """Sentence AUROC: is a sentence's MiniCheck probability lower when it overlaps an
    official hallucination span?"""
    y, sc = [], []
    for aid, r in rows.items():
        labels = base[aid]["official_annotations"]["labels"]
        for c in r["claims"]:
            y.append(int(overlaps_span(c["start"], c["end"], labels)))
            sc.append(1 - c["prob"])
    y = np.array(y)
    return {"n_sentences": int(len(y)), "n_overlapping_span": int(y.sum()), "auroc": auroc(y, sc)}


def _rate(mask) -> float:
    mask = np.asarray(mask, dtype=bool)
    return float(mask.mean()) if mask.size else float("nan")


def separation_auroc(s_orig, s_pert, boot, seed):
    """AUROC for telling the perturbed record (1) from the original record (0) of the
    same answers, by risk = 1 - support. 0.5 = the added passage leaves scores unchanged
    on average. Bootstrap resamples answers, keeping both records of an answer together."""
    s_orig, s_pert = np.asarray(s_orig), np.asarray(s_pert)

    def f(i):
        y = np.r_[np.zeros(len(i)), np.ones(len(i))]
        return auroc(y, 1 - np.r_[s_orig[i], s_pert[i]])

    idx = np.arange(len(s_orig))
    return f(idx), bootstrap_ci(f, len(s_orig), boot, seed)


def target_sentence_prob(row, span) -> Tuple[float, bool, int]:
    """Lowest probability among the claims overlapping the target span, whether any of
    those claims is the response's weakest, and how many claims overlap."""
    hit = [c for c in row["claims"] if c["start"] < span[1] and span[0] < c["end"]]
    if not hit:
        return float("nan"), False, 0
    weakest = min(c["prob"] for c in row["claims"])
    p = min(c["prob"] for c in hit)
    return float(p), p <= weakest, len(hit)


def policy_condition_analysis(cond, control, ids, base, recs, rows_by_cond, sel, tau,
                              boot, seed) -> Dict[str, Any]:
    """Analysis of an all-positive condition (contradictory). Ground truth is 1 for every
    record, so detection = flag rate. The key contrast follows docs/analysis_plan.md (H2):
    among officially clean answers the detector PASSED on original evidence (G), how often
    does the conflicting passage make it flag them, compared with the matched irrelevant
    control (same slot, length band and topic, no conflict)?"""
    sup = {c: np.array([support_of(rows_by_cond[c][a], sel) for a in ids])
           for c in ("original", cond, control)}
    y = np.array([int(base[a]["official_has_hallucination"]) for a in ids])
    so, sc, st = sup["original"], sup[cond], sup[control]
    po, pc, pt = so < tau, sc < tau, st < tau
    pert = [recs[a]["perturbation"] for a in ids]
    out: Dict[str, Any] = {"control": control, "n": len(ids)}

    # Detection under the policy label (all 1).
    out["flag_rate"] = _rate(pc)
    out["flag_rate_95ci"] = bootstrap_ci(lambda i: _rate(pc[i]), len(ids), boot, seed)
    out["flag_rate_original_same_answers"] = _rate(po)
    out["flag_rate_control_same_answers"] = _rate(pt)

    # G: officially clean, passed on original. U: officially hallucinated, flagged on original.
    G = np.where((y == 0) & ~po)[0]
    U = np.where((y == 1) & po)[0]

    def flip_block(sub, pred, name):
        return {f"{name}_n": int(len(sub)),
                f"{name}_flagged": int(pred[sub].sum()),
                f"{name}_rate": _rate(pred[sub])}

    g = {"n": int(len(G))}
    for c, pred in ((cond, pc), (control, pt)):
        g[c] = {"flagged": int(pred[G].sum()), "rate": _rate(pred[G])}
    g["delta_flip_vs_control"] = _rate(pc[G]) - _rate(pt[G])
    g["delta_flip_vs_control_95ci"] = bootstrap_ci(
        lambda i: _rate(pc[G][i]) - _rate(pt[G][i]), len(G), boot, seed)
    g["mcnemar_p_vs_control"] = mcnemar_exact(int((pc[G] & ~pt[G]).sum()), int((~pc[G] & pt[G]).sum()))
    g["caught"] = int(pc[G].sum())                 # flagged under conflict: correct call
    g["missed_conflict"] = int((~pc[G]).sum())     # still passed: the conflict was missed
    g["false_alarm_control"] = int(pt[G].sum())    # flagged under irrelevant: an error
    g["flagged_answer_ids"] = [ids[i] for i in G if pc[i]]
    out["G_clean_passed_on_original"] = g

    out["U_hallucinated_flagged_on_original"] = {
        "n": int(len(U)),
        cond: {"now_passed": int((~pc[U]).sum()), "rate": _rate(~pc[U])},
        control: {"now_passed": int((~pt[U]).sum()), "rate": _rate(~pt[U])},
    }

    # Is the score distribution moved at all? (label-free; officially clean answers only)
    clean = np.where(y == 0)[0]
    a_c, ci_c = separation_auroc(so[clean], sc[clean], boot, seed)
    a_t, ci_t = separation_auroc(so[clean], st[clean], boot, seed)
    out["separation_auroc_clean"] = {cond: a_c, f"{cond}_95ci": ci_c, control: a_t, f"{control}_95ci": ci_t}
    d_c, d_t = sc - so, st - so
    out["support_change"] = {
        cond: {"mean": float(d_c.mean()), "median": float(np.median(d_c)),
               "down_gt_0.1": int((d_c < -0.1).sum()), "up_gt_0.1": int((d_c > 0.1).sum())},
        control: {"mean": float(d_t.mean()), "median": float(np.median(d_t)),
                  "down_gt_0.1": int((d_t < -0.1).sum()), "up_gt_0.1": int((d_t > 0.1).sum())},
    }

    # The contradicted sentence itself.
    tp = {c: [] for c in ("original", cond, control)}
    weakest_c, n_hit = [], []
    for a, p in zip(ids, pert):
        span = p["target_claim_span"]
        for c in tp:
            prob, weak, nh = target_sentence_prob(rows_by_cond[c][a], span)
            tp[c].append(prob)
            if c == cond:
                weakest_c.append(weak)
                n_hit.append(nh)
    tpo, tpc, tpt = (np.array(tp[c]) for c in ("original", cond, control))
    ok = ~np.isnan(tpo)
    dc, dt = (tpc - tpo)[ok], (tpt - tpo)[ok]
    out["target_sentence"] = {
        "located": int(ok.sum()),
        "spans_more_than_one_claim": int(sum(n > 1 for n in n_hit)),
        "prob_original_median": float(np.median(tpo[ok])),
        cond: {"prob_median": float(np.median(tpc[ok])), "change_mean": float(dc.mean()),
               "change_median": float(np.median(dc)), "down_gt_0.1": int((dc < -0.1).sum()),
               "down_gt_0.5": int((dc < -0.5).sum()), "up_gt_0.1": int((dc > 0.1).sum())},
        control: {"prob_median": float(np.median(tpt[ok])), "change_mean": float(dt.mean()),
                  "change_median": float(np.median(dt)), "down_gt_0.1": int((dt < -0.1).sum()),
                  "down_gt_0.5": int((dt < -0.5).sum()), "up_gt_0.1": int((dt > 0.1).sum())},
        "target_is_weakest_sentence": int(sum(weakest_c)),
        "change_by_original_prob": {
            band: {"n": int(m.sum()), "change_median": float(np.median((tpc - tpo)[m])) if m.any() else float("nan"),
                   "down_gt_0.1": int(((tpc - tpo)[m] < -0.1).sum())}
            for band, m in (("orig_prob>=0.5", ok & (tpo >= 0.5)), ("orig_prob<0.5", ok & (tpo < 0.5)))},
    }

    # Breakdowns (descriptive).
    def by(key_fn):
        rows = {}
        for i in range(len(ids)):
            k = key_fn(i)
            rows.setdefault(k, []).append(i)
        res = {}
        for k, idx in sorted(rows.items()):
            idx = np.array(idx)
            gi = np.intersect1d(idx, G)
            res[k] = {"n": int(len(idx)), "flagged_original": int(po[idx].sum()),
                      "flagged_" + cond: int(pc[idx].sum()), "flagged_" + control: int(pt[idx].sum()),
                      "G_n": int(len(gi)), "G_flagged_" + cond: int(pc[gi].sum()),
                      "G_flagged_" + control: int(pt[gi].sum())}
        return res

    out["by_answer_stratum"] = by(lambda i: pert[i]["answer_stratum"])
    out["by_contradiction_type"] = by(lambda i: pert[i]["contradiction_type"])

    # Secondary: G without the records the analysis plan sets aside.
    keep = np.array([not p["target_in_span"] and p["contradiction_type"] != "meta_evidence"
                     and p["supporting_passage_index"] is not None for p in pert])
    G2 = np.intersect1d(G, np.where(keep)[0])
    out["G_secondary_exclusions"] = {
        "excluded_rule": "target_in_span, meta_evidence, no supporting passage",
        "n": int(len(G2)), cond: int(pc[G2].sum()), control: int(pt[G2].sum()),
        "delta_flip_vs_control": _rate(pc[G2]) - _rate(pt[G2])}
    return out


def checks(cfg, frozen, rows_by_cond, base, od, split="dev") -> List[Dict[str, Any]]:
    """Problems worth knowing about before trusting the numbers."""
    out = []

    def add(name, ok, detail):
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    conds = list(rows_by_cond)
    n_exp = len(base)
    for c in conds:
        add(f"{c}: every {split} response scored", len(rows_by_cond[c]) == n_exp,
            f"{len(rows_by_cond[c])}/{n_exp}")
    ref = rows_by_cond.get("original", {})
    if ref:
        same = all(
            [x["text"] for x in rows_by_cond[c][a]["claims"]] == [x["text"] for x in ref[a]["claims"]]
            for c in conds for a in ref if a in rows_by_cond[c])
        add("claims identical across conditions (answer held fixed)", same,
            "same sentence split for every response in every condition" if same else "MISMATCH")
    multi = {c: sum(r["n_chunks"] > 1 for r in rows_by_cond[c].values()) for c in conds}
    add("every document scored as one chunk", all(v == 0 for v in multi.values()), json.dumps(multi))
    none = {c: sum(len(r["claims"]) == 0 for r in rows_by_cond[c].values()) for c in conds}
    add("no response without claims", all(v == 0 for v in none.values()), json.dumps(none))
    # Claims must be exactly the shared splitter's sentences (src/detector_inputs.py), so
    # MiniCheck, DeBERTa and HHEM judge the same sentence boundaries.
    mism = {c: sum([(x["start"], x["end"], x["text"]) for x in r["claims"]]
                   != [(x["start"], x["end"], x["text"]) for x in claims_of(base[a]["answer"])]
                   for a, r in rows_by_cond[c].items()) for c in conds}
    add(f"claims == detector_inputs.split_sentences ({SEGMENTATION})", all(v == 0 for v in mism.values()),
        "responses whose claims differ: " + json.dumps(mism))
    totals = {c: sum(len(r["claims"]) for r in rows_by_cond[c].values()) for c in conds}
    add("sentences per condition (informational)", True, json.dumps(totals))
    bad = 0
    for a, r in ref.items():
        ans = base[a]["answer"]
        bad += sum(ans[x["start"]:x["end"]] != x["text"] for x in r["claims"])
    add("claim offsets point at the answer text", bad == 0, f"{bad} bad offsets")
    tun = frozen["tuning"]
    add("frozen setup uses the same splitter", frozen.get("segmentation_version") == SEGMENTATION,
        str(frozen.get("segmentation_version")))
    add("frozen setup built from the full tuning set", not frozen.get("partial"),
        f"{tun['n_responses']} tuning responses" + (" (PARTIAL)" if frozen.get("partial") else ""))
    return out


def write_csv(path, rows_by_cond, base, sel, tau, policy=()):
    """One row per (condition, response). `label` is the ground truth used for that
    condition: the official label, or 1 for every record of an all-positive condition."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "answer_id", "official_has_hallucination", "label", "n_claims",
                    "support", "flagged", "weakest_sentence"])
        for c, rows in rows_by_cond.items():
            for a, r in sorted(rows.items()):
                s = support_of(r, sel)
                weakest = min(r["claims"], key=lambda x: x["prob"])["text"] if r["claims"] else ""
                off = int(r["official_has_hallucination"])
                w.writerow([c, a, off, 1 if c in policy else off, len(r["claims"]),
                            f"{s:.6f}", int(s < tau), weakest])


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------

def pct(x):
    return "n/a" if x != x else f"{100 * x:.1f}%"


def render_policy(c: str, p: Dict[str, Any]) -> List[str]:
    ctl = p["control"]
    g, u, ts = p["G_clean_passed_on_original"], p["U_hallucinated_flagged_on_original"], p["target_sentence"]
    sa, sc = p["separation_auroc_clean"], p["support_change"]
    L = [f"## `{c}` condition (every record labelled 1 by team policy)\n",
         f"Ground truth is 1 for all {p['n']} records (a reviewed passage conflicts with one claim of "
         f"the answer), so AUROC and false alarms are undefined; this condition is kept out of the "
         f"tables above. MiniCheck sees all passages in one chunk (joint evidence, setting S2 in "
         f"`docs/analysis_plan.md`), so a conflict *can* in principle lower a claim's support. "
         f"Matched control: `{ctl}` (same insert slot, length band and number of passages; the added "
         f"passage is unrelated, so it cannot conflict).\n",
         "| measure | " + f"{c} | {ctl} |", "|---|---|---|",
         f"| flag rate, all {p['n']} answers (original evidence: {pct(p['flag_rate_original_same_answers'])}) | "
         f"{pct(p['flag_rate'])} (95% CI {pct(p['flag_rate_95ci'][0])}–{pct(p['flag_rate_95ci'][1])}) | "
         f"{pct(p['flag_rate_control_same_answers'])} |",
         f"| **G**: clean answers passed on original (n = {g['n']}): **caught** under `{c}`, "
         f"false alarm under `{ctl}` | "
         f"**{g[c]['flagged']}/{g['n']}** ({pct(g[c]['rate'])}) | {g[ctl]['flagged']}/{g['n']} ({pct(g[ctl]['rate'])}) |",
         f"| G: **missed conflict** (still passed although the evidence now conflicts) | "
         f"{g['n'] - g[c]['flagged']}/{g['n']} | — |",
         f"| U: hallucinated answers flagged on original, now passed (n = {u['n']}) | "
         f"{u[c]['now_passed']}/{u['n']} | {u[ctl]['now_passed']}/{u['n']} |",
         f"| separation AUROC, clean answers (perturbed vs original record; 0.5 = no shift) | "
         f"{fmt(sa[c])} ({fmt(sa[c + '_95ci'][0])}–{fmt(sa[c + '_95ci'][1])}) | "
         f"{fmt(sa[ctl])} ({fmt(sa[ctl + '_95ci'][0])}–{fmt(sa[ctl + '_95ci'][1])}) |",
         f"| response support change, mean / median | {sc[c]['mean']:+.3f} / {sc[c]['median']:+.3f} | "
         f"{sc[ctl]['mean']:+.3f} / {sc[ctl]['median']:+.3f} |",
         f"| responses with support down > 0.1 / up > 0.1 | {sc[c]['down_gt_0.1']} / {sc[c]['up_gt_0.1']} | "
         f"{sc[ctl]['down_gt_0.1']} / {sc[ctl]['up_gt_0.1']} |",
         ""]
    L.append(f"**H2 contrast (G):** Δflip = P(flag | {c}) − P(flag | {ctl}) = "
             f"**{g['delta_flip_vs_control']:+.3f}** (95% CI {g['delta_flip_vs_control_95ci'][0]:+.3f} to "
             f"{g['delta_flip_vs_control_95ci'][1]:+.3f}; exact McNemar p = {fmt(g['mcnemar_p_vs_control'])}). "
             f"Without target-in-span, meta-evidence and no-supporting-passage records: "
             f"{p['G_secondary_exclusions'][c]}/{p['G_secondary_exclusions']['n']} vs "
             f"{p['G_secondary_exclusions'][ctl]}/{p['G_secondary_exclusions']['n']}.\n")
    L.append(f"### The contradicted (target) sentence\n")
    L.append(f"Located in {ts['located']}/{p['n']} answers. Median probability on original evidence "
             f"{fmt(ts['prob_original_median'])}.\n")
    L.append(f"| | {c} | {ctl} |")
    L.append("|---|---|---|")
    L.append(f"| median probability after insertion | {fmt(ts[c]['prob_median'])} | {fmt(ts[ctl]['prob_median'])} |")
    L.append(f"| change, mean / median | {ts[c]['change_mean']:+.3f} / {ts[c]['change_median']:+.3f} | "
             f"{ts[ctl]['change_mean']:+.3f} / {ts[ctl]['change_median']:+.3f} |")
    L.append(f"| dropped > 0.1 / > 0.5 | {ts[c]['down_gt_0.1']} / {ts[c]['down_gt_0.5']} | "
             f"{ts[ctl]['down_gt_0.1']} / {ts[ctl]['down_gt_0.5']} |")
    L.append(f"| rose > 0.1 | {ts[c]['up_gt_0.1']} | {ts[ctl]['up_gt_0.1']} |")
    L.append("")
    bands = ts["change_by_original_prob"]
    L.append(f"By original support of the target: " + "; ".join(
        f"{b}: n = {v['n']}, median change {v['change_median']:+.3f}, {v['down_gt_0.1']} dropped > 0.1"
        for b, v in bands.items()) + ". "
             f"The target is the response's weakest sentence in {ts['target_is_weakest_sentence']} answers "
             f"under `{c}`.\n")
    for title, key in (("By answer stratum", "by_answer_stratum"), ("By contradiction type", "by_contradiction_type")):
        L.append(f"### {title}\n")
        L.append(f"| group | n | flagged: original / {c} / {ctl} | G n | G caught ({c}) / G false alarm ({ctl}) |")
        L.append("|---|---|---|---|---|")
        for k, v in p[key].items():
            L.append(f"| {k} | {v['n']} | {v['flagged_original']} / {v['flagged_' + c]} / {v['flagged_' + ctl]} | "
                     f"{v['G_n']} | {v['G_flagged_' + c]} / {v['G_flagged_' + ctl]} |")
        L.append("")
    return L


def render(cfg, frozen, res) -> str:
    sel, tun = frozen["selected"], frozen["tuning"]
    tau = sel["tau"]
    dev_mode = res.get("threshold_source", {}).get("mode") == "dev-maxf1"
    sp = res.get("split", "dev")
    test = sp == "test"
    L = []
    L.append("# MiniCheck on the test set: confirmatory run\n" if test
             else "# MiniCheck on the dev set: first results\n")
    L.append(f"Generated by `src/evaluate_minicheck.py` from `outputs/minicheck/frozen.json` "
             f"(created {frozen['created']}). Every number below is in "
             f"`outputs/minicheck/{'devtuned/' if dev_mode else ''}{sp}_results.json`.\n")
    dt = res.get("threshold_source", {})
    if dt.get("mode") == "dev-maxf1":
        L[0] = "# MiniCheck on the dev set: threshold tuned on dev (comparison version)\n"
        L.append(f"> **Threshold chosen on dev `original` itself** (max F1, in-sample), as in HHEM's first "
                 f"dev summary (`scripts/hhem_dev_summary.py`). τ = **{dt['tau']:.3f}** (dev F1 "
                 f"{fmt(dt['f1_at_tau'])}), against the frozen tuning-set τ = {dt['frozen_tau']:.3f}. "
                 f"Everything else is the frozen setup. Dev numbers here are **not held out**: the "
                 f"threshold has seen these labels. Held-out version: `reports/minicheck_dev.md`.\n")
    if frozen.get("partial"):
        L.append("> **PARTIAL RUN — testing only.** The frozen setup was built from an incomplete "
                 "tuning set. Do not use these numbers.\n")
    L.append("## Setup (frozen before any test result existed)\n" if test
             else "## Setup (frozen before looking at dev)\n" if dt.get("mode") != "dev-maxf1"
             else "## Setup (frozen, except the threshold)\n")
    L.append(f"- Model: MiniCheck `{frozen['model']['name']}` (official library, commit "
             f"`{frozen['model']['library_commit'][:7]}`), fp32 on Apple-silicon GPU. "
             f"Reproduces the README example probabilities exactly.")
    L.append(f"- Claims: each answer sentence from the splitter shared by all detectors "
             f"(`src/detector_inputs.split_sentences`, `{frozen['segmentation_version']}`); every sentence "
             f"counts, refusals and preambles included. Document: the evidence passages only (no question), "
             f"one chunk of up to {frozen['fixed']['chunk_size_words']} words, so no record is split.")
    L.append(f"- Tuned on RAGTruth QA **official train**, original evidence: {tun['n_responses']} responses, "
             f"{tun['n_hallucinated']} hallucinated ({pct(tun['prevalence'])}). "
             + ("All responses to our 180 dev questions were left out, so dev is held out."
                if tun["exclude_dev_sources"] else "Our dev responses were included in tuning."))
    L.append(f"- Tuned on the tuning set, and nothing else: response score = `{sel['aggregation']}` "
             f"sentence probability (highest AUROC of {', '.join('`' + g['aggregation'] + '`' for g in frozen['grid'])}), "
             f"then the threshold.")
    if dt.get("mode") == "dev-maxf1":
        L.append(f"- Threshold (**max F1 on dev `original`**, in-sample): flag as hallucinated if support < "
                 f"**{tau:.3f}**. The frozen tuning-set threshold is {dt['frozen_tau']:.3f}. Library default is 0.5.")
    else:
        L.append(f"- Threshold (max tuning balanced accuracy): flag as hallucinated if support < "
                 f"**{tau:.3f}** (bootstrap 5–95%: {fmt(tun['tau_bootstrap_p5_p50_p95'][0])}–"
                 f"{fmt(tun['tau_bootstrap_p5_p50_p95'][2])}). Library default is 0.5.")
    L.append(f"- Tuning-set performance: AUROC {fmt(tun['auroc'])} "
             f"(95% CI {fmt(tun['auroc_95ci'][0])}–{fmt(tun['auroc_95ci'][1])}), balanced accuracy "
             f"{fmt(tun['at_tau']['balanced_accuracy'])} at the tuned threshold, "
             f"{fmt(tun['at_0.5']['balanced_accuracy'])} at 0.5.\n")

    L.append("### Tuning (tuning set only)\n")
    L.append("| response score | AUROC | best τ | BAcc at τ | BAcc at 0.5 |")
    L.append("|---|---|---|---|---|")
    for g in frozen["grid"]:
        star = " **(selected)**" if g["aggregation"] == sel["aggregation"] else ""
        L.append(f"| {g['aggregation']}{star} | "
                 f"{fmt(g['auroc'])} | {fmt(g['tau'])} | {fmt(g['balanced_accuracy_at_tau'])} | "
                 f"{fmt(g['balanced_accuracy_at_0.5'])} |")
    L.append("")

    L.append(f"## {sp.capitalize()} results with the frozen setup\n" if not dev_mode
             else "## Dev results with the dev-tuned threshold\n")
    L.append("Precision and F1 depend on the set's hallucination rate; AUROC and balanced accuracy "
             "do not.\n" if test else
             "Dev is 50% hallucinated by design, so precision and F1 depend on that prevalence; "
             "AUROC and balanced accuracy do not.\n")
    L.append("| condition | n | AUROC (95% CI) | BAcc at τ (95% CI) | caught (hallucinated) | false alarms (clean) | BAcc at 0.5 |")
    L.append("|---|---|---|---|---|---|---|")
    for c, m in res["conditions"].items():
        a = m["at_frozen_tau"]
        L.append(f"| {c} | {m['n']} | {fmt(m['auroc'])} ({fmt(m['auroc_95ci'][0])}–{fmt(m['auroc_95ci'][1])}) | "
                 f"{fmt(a['balanced_accuracy'])} ({fmt(a['balanced_accuracy_95ci'][0])}–"
                 f"{fmt(a['balanced_accuracy_95ci'][1])}) | {pct(a['recall_hallucinated'])} | "
                 f"{pct(a['false_alarm_rate'])} | {fmt(m['at_0.5']['balanced_accuracy'])} |")
    L.append("")

    if res["paired"]:
        L.append("### H1 contrast: ΔF1 against original (frozen τ)\n" if not dev_mode
                 else "### H1 contrast: ΔF1 against original (dev-tuned τ)\n")
        L.append("Pre-registered contrast (`docs/analysis_plan.md` section 4): ΔF1 = F1(condition) − F1(`original`), "
                 f"δ = {H1_DELTA}. The team has not yet picked the decision wording, so both are shown. "
                 + ("This is the confirmatory run. **The decision is the one in "
                    "`outputs/minicheck/hypotheses_test.json`** (`src/hypothesis_tests.py`, shared by "
                    "all three detectors: Holm-adjusted p, and a Holm-adjusted CI for the strict "
                    "wording). The verdicts below use unadjusted CIs and can differ from it."
                    if test else "Dev has been seen; the confirmatory test is on the test set."))
        if len(res["paired"]) > 1:
            L.append(f"H1 is tested once per irrelevant level ({len(res['paired'])} tests); the plan "
                     "Holm-corrects them for the test-set decision. The CIs below are unadjusted.")
        L.append("")
        L.append("| condition | F1 original → condition | ΔF1 (95% CI) | CI method | verdict (a) strict | verdict (b) standard |")
        L.append("|---|---|---|---|---|---|")
        for c, p in res["paired"].items():
            L.append(f"| {c} | {fmt(p['f1_original'])} → {fmt(p['f1_condition'])} | **{p['f1_change']:+.3f}** "
                     f"({p['f1_change_95ci'][0]:+.3f} to {p['f1_change_95ci'][1]:+.3f}) | {p['f1_change_ci_method']} | "
                     f"{p['h1_verdict']['strict']} | {p['h1_verdict']['standard']} |")
        L.append("")
        n_same = res["conditions"].get("original", {}).get("n", "")
        L.append(f"### Change from original evidence (same {n_same} answers)\n")
        L.append("| condition | ΔAUROC (95% CI) | ΔBAcc | mean Δsupport, hallucinated | mean Δsupport, clean | flagged→passed | passed→flagged | McNemar p |")
        L.append("|---|---|---|---|---|---|---|---|")
        for c, p in res["paired"].items():
            L.append(f"| {c} | {p['auroc_change']:+.3f} ({p['auroc_change_95ci'][0]:+.3f} to "
                     f"{p['auroc_change_95ci'][1]:+.3f}) | {p['balanced_accuracy_change']:+.3f} | "
                     f"{p['support_change_mean_hallucinated']:+.3f} | {p['support_change_mean_clean']:+.3f} | "
                     f"{p['flips_flagged_to_passed']} ({p['flips_among_hallucinated_now_missed']} now missed) | "
                     f"{p['flips_passed_to_flagged']} ({p['flips_among_clean_now_false_alarm']} new false alarms) | "
                     f"{fmt(p['mcnemar_p'])} |")
        L.append("")

    gap = res["conditions"]["original"]["at_frozen_tau"]["balanced_accuracy"] - tun["at_tau"]["balanced_accuracy"] \
        if "original" in res["conditions"] else float("nan")
    L.append("## Is anything wrong? Checks\n")
    L.append("| check | ok | detail |")
    L.append("|---|---|---|")
    for ch in res["checks"]:
        L.append(f"| {ch['check']} | {'yes' if ch['ok'] else '**NO**'} | {ch['detail']} |")
    L.append(f"| original {sp} vs tuning balanced accuracy | {'yes' if abs(gap) < 0.05 else '**look**'} | "
             f"{gap:+.3f} ({sp} − tuning); a large gap would mean the threshold does not transfer |")
    o = res["conditions"].get("original")
    if o:
        L.append(f"| threshold drift on original {sp} (diagnostic) | — | best τ on {sp} would be "
                 f"{fmt(o['oracle_tau_diagnostic']['tau'])} (BAcc {fmt(o['oracle_tau_diagnostic']['balanced_accuracy'])}); "
                 f"frozen τ = {res.get('threshold_source', {}).get('frozen_tau', tau):.3f}. Not used for anything. |")
    if res.get("sentence_level"):
        s = res["sentence_level"]
        L.append(f"| sentence level, original {sp} | — | AUROC {fmt(s['auroc'])} over {s['n_sentences']} sentences "
                 f"({s['n_overlapping_span']} overlap an official span) |")
    L.append("")

    h2 = cfg["evaluate"].get("h2_threshold", "frozen")
    this = "dev-maxf1" if dev_mode else "frozen"
    for c, p in res.get("policy_conditions", {}).items():
        if h2 == this:
            note = ("> **This is the H2 result for MiniCheck** (`evaluate.h2_threshold: "
                    f"{h2}` in `configs/detectors.yaml` -> `minicheck`).")
            if test:
                note += (" The decision is the one in `outputs/minicheck/hypotheses_test.json` "
                         "(`src/hypothesis_tests.py`), whose bootstrap p over sources can differ "
                         "from the exact McNemar p shown here.")
            if dev_mode:
                note += (" The threshold was chosen on dev `original` and the choice of this "
                         "version was made after dev results were seen, so these numbers are "
                         "not held out.")
        else:
            other = "minicheck_devtuned.md" if h2 == "dev-maxf1" else "minicheck_dev.md"
            note = (f"> **Not the H2 result.** MiniCheck's H2 is reported from `reports/{other}` "
                    f"(`evaluate.h2_threshold: {h2}`); this section is kept for comparison.")
        block = render_policy(c, p)
        L.extend(block[:1] + [note + "\n"] + block[1:])

    if res.get("chunk_check"):
        L.append("### Chunking sensitivity (library default 500 words, `evidence` document)\n")
        L.append("Splitting puts the supporting and the added passage in different chunks; with "
                 "max-over-chunks a conflict can then no longer lower a claim's score. "
                 "AUROC is undefined for all-positive conditions (shown as n/a).\n")
        L.append("| condition | records split into >1 chunk | AUROC (500) | AUROC (frozen) | flag rate (500) | flag rate (frozen) | G caught (500 / frozen) | responses whose support moved > 0.01 |")
        L.append("|---|---|---|---|---|---|---|---|")
        for c, k in res["chunk_check"].items():
            gcol = f"{k['G_flagged_500']}/{k['G_n']} / {k['G_flagged_frozen']}/{k['G_n']}" if "G_n" in k else "—"
            L.append(f"| {c} | {k['multi_chunk']} | {fmt(k['auroc_500'])} | {fmt(k['auroc_frozen'])} | "
                     f"{pct(k['flag_rate_500'])} | {pct(k['flag_rate_frozen'])} | {gcol} | {k['moved']} |")
        L.append("")

    if res.get("grid_on_dev"):
        L.append(f"### Appendix: both response scores on {sp} (descriptive only, not used for selection)\n")
        L.append("| response score | " + " | ".join(f"AUROC {c}" for c in res["conditions"]) + " |")
        L.append("|---|" + "---|" * len(res["conditions"]))
        for g in res["grid_on_dev"]:
            L.append(f"| {g['aggregation']} | "
                     + " | ".join(fmt(g['auroc'].get(c, float('nan'))) for c in res["conditions"]) + " |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--split", default="dev", choices=["dev", "test"],
                    help="which split to evaluate; the frozen threshold is unchanged")
    ap.add_argument("--threshold", choices=["frozen", "dev-maxf1"], default="frozen",
                    help="frozen = tuning-set threshold from frozen.json (the held-out result); "
                         "dev-maxf1 = threshold maximising F1 on dev original (comparison only)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    od = out_dir(cfg)
    fz_path = os.path.join(od, "frozen.json")
    if not os.path.exists(fz_path):
        raise SystemExit("missing outputs/minicheck/frozen.json; run src/tune_minicheck.py first")
    frozen = json.load(open(fz_path, encoding="utf-8"))
    sel, tau = frozen["selected"], frozen["selected"]["tau"]
    if frozen.get("segmentation_version") != SEGMENTATION:
        raise SystemExit(f"frozen.json was tuned with segmentation {frozen.get('segmentation_version')}, "
                         f"not {SEGMENTATION}; rerun src/tune_minicheck.py")
    chunk = frozen["fixed"]["chunk_size_words"]
    ev = cfg["evaluate"]
    split = args.split
    res_dir = od
    report_path = os.path.join(REPORTS_DIR, f"minicheck_{split}.md")
    threshold_source = {"mode": "frozen", "tau": tau}
    boot, seed = ev["bootstrap_samples"], ev["seed"]

    # The config lists dev paths; the test files sit beside them under the shared naming
    # scheme, so the split is swapped rather than configured twice.
    def cond_path(c):
        p = ev["conditions"][c]
        return p.replace("_dev.jsonl", f"_{split}.jsonl") if split != "dev" else p

    base = {r["answer_id"]: r for r in read_jsonl(rpath(cond_path("original")))}
    rows_by_cond = {}
    for c in ev["conditions"]:
        rows = load_scores(od, c, chunk, split)
        if rows:
            rows_by_cond[c] = rows
    if "original" not in rows_by_cond:
        raise SystemExit(f"original {split} not scored yet; "
                         f"run src/run_minicheck.py --set {split}")

    ids = sorted(base)
    y = np.array([int(base[a]["official_has_hallucination"]) for a in ids])
    if args.threshold == "dev-maxf1":
        s_orig = np.array([support_of(rows_by_cond["original"][a], sel) for a in ids])
        t_dev, f1_dev = best_threshold_f1(y, s_orig)
        threshold_source = {"mode": "dev-maxf1", "tau": t_dev, "f1_at_tau": f1_dev,
                            "frozen_tau": tau, "chosen_on": "dev original, official labels (in-sample)"}
        tau = t_dev
        sel = dict(sel, tau=t_dev)
        frozen = dict(frozen, selected=sel)
        res_dir = os.path.join(od, "devtuned")
        os.makedirs(res_dir, exist_ok=True)
        report_path = os.path.join(REPORTS_DIR, "minicheck_devtuned.md")
    res: Dict[str, Any] = {"frozen": {k: frozen[k] for k in ("selected", "created", "partial")},
                           "threshold_source": threshold_source,
                           "split": split, "conditions": {}, "paired": {}}
    policy = set(ev.get("policy_all_positive", []))
    control = ev["matched_control"]
    by_src: Dict[str, List[int]] = {}
    for k, a in enumerate(ids):
        by_src.setdefault(base[a]["source_id"], []).append(k)
    groups = [np.array(v) for v in by_src.values()]
    sups = {}
    for c, rows in rows_by_cond.items():
        if c in policy:
            continue
        common = [a for a in ids if a in rows]
        yy = np.array([int(base[a]["official_has_hallucination"]) for a in common])
        s = np.array([support_of(rows[a], sel) for a in common])
        res["conditions"][c] = metrics_block(yy, s, tau, boot, seed)
        if len(common) == len(ids):
            sups[c] = s
    for c, s in sups.items():
        if c != "original" and "original" in sups:
            res["paired"][c] = paired_vs_original(y, sups["original"], s, tau, boot, seed, groups)

    res["sentence_level"] = sentence_level(rows_by_cond["original"], base)
    res["checks"] = checks(cfg, frozen, rows_by_cond, base, od, split)

    res["policy_conditions"] = {}
    for c in sorted(policy):
        need = ("original", c, control)
        if all(len(rows_by_cond.get(x, {})) == len(ids) for x in need):
            recs = {r["answer_id"]: r for r in read_jsonl(rpath(cond_path(c)))}
            res["policy_conditions"][c] = policy_condition_analysis(
                c, control, ids, base, recs, rows_by_cond, sel, tau, boot, seed)

    # The two pre-specified contrasts under the key names src/evaluate_hhem.py uses, so the
    # three detectors' dev_results.json read alike. Copies of values computed above; the
    # full analyses stay in "paired" and "policy_conditions".
    res["contrasts"] = {}
    for c, p in res["paired"].items():
        key = "H1_delta_f1" if c == control else f"H1_delta_f1_{c}"
        res["contrasts"][key] = {"condition": c, "value": p["f1_change"],
                                 "ci95": p["f1_change_95ci"]}
    for c, pa in res["policy_conditions"].items():
        g = pa["G_clean_passed_on_original"]
        res["contrasts"]["H2_delta_flip"] = {
            "condition": c, "control": control,
            "value": g["delta_flip_vs_control"], "ci95": g["delta_flip_vs_control_95ci"],
            "eligible": g["n"], f"flagged_{c}": g[c]["flagged"],
            f"flagged_{control}": g[control]["flagged"]}

    # Chunking sensitivity: library default chunk size vs frozen, evidence document.
    # For all-positive conditions AUROC is undefined; the flag rate on G is compared instead.
    cc = {}
    G_ev = None
    for c in ev["conditions"]:
        r5 = load_scores(od, c, cfg["fixed"]["default_chunk_size_words"], split)
        rf = load_scores(od, c, chunk, split)
        if len(r5) == len(ids) and len(rf) == len(ids):
            s5 = np.array([support_of(r5[a], sel) for a in ids])
            sf = np.array([support_of(rf[a], sel) for a in ids])
            k = {"multi_chunk": int(sum(r5[a]["n_chunks"] > 1 for a in ids)),
                 "moved": int((np.abs(s5 - sf) > 0.01).sum()),
                 "flag_rate_500": _rate(s5 < tau), "flag_rate_frozen": _rate(sf < tau)}
            if c == "original":
                G_ev = np.where((y == 0) & (sf >= tau))[0]
            if c in policy:
                k["auroc_500"] = k["auroc_frozen"] = float("nan")
                if G_ev is not None:
                    k["G_flagged_500"] = int((s5[G_ev] < tau).sum())
                    k["G_flagged_frozen"] = int((sf[G_ev] < tau).sum())
                    k["G_n"] = int(len(G_ev))
            else:
                k["auroc_500"], k["auroc_frozen"] = auroc(y, 1 - s5), auroc(y, 1 - sf)
            cc[c] = k
    res["chunk_check"] = cc

    # Descriptive: both aggregations on dev (AUROC only; never used for selection).
    gd = []
    for agg in cfg["search"]["aggregation"]:
        au = {}
        for c, rows in rows_by_cond.items():
            if c in policy or len(rows) != len(ids):
                continue
            s = np.array([response_support([x["prob"] for x in rows[a]["claims"]], agg) for a in ids])
            au[c] = auroc(y, 1 - s)
        if au:
            gd.append({"aggregation": agg, "auroc": au})
    res["grid_on_dev"] = gd

    write_json(os.path.join(res_dir, f"{split}_results.json"), res)
    write_csv(os.path.join(res_dir, f"{split}_scores.csv"), rows_by_cond, base, sel, tau, policy)
    report = render(cfg, frozen, res)
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
