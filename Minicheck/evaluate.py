"""Apply the frozen MiniCheck setup to every dev condition and write the report.

Nothing here is tuned: settings and threshold come from outputs/frozen.json (tune.py).
Outputs:
    outputs/dev_results.json    every number in the report
    outputs/dev_scores.csv      one row per (condition, response): support score, prediction
    Minicheck/report.md         the written report

    ./.venv/bin/python Minicheck/evaluate.py
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np

from mc_common import (MC_DIR, auroc, best_threshold, bootstrap_ci, confusion, fmt,
                       load_config, mcnemar_exact, out_dir, overlaps_span, read_jsonl,
                       refusal_flags, response_support, rpath, write_json)


def load_scores(od: str, cond: str, doc_format: str, chunk: int) -> Dict[str, Dict[str, Any]]:
    p = os.path.join(od, "scores", f"dev_{cond}__{doc_format}__c{chunk}.jsonl")
    if not os.path.exists(p):
        return {}
    return {r["answer_id"]: r for r in read_jsonl(p)}


def support_of(row, pats, sel) -> float:
    texts = [c["text"] for c in row["claims"]]
    return response_support([c["prob"] for c in row["claims"]], refusal_flags(texts, pats),
                            sel["aggregation"], sel["refusal_sentences"])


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


def paired_vs_original(y, s0, s1, tau, boot, seed) -> Dict[str, Any]:
    y, s0, s1 = map(np.asarray, (y, s0, s1))
    p0, p1 = s0 < tau, s1 < tau
    c0, c1 = p0 == (y == 1), p1 == (y == 1)
    d = s1 - s0
    idx_all = np.arange(len(y))
    dauc = auroc(y, 1 - s1) - auroc(y, 1 - s0)
    ci = bootstrap_ci(lambda i: auroc(y[i], 1 - s1[i]) - auroc(y[i], 1 - s0[i]), len(y), boot, seed)
    return {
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


def checks(cfg, frozen, rows_by_cond, base, od) -> List[Dict[str, Any]]:
    """Problems worth knowing about before trusting the numbers."""
    out = []

    def add(name, ok, detail):
        out.append({"check": name, "ok": bool(ok), "detail": detail})

    conds = list(rows_by_cond)
    n_exp = len(base)
    for c in conds:
        add(f"{c}: every dev response scored", len(rows_by_cond[c]) == n_exp,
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
    pats = frozen["refusal_patterns"]
    if ref:
        nref = sum(any(refusal_flags([x["text"] for x in r["claims"]], pats)) for r in ref.values())
        only = sum(all(refusal_flags([x["text"] for x in r["claims"]], pats)) and r["claims"]
                   for r in ref.values())
        add("refusal sentences (informational)", True,
            f"{nref} dev responses contain a refusal-like sentence; {only} consist only of them")
    bad = 0
    for a, r in ref.items():
        ans = base[a]["answer"]
        bad += sum(ans[x["start"]:x["end"]] != x["text"] for x in r["claims"])
    add("claim offsets point at the answer text", bad == 0, f"{bad} bad offsets")
    tun = frozen["tuning"]
    add("frozen setup built from the full tuning set", not frozen.get("partial"),
        f"{tun['n_responses']} tuning responses" + (" (PARTIAL)" if frozen.get("partial") else ""))
    return out


def write_csv(path, rows_by_cond, base, pats, sel, tau):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["condition", "answer_id", "official_has_hallucination", "n_claims",
                    "support", "flagged", "weakest_sentence"])
        for c, rows in rows_by_cond.items():
            for a, r in sorted(rows.items()):
                s = support_of(r, pats, sel)
                weakest = min(r["claims"], key=lambda x: x["prob"])["text"] if r["claims"] else ""
                w.writerow([c, a, int(r["official_has_hallucination"]), len(r["claims"]),
                            f"{s:.6f}", int(s < tau), weakest])


# --------------------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------------------

def pct(x):
    return "n/a" if x != x else f"{100 * x:.1f}%"


def render(cfg, frozen, res) -> str:
    sel, tun = frozen["selected"], frozen["tuning"]
    tau = sel["tau"]
    L = []
    L.append("# MiniCheck on the dev set: first results\n")
    L.append(f"Generated by `Minicheck/evaluate.py` from `Minicheck/outputs/frozen.json` "
             f"(created {frozen['created']}). Every number below is in `Minicheck/outputs/dev_results.json`.\n")
    if frozen.get("partial"):
        L.append("> **PARTIAL RUN — testing only.** The frozen setup was built from an incomplete "
                 "tuning set. Do not use these numbers.\n")
    L.append("## Setup (frozen before looking at dev)\n")
    L.append(f"- Model: MiniCheck `{frozen['model']['name']}` (official library, commit "
             f"`{frozen['model']['library_commit'][:7]}`), fp32 on Apple-silicon GPU. "
             f"Reproduces the README example probabilities exactly.")
    L.append(f"- Claims: each answer sentence (nltk, per line). Document: one chunk of up to "
             f"{frozen['fixed']['chunk_size_words']} words, so no record is split.")
    L.append(f"- Tuned on RAGTruth QA **official train**, original evidence: {tun['n_responses']} responses, "
             f"{tun['n_hallucinated']} hallucinated ({pct(tun['prevalence'])}). "
             + ("All responses to our 180 dev questions were left out, so dev is held out."
                if tun["exclude_dev_sources"] else "Our dev responses were included in tuning."))
    L.append(f"- Selected on the tuning set (highest AUROC): document = `{sel['doc_format']}`, "
             f"response score = `{sel['aggregation']}` sentence probability, refusal sentences = "
             f"`{sel['refusal_sentences']}`.")
    L.append(f"- Threshold (max tuning balanced accuracy): flag as hallucinated if support < "
             f"**{tau:.3f}** (bootstrap 5–95%: {fmt(tun['tau_bootstrap_p5_p50_p95'][0])}–"
             f"{fmt(tun['tau_bootstrap_p5_p50_p95'][2])}). Library default is 0.5.")
    L.append(f"- Tuning-set performance: AUROC {fmt(tun['auroc'])} "
             f"(95% CI {fmt(tun['auroc_95ci'][0])}–{fmt(tun['auroc_95ci'][1])}), balanced accuracy "
             f"{fmt(tun['at_tau']['balanced_accuracy'])} at the tuned threshold, "
             f"{fmt(tun['at_0.5']['balanced_accuracy'])} at 0.5.\n")

    L.append("### Tuning grid (tuning set only)\n")
    L.append("| document | response score | refusal sentences | AUROC | best τ | BAcc at τ | BAcc at 0.5 |")
    L.append("|---|---|---|---|---|---|---|")
    for g in frozen["grid"]:
        star = " **(selected)**" if (g["doc_format"], g["aggregation"], g["refusal_sentences"]) == \
            (sel["doc_format"], sel["aggregation"], sel["refusal_sentences"]) else ""
        L.append(f"| {g['doc_format']} | {g['aggregation']} | {g['refusal_sentences']}{star} | "
                 f"{fmt(g['auroc'])} | {fmt(g['tau'])} | {fmt(g['balanced_accuracy_at_tau'])} | "
                 f"{fmt(g['balanced_accuracy_at_0.5'])} |")
    L.append("")

    L.append("## Dev results with the frozen setup\n")
    L.append("Dev is 50% hallucinated by design, so precision and F1 depend on that prevalence; "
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
        L.append("### Change from original evidence (same 200 answers)\n")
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
    L.append(f"| original dev vs tuning balanced accuracy | {'yes' if abs(gap) < 0.05 else '**look**'} | "
             f"{gap:+.3f} (dev − tuning); a large gap would mean the threshold does not transfer |")
    o = res["conditions"].get("original")
    if o:
        L.append(f"| threshold drift on original dev (diagnostic) | — | best τ on dev would be "
                 f"{fmt(o['oracle_tau_diagnostic']['tau'])} (BAcc {fmt(o['oracle_tau_diagnostic']['balanced_accuracy'])}); "
                 f"frozen τ = {tau:.3f}. Not used for anything. |")
    if res.get("sentence_level"):
        s = res["sentence_level"]
        L.append(f"| sentence level, original dev | — | AUROC {fmt(s['auroc'])} over {s['n_sentences']} sentences "
                 f"({s['n_overlapping_span']} overlap an official span) |")
    L.append("")

    if res.get("chunk_check"):
        L.append("### Chunking sensitivity (library default 500 words, `evidence` document)\n")
        L.append("| condition | records split into >1 chunk | AUROC (500) | AUROC (frozen) | responses whose support moved > 0.01 |")
        L.append("|---|---|---|---|---|")
        for c, k in res["chunk_check"].items():
            L.append(f"| {c} | {k['multi_chunk']} | {fmt(k['auroc_500'])} | {fmt(k['auroc_frozen'])} | {k['moved']} |")
        L.append("")

    if res.get("grid_on_dev"):
        L.append("### Appendix: every grid setting on dev (descriptive only, not used for selection)\n")
        L.append("| document | score | refusal | " + " | ".join(f"AUROC {c}" for c in res["conditions"]) + " |")
        L.append("|---|---|---|" + "---|" * len(res["conditions"]))
        for g in res["grid_on_dev"]:
            L.append(f"| {g['doc_format']} | {g['aggregation']} | {g['refusal_sentences']} | "
                     + " | ".join(fmt(g['auroc'].get(c, float('nan'))) for c in res["conditions"]) + " |")
        L.append("")
    if "contradictory" not in res["conditions"]:
        L.append("_The contradictory condition is not in the repo yet; rerun `score.py --set dev` and "
                 "`evaluate.py` once `data/processed/contradictory_dev.jsonl` exists and is listed in config.yaml._\n")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)
    od = out_dir(cfg)
    fz_path = os.path.join(od, "frozen.json")
    if not os.path.exists(fz_path):
        raise SystemExit("missing outputs/frozen.json; run tune.py first")
    frozen = json.load(open(fz_path, encoding="utf-8"))
    sel, pats, tau = frozen["selected"], frozen["refusal_patterns"], frozen["selected"]["tau"]
    chunk = frozen["fixed"]["chunk_size_words"]
    ev = cfg["evaluate"]
    boot, seed = ev["bootstrap_samples"], ev["seed"]

    base = {r["answer_id"]: r for r in read_jsonl(rpath(ev["conditions"]["original"]))}
    rows_by_cond = {}
    for c in ev["conditions"]:
        rows = load_scores(od, c, sel["doc_format"], chunk)
        if rows:
            rows_by_cond[c] = rows
    if "original" not in rows_by_cond:
        raise SystemExit("original dev not scored yet; run score.py --set dev")

    res: Dict[str, Any] = {"frozen": {k: frozen[k] for k in ("selected", "created", "partial")},
                           "conditions": {}, "paired": {}}
    ids = sorted(base)
    y = np.array([int(base[a]["official_has_hallucination"]) for a in ids])
    sups = {}
    for c, rows in rows_by_cond.items():
        common = [a for a in ids if a in rows]
        yy = np.array([int(base[a]["official_has_hallucination"]) for a in common])
        s = np.array([support_of(rows[a], pats, sel) for a in common])
        res["conditions"][c] = metrics_block(yy, s, tau, boot, seed)
        if len(common) == len(ids):
            sups[c] = s
    for c, s in sups.items():
        if c != "original" and "original" in sups:
            res["paired"][c] = paired_vs_original(y, sups["original"], s, tau, boot, seed)

    res["sentence_level"] = sentence_level(rows_by_cond["original"], base)
    res["checks"] = checks(cfg, frozen, rows_by_cond, base, od)

    # Chunking sensitivity: library default chunk size vs frozen, evidence document.
    cc = {}
    for c in ev["conditions"]:
        r5 = load_scores(od, c, "evidence", cfg["fixed"]["default_chunk_size_words"])
        rf = load_scores(od, c, "evidence", chunk)
        if len(r5) == len(ids) and len(rf) == len(ids):
            s5 = np.array([support_of(r5[a], pats, sel) for a in ids])
            sf = np.array([support_of(rf[a], pats, sel) for a in ids])
            cc[c] = {"multi_chunk": int(sum(r5[a]["n_chunks"] > 1 for a in ids)),
                     "auroc_500": auroc(y, 1 - s5), "auroc_frozen": auroc(y, 1 - sf),
                     "moved": int((np.abs(s5 - sf) > 0.01).sum())}
    res["chunk_check"] = cc

    # Descriptive: every grid setting on dev (AUROC only).
    gd = []
    s_ = cfg["search"]
    for f_, agg, ref in itertools.product(s_["doc_format"], s_["aggregation"], s_["refusal_sentences"]):
        au = {}
        for c in ev["conditions"]:
            rows = load_scores(od, c, f_, chunk)
            if len(rows) == len(ids):
                s = np.array([response_support([x["prob"] for x in rows[a]["claims"]],
                                               refusal_flags([x["text"] for x in rows[a]["claims"]], pats),
                                               agg, ref) for a in ids])
                au[c] = auroc(y, 1 - s)
        if au:
            gd.append({"doc_format": f_, "aggregation": agg, "refusal_sentences": ref, "auroc": au})
    res["grid_on_dev"] = gd

    write_json(os.path.join(od, "dev_results.json"), res)
    write_csv(os.path.join(od, "dev_scores.csv"), rows_by_cond, base, pats, sel, tau)
    report = render(cfg, frozen, res)
    with open(os.path.join(MC_DIR, "report.md"), "w", encoding="utf-8") as f:
        f.write(report + "\n")
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
