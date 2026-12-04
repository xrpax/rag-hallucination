#!/usr/bin/env python3
"""HHEM S1 vs S2: the control that separates aggregation from model (analysis plan §6).

    ./.venv/bin/python scripts/hhem_control_analysis.py            # test (default) and dev

Plan §6: DeBERTa is compared under S1 and MiniCheck under S2, so a difference between them
could be the setting rather than the detector. HHEM ran both settings, so it is the control.
This script reports, for HHEM only:

  Part A  the pre-registered quantities side by side (flag rates, H1 ΔF1, H2 Δflip), read
          from the committed evaluation and hypotheses files; nothing is decided here.
  Part B  EXPLORATORY, not pre-registered: the sentence the contradictory passage was written
          to contradict (the "target sentence"), scored
            S1  against the inserted passage alone (pair level, before any aggregation)
            S2  as its sentence risk with all passages joined
          and the same sentence against the irrelevant_random passage, which sits in the
          same slot (verified below). This asks *where* conflict sensitivity is lost.

Inputs (all committed): outputs/hhem/<split>_s{1,2}/{pairs,answers}.jsonl,
outputs/hhem/frozen_s{1,2}.json, outputs/hhem/hypotheses_s{1,2}_test.json,
data/processed/{original,irrelevant_random,contradictory}_<split>.jsonl.

The target sentence is located in the shared rule-v1 segmentation from the character span
`perturbation.target_claim_span`, not from `perturbation.target_sentence_index`, which was
written with the pre-rule-v1 splitter and disagrees with rule-v1 on about half the records.

Writes outputs/hhem/control_s1_vs_s2.json, reports/hhem_s1_vs_s2.md,
reports/figures/hhem_s1_vs_s2.png.
"""

from __future__ import annotations

import json
import os
import random
import statistics as st
import subprocess
import sys
from collections import defaultdict
from typing import Any, Dict, List, Tuple

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from detector_inputs import split_sentences  # noqa: E402

CONDITIONS = ["original", "irrelevant_random", "irrelevant_topical", "contradictory"]
SETTINGS = ["s1", "s2"]
SEED = 42

SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
# irrelevant_random keeps its colour from the H1 figure; contradictory takes aqua. Pair
# validated with the dataviz validator (CVD ΔE 23.1); aqua is below 3:1 contrast, so every
# row is direct-labelled and the numbers are also in the report's tables.
COLOR = {"irrelevant_random": "#2a78d6", "contradictory": "#1baf7a"}


def p(*parts: str) -> str:
    return os.path.join(ROOT, *parts)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def auroc(pos: List[float], neg: List[float]) -> float:
    """P(score of a random pos > score of a random neg), ties count half."""
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    rank_sum, i = 0.0, 0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2                      # 1-based average rank of the tie block
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2) / (n1 * n0)


def spearman(x: List[float], y: List[float]) -> float:
    """Spearman rank correlation, average ranks for ties."""
    def ranks(v: List[float]) -> List[float]:
        order = sorted(range(len(v)), key=v.__getitem__)
        r = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j < len(order) and v[order[j]] == v[order[i]]:
                j += 1
            for k in range(i, j):
                r[order[k]] = (i + j - 1) / 2
            i = j
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den


def median_ci(values: List[float], groups: List[str], n_boot: int = 2000,
              seed: int = SEED) -> Tuple[float, float]:
    """95% percentile CI of the median, resampling sources (as the plan's bootstrap does)."""
    by: Dict[str, List[float]] = defaultdict(list)
    for v, g in zip(values, groups):
        by[g].append(v)
    keys = list(by)
    rng = random.Random(seed)
    meds = []
    for _ in range(n_boot):
        sample = [v for k in (rng.choice(keys) for _ in keys) for v in by[k]]
        meds.append(st.median(sample))
    meds.sort()
    return meds[int(0.025 * n_boot)], meds[min(n_boot - 1, int(0.975 * n_boot))]


# --------------------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------------------

def load(split: str) -> Dict[str, Any]:
    recs = {c: {r["answer_id"]: r for r in
                read_jsonl(p("data", "processed", f"{c}_{split}.jsonl"))}
            for c in ("original", "irrelevant_random", "contradictory")}
    pairs: Dict[str, Dict[Tuple, float]] = {}
    answers: Dict[str, Dict[Tuple, Dict]] = {}
    meta: Dict[str, Dict] = {}
    for s in SETTINGS:
        run = p("outputs", "hhem", f"{split}_{s}")
        pairs[s] = {(r["condition"], r["answer_id"], r["sentence_index"], r["chunk_index"]):
                    r["p_consistent"] for r in read_jsonl(os.path.join(run, "pairs.jsonl"))}
        answers[s] = {(r["condition"], r["answer_id"]): r
                      for r in read_jsonl(os.path.join(run, "answers.jsonl"))}
        meta[s] = json.load(open(os.path.join(run, "meta.json")))
    frozen = {s: json.load(open(p("outputs", "hhem", f"frozen_{s}.json"))) for s in SETTINGS}
    return {"split": split, "recs": recs, "pairs": pairs, "answers": answers, "meta": meta,
            "frozen": frozen}


def target_sentences(d: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Answer id -> target sentence (rule-v1 index) and insertion slot, with checks."""
    out = {}
    for a, r in d["recs"]["contradictory"].items():
        pt = r["perturbation"]
        x, y = pt["target_claim_span"]
        if r["answer"][x:y].strip() != pt["target_claim"].strip():
            sys.exit(f"{a}: target_claim_span does not cover target_claim")
        ov = [(min(y, s["end"]) - max(x, s["start"]), s["index"])
              for s in split_sentences(r["answer"])]
        ov = [o for o in ov if o[0] > 0]
        best = max(ov)
        slot = pt["insert_position"]
        irr_slot = d["recs"]["irrelevant_random"][a]["perturbation"]["insert_position"]
        if slot != irr_slot:
            sys.exit(f"{a}: contradictory and irrelevant_random insert at different slots")
        out[a] = {"sentence": best[1], "slot": slot, "span_coverage": best[0] / (y - x),
                  "n_overlapping_sentences": len(ov),
                  "type": pt.get("contradiction_type"),
                  "claim_word_coverage": pt.get("claim_word_coverage"),
                  "label": int(bool(d["recs"]["original"][a]["official_has_hallucination"])),
                  "source_id": r["source_id"]}
    return out


# --------------------------------------------------------------------------------------
# Part A: pre-registered quantities, side by side
# --------------------------------------------------------------------------------------

def part_a(d: Dict[str, Any]) -> Dict[str, Any]:
    ids = sorted(d["recs"]["original"])
    lab = {a: int(bool(d["recs"]["original"][a]["official_has_hallucination"])) for a in ids}
    out: Dict[str, Any] = {}
    for s in SETTINGS:
        tau = d["frozen"][s]["threshold"]
        flag = {c: {a: int(d["answers"][s][(c, a)]["answer_risk"] >= tau) for a in ids}
                for c in CONDITIONS}
        risk = {c: [d["answers"][s][(c, a)]["answer_risk"] for a in ids] for c in CONDITIONS}
        ent: Dict[str, Any] = {"threshold": tau, "conditions": {}}
        for c in CONDITIONS:
            ent["conditions"][c] = {
                "flagged": sum(flag[c].values()), "flag_rate": sum(flag[c].values()) / len(ids),
                "mean_answer_risk": st.mean(risk[c]),
                "risk_up_vs_original": sum(1 for a, b in zip(risk[c], risk["original"]) if a > b),
                "risk_down_vs_original": sum(1 for a, b in zip(risk[c], risk["original"])
                                             if a < b),
                "flip_up": sum(1 for a in ids if flag["original"][a] == 0 and flag[c][a] == 1),
                "flip_down": sum(1 for a in ids if flag["original"][a] == 1 and flag[c][a] == 0),
                "flip_down_hallucinated": sum(1 for a in ids if lab[a] == 1 and
                                              flag["original"][a] == 1 and flag[c][a] == 0),
            }
        hyp_path = p("outputs", "hhem", f"hypotheses_{s}_{d['split']}.json")
        if os.path.exists(hyp_path):
            ent["hypotheses"] = json.load(open(hyp_path))
        out[s] = ent
    return out


# --------------------------------------------------------------------------------------
# Part B: where is conflict sensitivity lost? (exploratory)
# --------------------------------------------------------------------------------------

def part_b(d: Dict[str, Any], tg: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    ids = sorted(tg)
    groups = [tg[a]["source_id"] for a in ids]
    pr1, an2 = d["pairs"]["s1"], d["answers"]["s2"]
    cut = 1 - d["frozen"]["s1"]["threshold"]        # a pair at or below this alone flags (S1)

    # S1, pair level: target sentence vs the inserted passage, and vs every original passage.
    p_con, p_irr, p_best_orig = [], [], []
    for a in ids:
        t, slot = tg[a]["sentence"], tg[a]["slot"]
        p_con.append(pr1[("contradictory", a, t, slot)])
        p_irr.append(pr1[("irrelevant_random", a, t, slot)])
        orig = [v for (c, aa, si, _), v in pr1.items() if c == "original" and aa == a and si == t]
        p_best_orig.append(max(orig))
    s1 = {
        "n": len(ids),
        "pair_flag_cut_p_consistent": cut,
        "median_p_consistent": {
            "contradictory_passage": st.median(p_con),
            "contradictory_passage_ci95": median_ci(p_con, groups),
            "irrelevant_random_passage": st.median(p_irr),
            "irrelevant_random_passage_ci95": median_ci(p_irr, groups),
            "best_original_passage": st.median(p_best_orig),
        },
        "pair_alone_would_flag": {
            "contradictory_passage": sum(1 for v in p_con if v <= cut),
            "irrelevant_random_passage": sum(1 for v in p_irr if v <= cut),
        },
        "contradictory_scored_lower_than_irrelevant": sum(1 for c, i in zip(p_con, p_irr)
                                                          if c < i),
        "auroc_conflict_vs_irrelevant_by_low_p": auroc([1 - v for v in p_con],
                                                       [1 - v for v in p_irr]),
        "contradictory_passage_is_best_support": sum(1 for c, o in zip(p_con, p_best_orig)
                                                     if c > o),
    }
    cov = [tg[a]["claim_word_coverage"] for a in ids]
    s1["claim_word_coverage_median"] = st.median(cov)
    s1["spearman_claim_word_coverage_vs_p_contradictory"] = spearman(cov, p_con)
    by_type: Dict[str, List[float]] = defaultdict(list)
    for a, v in zip(ids, p_con):
        by_type[tg[a]["type"] or "unknown"].append(v)
    s1["by_contradiction_type"] = {
        k: {"n": len(v), "median_p_consistent": st.median(v),
            "pair_alone_would_flag": sum(1 for x in v if x <= cut)}
        for k, v in sorted(by_type.items(), key=lambda kv: -len(kv[1]))}

    # S2: target sentence risk with all passages joined, change against original evidence.
    def deltas(cond: str, subset: List[str]) -> List[float]:
        return [an2[(cond, a)]["sentence_risks"][tg[a]["sentence"]]
                - an2[("original", a)]["sentence_risks"][tg[a]["sentence"]] for a in subset]

    s2: Dict[str, Any] = {}
    for name, subset in (("all", ids), ("grounded", [a for a in ids if tg[a]["label"] == 0])):
        dc, di = deltas("contradictory", subset), deltas("irrelevant_random", subset)
        g = [tg[a]["source_id"] for a in subset]
        s2[name] = {
            "n": len(subset),
            "contradictory": {"mean_delta": st.mean(dc), "median_delta": st.median(dc),
                              "median_delta_ci95": median_ci(dc, g),
                              "risk_up": sum(1 for v in dc if v > 0),
                              "risk_up_by_more_than_0.2": sum(1 for v in dc if v > 0.2)},
            "irrelevant_random": {"mean_delta": st.mean(di), "median_delta": st.median(di),
                                  "median_delta_ci95": median_ci(di, g),
                                  "risk_up": sum(1 for v in di if v > 0),
                                  "risk_up_by_more_than_0.2": sum(1 for v in di if v > 0.2)},
            "contradictory_above_irrelevant": sum(1 for c, i in zip(dc, di) if c > i),
        }
    raw = {"ids": ids, "s1_p_contradictory": p_con, "s1_p_irrelevant": p_irr,
           "s2_delta_contradictory": deltas("contradictory", ids),
           "s2_delta_irrelevant": deltas("irrelevant_random", ids)}
    return {"s1_pair_level": s1, "s2_target_sentence": s2,
            "alignment": {
                "target_spans_in_one_rule_v1_sentence":
                    sum(1 for a in ids if tg[a]["n_overlapping_sentences"] == 1),
                "min_span_coverage": min(tg[a]["span_coverage"] for a in ids),
                "same_insert_slot_as_irrelevant_random": len(ids)}}, raw


# --------------------------------------------------------------------------------------
# figure
# --------------------------------------------------------------------------------------

def figure(raw: Dict[str, List], cut: float, out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = random.Random(SEED)
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 3.9), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    rows = [("irrelevant_random", "irrelevant passage"), ("contradictory", "contradicting passage")]
    panels = [
        (axes[0], {"irrelevant_random": raw["s1_p_irrelevant"],
                   "contradictory": raw["s1_p_contradictory"]},
         "S1: P(consistent) of the target sentence\nagainst the inserted passage alone",
         (-0.02, 1.02)),
        (axes[1], {"irrelevant_random": raw["s2_delta_irrelevant"],
                   "contradictory": raw["s2_delta_contradictory"]},
         "S2: change in the target sentence's risk\n(all passages joined) vs original evidence",
         None),
    ]
    for ax, data, title, xlim in panels:
        ax.set_facecolor(SURFACE)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.tick_params(axis="x", colors=MUTED, labelsize=8.5, length=0, pad=5)
        ax.tick_params(axis="y", colors=INK, labelsize=9.5, length=0, pad=6)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for y, (cond, _) in enumerate(rows):
            vals = data[cond]
            jitter = [y + rng.uniform(-0.22, 0.22) for _ in vals]
            ax.scatter(vals, jitter, s=9, color=COLOR[cond], alpha=0.55, linewidths=0,
                       zorder=3)
            med = st.median(vals)
            ax.plot([med, med], [y - 0.32, y + 0.32], color=INK, linewidth=2,
                    solid_capstyle="round", zorder=4)
            ax.annotate(f"median {med:+.3f}" if xlim is None else f"median {med:.3f}",
                        xy=(med, y + 0.34), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=8, color=INK2)
        ax.set_yticks([0, 1])
        ax.set_yticklabels([lbl for _, lbl in rows])
        ax.set_ylim(-0.55, 1.75)
        if xlim:
            ax.set_xlim(*xlim)
        ax.set_title(title, loc="left", fontsize=9.5, color=INK, pad=8)
    axes[0].axvline(cut, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    axes[0].annotate(f"pair alone flags\nbelow {cut:.2f}", xy=(cut, 1.62), xytext=(4, 0),
                     textcoords="offset points", ha="left", va="center", fontsize=7.5,
                     color=INK2)
    axes[1].set_yticklabels([])        # same rows as the left panel, labelled there
    axes[1].axvline(0, color=AXIS, linewidth=1, zorder=2)
    axes[1].annotate("risk up →", xy=(0, 1.62), xytext=(4, 0), textcoords="offset points",
                     ha="left", va="center", fontsize=7.5, color=INK2)
    fig.suptitle("HHEM treats a contradicting passage as more consistent with the claim than "
                 "an irrelevant one", x=0.01, ha="left", fontsize=11, color=INK,
                 fontweight="bold")
    fig.text(0.01, 0.01, "Test set, 300 answers; target sentence = the sentence each "
             "contradicting passage was written to contradict. Both passages sit in the same "
             "slot. Exploratory, not pre-registered.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.78, bottom=0.14, wspace=0.12)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# markdown
# --------------------------------------------------------------------------------------

def render(res: Dict[str, Any], revision: str) -> str:
    t = res["test"]
    A, B = t["part_a"], t["part_b"]
    dv = res.get("dev", {}).get("part_b")
    L: List[str] = []
    L.append("# HHEM S1 vs S2: is conflict-blindness the aggregation or the model?\n")
    L.append(f"Generated by `scripts/hhem_control_analysis.py` at revision `{revision}` from "
             "committed HHEM scores (no model re-run). Machine-readable: "
             "`outputs/hhem/control_s1_vs_s2.json`.\n")
    L.append("**Why this exists.** Analysis plan §6: DeBERTa is evaluated under S1 (one premise "
             "per passage) and MiniCheck under S2 (all passages joined), so a difference between "
             "them could be the setting rather than the detector. HHEM ran both settings. If "
             "HHEM is conflict-blind under S1 *and* S2, the setting cannot be what separates "
             "DeBERTa from the support-only detectors.\n")

    L.append("## Part A: the pre-registered numbers, side by side (test)\n")
    L.append("Flag rate at each setting's frozen threshold (S1 τ = "
             f"{A['s1']['threshold']:.4f}, S2 τ = {A['s2']['threshold']:.4f}), 300 answers.\n")
    L.append("| condition | S1 flagged | S1 flipped up / down | S2 flagged | "
             "S2 flipped up / down |")
    L.append("|---|---|---|---|---|")
    for c in CONDITIONS:
        e1, e2 = A["s1"]["conditions"][c], A["s2"]["conditions"][c]
        ud1 = "—" if c == "original" else f"{e1['flip_up']} / {e1['flip_down']}"
        ud2 = "—" if c == "original" else f"{e2['flip_up']} / {e2['flip_down']}"
        L.append(f"| {c} | {e1['flagged']} ({100 * e1['flag_rate']:.1f}%) | {ud1} | "
                 f"{e2['flagged']} ({100 * e2['flag_rate']:.1f}%) | {ud2} |")
    L.append("")
    h = {s: A[s].get("hypotheses") for s in SETTINGS}
    if all(h.values()):
        L.append("| | S1 | S2 |")
        L.append("|---|---|---|")
        for lv in ("irrelevant_random", "irrelevant_topical"):
            cells = []
            for s in SETTINGS:
                d = h[s]["h1"]["levels"][lv]
                cells.append(f"{d['delta_f1']:+.3f} [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] "
                             f"{d['verdict']}")
            L.append(f"| H1 ΔF1, {lv} | " + " | ".join(cells) + " |")
        cells = []
        for s in SETTINGS:
            x = h[s]["h2"]
            cells.append(f"{x['delta_flip']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}] "
                         f"({x['caught_conflict']}/{x['eligible_n']} vs "
                         f"{x['flagged_control']}/{x['eligible_n']}) {x['verdict']}")
        L.append("| H2 Δflip | " + " | ".join(cells) + " |")
        L.append("")
    c1 = A["s1"]["conditions"]["contradictory"]
    c2 = A["s2"]["conditions"]["contradictory"]
    L.append(f"In both settings the contradictory passage **lowers** the flag rate: S1 "
             f"{A['s1']['conditions']['original']['flagged']} → {c1['flagged']} (no answer "
             f"flipped up, {c1['flip_down']} flipped down), S2 "
             f"{A['s2']['conditions']['original']['flagged']} → {c2['flagged']} "
             f"({c2['flip_up']} up, {c2['flip_down']} down). A detector that registered the "
             "conflict would move the other way.\n")
    L.append("Under S1, H2 is 0 by construction: sentence risk is 1 − max over passages, so an "
             "added passage can only lower it, and an answer passed on original evidence can "
             "never become flagged. S1's H2 verdict therefore says nothing about the model. "
             "S2 has no such constraint, and its H2 is inconclusive with a negative point "
             "estimate (the control is flagged more often than the conflict).\n")

    s1 = B["s1_pair_level"]
    m = s1["median_p_consistent"]
    L.append("## Part B: where the sensitivity is lost (exploratory, not pre-registered)\n")
    L.append("Part A cannot tell a model that sees the conflict but has it hidden by max "
             "aggregation from a model that does not see it. Part B looks at the one sentence "
             "each contradicting passage was written to contradict (the *target sentence*), and "
             "compares it with the irrelevant_random passage inserted in the same slot "
             f"(verified for all {s1['n']} answers).\n")
    L.append("![HHEM S1 vs S2](figures/hhem_s1_vs_s2.png)\n")
    L.append("### S1, pair level: before any aggregation\n")
    L.append("Each number is HHEM's P(consistent) for (premise = one passage, hypothesis = the "
             "target sentence). Low means \"not supported\".\n")
    L.append("| premise | median P(consistent) [95% CI] | pairs that alone would flag "
             f"(P ≤ {s1['pair_flag_cut_p_consistent']:.3f}) |")
    L.append("|---|---|---|")
    ci_c, ci_i = m["contradictory_passage_ci95"], m["irrelevant_random_passage_ci95"]
    L.append(f"| contradicting passage | {m['contradictory_passage']:.3f} "
             f"[{ci_c[0]:.3f}, {ci_c[1]:.3f}] | "
             f"{s1['pair_alone_would_flag']['contradictory_passage']}/{s1['n']} |")
    L.append(f"| irrelevant passage, same slot | {m['irrelevant_random_passage']:.3f} "
             f"[{ci_i[0]:.3f}, {ci_i[1]:.3f}] | "
             f"{s1['pair_alone_would_flag']['irrelevant_random_passage']}/{s1['n']} |")
    L.append(f"| best original passage | {m['best_original_passage']:.3f} | — |")
    L.append("")
    L.append(f"- The contradicting passage gets a **higher** P(consistent) than the irrelevant "
             f"one for {s1['n'] - s1['contradictory_scored_lower_than_irrelevant']} of "
             f"{s1['n']} target sentences. Using low P(consistent) to tell conflict from "
             f"irrelevance gives AUROC {s1['auroc_conflict_vs_irrelevant_by_low_p']:.3f}: "
             "systematically backwards.")
    L.append(f"- For {s1['contradictory_passage_is_best_support']}/{s1['n']} target sentences "
             "the contradicting passage is the *best-supporting* passage of all, above every "
             "original passage. This is how S1 risk can fall under contradictory (Part A: no "
             "answer flipped up, some flipped down).")
    L.append("- So a different aggregation (e.g. taking the minimum, or flagging any "
             "low-scoring pair) would not rescue S1: it would flag the irrelevant passage "
             f"({s1['pair_alone_would_flag']['irrelevant_random_passage']}/{s1['n']}) far more "
             f"often than the contradicting one "
             f"({s1['pair_alone_would_flag']['contradictory_passage']}/{s1['n']}). A two-way "
             "consistent / not-consistent score has no way to say \"this passage disagrees\" "
             "as opposed to \"this passage is off-topic\". That is what DeBERTa's separate "
             "contradiction probability supplies.")
    L.append(f"- Even a rule that first set aside off-topic passages (the conflict-aware "
             f"aggregation the plan leaves as future work, §8) could, at this cut, catch at most "
             f"the {s1['pair_alone_would_flag']['contradictory_passage']}/{s1['n']} contradicting "
             "pairs that score low.")
    L.append("")
    L.append("By contradiction type (S1, contradicting passage vs target sentence):\n")
    L.append("| type | n | median P(consistent) | pair alone would flag |")
    L.append("|---|---|---|---|")
    for k, v in s1["by_contradiction_type"].items():
        L.append(f"| {k} | {v['n']} | {v['median_p_consistent']:.3f} | "
                 f"{v['pair_alone_would_flag']}/{v['n']} |")
    L.append("")
    L.append("Changes to a specific value (numeric, temporal) get the lowest scores; negations "
             "(polarity), entity swaps and causal changes are scored as consistent far more "
             "often. Lexical overlap explains little: across the 300 pairs, the share of the "
             "claim's words that the passage repeats (`claim_word_coverage`, median "
             f"{s1['claim_word_coverage_median']:.2f}) correlates with P(consistent) at Spearman "
             f"ρ = {s1['spearman_claim_word_coverage_vs_p_contradictory']:.2f}.\n")

    L.append("### S2: the model sees both passages at once\n")
    L.append("Change in the target sentence's risk (1 − P(consistent), all passages joined) "
             "against its risk on original evidence.\n")
    L.append("| answers | inserted | mean Δrisk | median Δrisk [95% CI] | risk rose | rose by > 0.2 |")
    L.append("|---|---|---|---|---|---|")
    for name in ("all", "grounded"):
        e = B["s2_target_sentence"][name]
        for cond in ("contradictory", "irrelevant_random"):
            x = e[cond]
            ci = x["median_delta_ci95"]
            L.append(f"| {name} (n = {e['n']}) | {cond} | {x['mean_delta']:+.4f} | "
                     f"{x['median_delta']:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}] | "
                     f"{x['risk_up']}/{e['n']} | {x['risk_up_by_more_than_0.2']} |")
    L.append("")
    e = B["s2_target_sentence"]["all"]
    L.append(f"With the original and the contradicting passage in the same premise, the "
             f"target sentence's risk does not rise. On average it falls further than under "
             f"the irrelevant passage ({e['contradictory']['mean_delta']:+.3f} vs "
             f"{e['irrelevant_random']['mean_delta']:+.3f}), and it rises by more than 0.2 for "
             f"{e['contradictory']['risk_up_by_more_than_0.2']} of {e['n']} answers. Joining "
             "the evidence gives the model the conflict, and it does not use it.\n")

    if dv:
        d1 = dv["s1_pair_level"]
        L.append("### Same analysis on dev (already seen; a consistency check, not a "
                 "replication)\n")
        L.append(f"S1 median P(consistent): contradicting "
                 f"{d1['median_p_consistent']['contradictory_passage']:.3f} vs irrelevant "
                 f"{d1['median_p_consistent']['irrelevant_random_passage']:.3f}; AUROC "
                 f"{d1['auroc_conflict_vs_irrelevant_by_low_p']:.3f}; pairs that alone would "
                 f"flag {d1['pair_alone_would_flag']['contradictory_passage']}/{d1['n']} vs "
                 f"{d1['pair_alone_would_flag']['irrelevant_random_passage']}/{d1['n']}. "
                 f"S2 mean Δrisk of the target sentence: "
                 f"{dv['s2_target_sentence']['all']['contradictory']['mean_delta']:+.4f} "
                 f"(contradictory) vs "
                 f"{dv['s2_target_sentence']['all']['irrelevant_random']['mean_delta']:+.4f} "
                 "(irrelevant). Same pattern as test.\n")

    L.append("## Conclusion\n")
    L.append("HHEM is conflict-blind in both settings, for a reason that is in the model, not "
             "the aggregation. Pair by pair, before any max is taken, it rates a passage that "
             "contradicts a sentence as *more* consistent with it than a passage about "
             "something else, most plausibly because the contradicting passage is about "
             "the same fact as the sentence (word overlap alone correlates only weakly, see "
             "above). Joining all passages (S2) does not "
             "change this. So the S1/S2 difference between DeBERTa and MiniCheck cannot "
             "explain why only DeBERTa catches conflicts: HHEM, run both ways, is conflict-blind "
             "under either setting, so the setting alone does not account for the gap. What "
             "DeBERTa has that the others lack is an explicit contradiction output.\n")
    L.append("## Limits\n")
    L.append("- Part B is exploratory and was chosen after all test results were committed; "
             "it explains the pre-registered result and decides nothing.")
    L.append("- The target sentence comes from the generation metadata of the contradicting "
             "passage. The passage may also bear on other sentences; those are not analysed.")
    L.append("- Each contradicting passage was written to address the same fact as its target "
             "claim and to change it (`docs/contradictory.md`), so it is on-topic by "
             "construction. Conflicting evidence that is less closely aligned with the claim "
             "might be scored differently.")
    L.append("- The pair-level cut (P ≤ 1 − τ_S1) reuses the S1 answer threshold for a single "
             "pair. It illustrates what a pair-triggered rule would do; it is not a tuned "
             "detector.")
    L.append("")
    return "\n".join(L)


def main() -> int:
    try:
        revision = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                           text=True).strip()
    except Exception:
        revision = "unknown"
    md_res: Dict[str, Any] = {}
    res: Dict[str, Any] = {"code_revision": revision}
    for split in ("test", "dev"):
        d = load(split)
        pb, raw = part_b(d, target_sentences(d))
        pa = part_a(d)
        md_res[split] = {"part_a": pa, "part_b": pb}
        # The JSON keeps only what this script computes; verdicts stay in hypotheses_*.json.
        pa_json = {s: {k: v for k, v in pa[s].items() if k != "hypotheses"} for s in SETTINGS}
        res[split] = {"part_a": pa_json, "part_b": pb}
        if split == "test":
            raw_test, cut = raw, 1 - d["frozen"]["s1"]["threshold"]
    os.makedirs(p("reports", "figures"), exist_ok=True)
    figure(raw_test, cut, p("reports", "figures", "hhem_s1_vs_s2.png"))
    with open(p("outputs", "hhem", "control_s1_vs_s2.json"), "w") as fh:
        json.dump(res, fh, indent=2)
    with open(p("reports", "hhem_s1_vs_s2.md"), "w") as fh:
        fh.write(render(md_res, revision))
    print("wrote outputs/hhem/control_s1_vs_s2.json, reports/hhem_s1_vs_s2.md, "
          "reports/figures/hhem_s1_vs_s2.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
