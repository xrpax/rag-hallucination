#!/usr/bin/env python3
"""Cross-detector summary of the test-set run: tables and figures.

    ./.venv/bin/python scripts/summarize_test.py

Reads only committed files, re-runs no model and decides nothing:

  outputs/<detector>/predictions*_test.jsonl   shared format (src/make_predictions.py)
  outputs/<detector>/hypotheses*_test.json     the verdicts, from src/hypothesis_tests.py
  outputs/<detector>/test*_results.json        AUROC only (needs scores, which differ per detector)

The H1/H2 verdicts are copied from the hypotheses files, never recomputed here, because
src/hypothesis_tests.py is the only place a hypothesis is decided (analysis plan §6, point 3).
What this script does compute from the predictions (counts, F1, flag rates, the plan §4
descriptive rates) is cross-checked against the hypotheses files; a mismatch aborts.

Writes:
  reports/test_summary.md
  reports/test_summary.json
  reports/figures/test_h1_delta_f1.png
  reports/figures/test_h2_delta_flip.png

Needs matplotlib (requirements/requirements-analysis.txt).
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from typing import Any, Dict, List

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from hypothesis_tests import DELTA  # noqa: E402  (the frozen δ, not a copy of it)

CONDITIONS = ["original", "irrelevant_random", "irrelevant_topical", "contradictory"]
IRRELEVANT = ["irrelevant_random", "irrelevant_topical"]

# One row per (detector, setting) actually run; settings per analysis plan §6.
RUNS = [
    {"key": "deberta_s1", "label": "DeBERTa-v3 NLI (S1)", "detector": "DeBERTa", "setting": "S1",
     "owner": "A", "predictions": "outputs/deberta/predictions_test.jsonl",
     "hypotheses": "outputs/deberta/hypotheses_test.json",
     "results": "outputs/deberta/test_results.json", "auroc_path": ("per_condition", "auroc")},
    {"key": "hhem_s1", "label": "HHEM-2.1-Open (S1)", "detector": "HHEM", "setting": "S1",
     "owner": "C", "predictions": "outputs/hhem/predictions_s1_test.jsonl",
     "hypotheses": "outputs/hhem/hypotheses_s1_test.json",
     "results": "outputs/hhem/test_s1_results.json", "auroc_path": ("per_condition", "auroc")},
    {"key": "hhem_s2", "label": "HHEM-2.1-Open (S2)", "detector": "HHEM", "setting": "S2",
     "owner": "C", "predictions": "outputs/hhem/predictions_s2_test.jsonl",
     "hypotheses": "outputs/hhem/hypotheses_s2_test.json",
     "results": "outputs/hhem/test_s2_results.json", "auroc_path": ("per_condition", "auroc")},
    {"key": "minicheck_s2", "label": "MiniCheck (S2)", "detector": "MiniCheck", "setting": "S2",
     "owner": "B", "predictions": "outputs/minicheck/predictions_test.jsonl",
     "hypotheses": "outputs/minicheck/hypotheses_test.json",
     "results": "outputs/minicheck/test_results.json", "auroc_path": ("conditions", "auroc")},
]

# Chart tokens (dataviz reference palette, light surface). Two categorical slots, validated
# with the skill's validate_palette.js: all checks pass, CVD ΔE 24.7.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
SERIES = {"irrelevant_random": "#2a78d6", "irrelevant_topical": "#eb6834"}
MARKER = {"irrelevant_random": "o", "irrelevant_topical": "s"}   # secondary encoding
H2_COLOR = "#2a78d6"


def p(*parts: str) -> str:
    return os.path.join(ROOT, *parts)


def read_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


# --------------------------------------------------------------------------------------
# metrics from the shared prediction format
# --------------------------------------------------------------------------------------

def confusion(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    tp = sum(1 for r in rows if r["flagged"] == 1 and r["original_label"] == 1)
    fp = sum(1 for r in rows if r["flagged"] == 1 and r["original_label"] == 0)
    tn = sum(1 for r in rows if r["flagged"] == 0 and r["original_label"] == 0)
    fn = sum(1 for r in rows if r["flagged"] == 0 and r["original_label"] == 1)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "precision": prec, "recall": rec,
            "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
            "fpr": 1 - spec, "balanced_accuracy": (rec + spec) / 2}


def by_condition(rows: List[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    out: Dict[str, Dict[str, Dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        out[r["condition"]][r["answer_id"]] = r
    return out


def summarize_run(run: Dict[str, Any]) -> Dict[str, Any]:
    preds = by_condition(read_jsonl(p(run["predictions"])))
    hyp = json.load(open(p(run["hypotheses"])))
    res = json.load(open(p(run["results"])))
    sect, key = run["auroc_path"]

    missing = [c for c in CONDITIONS if c not in preds]
    if missing:
        sys.exit(f"{run['key']}: predictions lack {missing}")
    ids = sorted(preds["original"])
    for c in CONDITIONS:
        if sorted(preds[c]) != ids:
            sys.exit(f"{run['key']}: {c} does not cover the same answers as original")

    base = preds["original"]
    per: Dict[str, Any] = {}
    for c in CONDITIONS:
        rows = [preds[c][a] for a in ids]
        flagged = sum(r["flagged"] for r in rows)
        entry: Dict[str, Any] = {"n": len(rows), "flagged": flagged,
                                 "flag_rate": flagged / len(rows)}
        # Label counts per condition (plan §6, point 2), under the plan §3 label rule.
        if c == "contradictory":
            entry.update(label_positive=len(rows), label_negative=0,
                         label_rule="all positive: conflicting evidence present (plan §3)")
        else:
            pos = sum(r["original_label"] for r in rows)
            entry.update(label_positive=pos, label_negative=len(rows) - pos,
                         label_rule="official RAGTruth label")
        if c == "contradictory":
            # Single class under the proposal's grounding rule (plan §3): no two-class metrics.
            entry["two_class_metrics"] = "undefined: every answer is positive by rule (plan §3)"
        else:
            entry.update(confusion(rows))
            entry["auroc"] = (res.get(sect, {}).get(c) or {}).get(key)
        per[c] = entry

    # Plan §4 descriptive rates on the irrelevant levels, and the contradictory transitions.
    trans: Dict[str, Any] = {}
    g_pass = [a for a in ids if base[a]["original_label"] == 0 and base[a]["flagged"] == 0]
    u_flag = [a for a in ids if base[a]["original_label"] == 1 and base[a]["flagged"] == 1]
    for c in CONDITIONS[1:]:
        up = sum(1 for a in g_pass if preds[c][a]["flagged"] == 1)
        down = sum(1 for a in u_flag if preds[c][a]["flagged"] == 0)
        trans[c] = {
            "grounded_passed_on_original": len(g_pass),
            "grounded_now_flagged": up,
            "grounded_now_flagged_rate": up / len(g_pass) if g_pass else None,
            "grounded_now_flagged_means": ("caught conflict" if c == "contradictory"
                                           else "false alarm"),
            "ungrounded_flagged_on_original": len(u_flag),
            "ungrounded_now_passed": down,
            "ungrounded_now_passed_rate": down / len(u_flag) if u_flag else None,
            "flip_up_all": sum(1 for a in ids
                               if base[a]["flagged"] == 0 and preds[c][a]["flagged"] == 1),
            "flip_down_all": sum(1 for a in ids
                                 if base[a]["flagged"] == 1 and preds[c][a]["flagged"] == 0),
        }

    # Cross-checks against the committed verdict file: same inputs, same numbers.
    tol = 1e-9
    problems = []
    if abs(hyp["h1"]["f1_original"] - per["original"]["f1"]) > tol:
        problems.append("F1(original)")
    for L in IRRELEVANT:
        if abs(hyp["h1"]["levels"][L]["f1_condition"] - per[L]["f1"]) > tol:
            problems.append(f"F1({L})")
    h2 = hyp["h2"]
    if (h2["eligible_n"] != len(g_pass)
            or h2["caught_conflict"] != trans["contradictory"]["grounded_now_flagged"]
            or h2["flagged_control"] != trans["irrelevant_random"]["grounded_now_flagged"]):
        problems.append("H2 counts")
    if problems:
        sys.exit(f"{run['key']}: predictions disagree with {run['hypotheses']}: {problems}")

    return {"key": run["key"], "label": run["label"], "detector": run["detector"],
            "setting": run["setting"], "owner": run["owner"],
            "sources": {k: run[k] for k in ("predictions", "hypotheses", "results")},
            "n_answers": len(ids), "per_condition": per, "transitions": trans,
            "h1": hyp["h1"], "h2": hyp["h2"]}


# --------------------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------------------

def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(axis="x", colors=MUTED, labelsize=9, length=0, pad=6)
    ax.tick_params(axis="y", colors=INK, labelsize=10, length=0, pad=8)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_h1(summ: List[Dict[str, Any]], out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    n = len(summ)
    fig, ax = plt.subplots(figsize=(8.6, 0.78 * n + 1.9), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    ys = list(range(n))[::-1]
    offset = {"irrelevant_random": 0.14, "irrelevant_topical": -0.14}
    for y, s in zip(ys, summ):
        for L in IRRELEVANT:
            d = s["h1"]["levels"][L]
            yy = y + offset[L]
            lo, hi = d["ci95"]
            ax.plot([lo, hi], [yy, yy], color=SERIES[L], linewidth=2, solid_capstyle="round",
                    zorder=3)
            ax.plot(d["delta_f1"], yy, marker=MARKER[L], markersize=8, color=SERIES[L],
                    markeredgecolor=SURFACE, markeredgewidth=2, linestyle="none", zorder=4)
            verdict = d["verdict"] if d["verdict"] == d["strict"]["verdict"] else \
                f"{d['verdict']} (strict: {d['strict']['verdict']})"
            ax.annotate(verdict, xy=(1.0, yy), xycoords=("axes fraction", "data"),
                        xytext=(10, 0), textcoords="offset points", va="center", ha="left",
                        fontsize=8.5, color=INK2)
    ax.axvline(0, color=AXIS, linewidth=1, zorder=2)
    ax.axvline(-DELTA, color=INK2, linewidth=1, linestyle=(0, (4, 3)), zorder=2)
    ax.annotate(f"−δ = −{DELTA:.2f}", xy=(-DELTA, n - 0.45), xytext=(-4, 0),
                textcoords="offset points", ha="right", va="bottom", fontsize=8.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([s["label"] for s in summ])
    ax.set_ylim(-0.6, n - 0.35)
    ax.set_xlim(-0.10, 0.06)
    ax.set_xlabel("ΔF1 = F1(irrelevant) − F1(original), test set, 95% source-bootstrap CI",
                  color=INK2, fontsize=9, labelpad=8)
    handles = [Line2D([], [], color=SERIES[L], marker=MARKER[L], markersize=7, linewidth=2,
                      markeredgecolor=SURFACE, label=L) for L in IRRELEVANT]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2,
              frameon=False, fontsize=9, labelcolor=INK2, handlelength=2.2)
    fig.suptitle("H1: no detector shows a supported F1 loss from irrelevant evidence",
                 x=0.02, ha="left", y=0.995, fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.02, 0.012, "Refuted = whole CI above −δ; supported needs Holm p < 0.05 and ΔF1 ≤ −δ. "
             "Verdicts from src/hypothesis_tests.py.", fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.2, right=0.74, top=0.84, bottom=0.17)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


def fig_h2(summ: List[Dict[str, Any]], out: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = len(summ)
    fig, ax = plt.subplots(figsize=(8.6, 0.62 * n + 1.8), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    ys = list(range(n))[::-1]
    ax.axvspan(-DELTA, DELTA, color=GRID, alpha=0.55, linewidth=0, zorder=1)
    for y, s in zip(ys, summ):
        h = s["h2"]
        lo, hi = h["ci95"]
        ax.plot([lo, hi], [y, y], color=H2_COLOR, linewidth=2, solid_capstyle="round", zorder=3)
        ax.plot(h["delta_flip"], y, marker="o", markersize=8, color=H2_COLOR,
                markeredgecolor=SURFACE, markeredgewidth=2, linestyle="none", zorder=4)
        n_e = h["eligible_n"]
        note = (f"{h['caught_conflict']}/{n_e} vs {h['flagged_control']}/{n_e}  "
                f"→ {h['verdict']}")
        if s["key"] == "hhem_s1":
            note += "\n(0 by construction under S1)"
        ax.annotate(note, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(10, 0),
                    textcoords="offset points", va="center", ha="left", fontsize=8.5,
                    color=INK2)
    ax.axvline(0, color=AXIS, linewidth=1, zorder=2)
    ax.annotate(f"shaded: ±δ = ±{DELTA:.2f}", xy=(DELTA, n - 0.45), xytext=(4, 0),
                textcoords="offset points", ha="left", va="bottom", fontsize=8.5, color=INK2)
    ax.set_yticks(ys)
    ax.set_yticklabels([s["label"] for s in summ])
    ax.set_ylim(-0.6, n - 0.35)
    ax.set_xlim(-0.15, 0.80)
    ax.set_xlabel("Δflip = P(flag | contradictory) − P(flag | irrelevant_random), grounded "
                  "answers passed on original; 95% CI", color=INK2, fontsize=9, labelpad=8)
    fig.suptitle("H2: only DeBERTa, which has a contradiction output, flags inserted conflicts",
                 x=0.02, ha="left", y=0.995, fontsize=11.5, color=INK, fontweight="bold")
    fig.text(0.02, 0.005, "Right column: caught under contradictory vs flagged under the "
             "matched control, out of the eligible answers (differs per detector).",
             fontsize=7.5, color=MUTED)
    fig.subplots_adjust(left=0.2, right=0.70, top=0.86, bottom=0.2)
    fig.savefig(out, facecolor=SURFACE)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# markdown
# --------------------------------------------------------------------------------------

def f3(x) -> str:
    return "—" if x is None else f"{x:.3f}"


def sgn(x) -> str:
    return f"{x:+.3f}"


def render(summ: List[Dict[str, Any]], revision: str) -> str:
    L: List[str] = []
    L.append("# Test-set results: all three detectors\n")
    L.append(f"Generated by `scripts/summarize_test.py` at code revision `{revision}` from "
             "committed files only; no model was re-run. Verdicts are copied from each "
             "detector's `hypotheses*_test.json` (`src/hypothesis_tests.py`, the only place a "
             "hypothesis is decided). Counts and F1 recomputed here from the shared prediction "
             "files match those files exactly. Machine-readable copy: `reports/test_summary.json`.\n")
    L.append("Test set: 300 answers (150 hallucinated / 150 clean), 4 conditions, one run per "
             "detector at its frozen threshold (analysis plan §7). Settings per plan §6: "
             "DeBERTa S1 only, MiniCheck S2 only, HHEM both.\n")

    # verdict overview
    L.append("## 1. Verdicts\n")
    L.append("| detector | H1 random | H1 topical | H2 |")
    L.append("|---|---|---|---|")
    for s in summ:
        cells = []
        for lv in IRRELEVANT:
            d = s["h1"]["levels"][lv]
            v = f"**{d['verdict']}**"
            if d["strict"]["verdict"] != d["verdict"]:
                v += f" (strict: {d['strict']['verdict']})"
            cells.append(v)
        cells.append(f"**{s['h2']['verdict']}**")
        L.append(f"| {s['label']} | " + " | ".join(cells) + " |")
    L.append("")

    # H1
    L.append(f"## 2. H1: ΔF1 per irrelevant level (δ = {DELTA}, Holm across the two levels)\n")
    L.append("![H1](figures/test_h1_delta_f1.png)\n")
    L.append("| detector | F1 original | level | F1 level | ΔF1 | 95% CI | p (raw) | p (Holm) "
             "| verdict | strict: adjusted CI | strict verdict |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for s in summ:
        for lv in IRRELEVANT:
            d = s["h1"]["levels"][lv]
            st = d["strict"]
            L.append(f"| {s['label']} | {f3(s['h1']['f1_original'])} | {lv} | "
                     f"{f3(d['f1_condition'])} | {sgn(d['delta_f1'])} | "
                     f"[{sgn(d['ci95'][0])}, {sgn(d['ci95'][1])}] | {d['p_raw']:.3f} | "
                     f"{d['p_holm']:.3f} | {d['verdict']} | "
                     f"[{sgn(st['adjusted_ci'][0])}, {sgn(st['adjusted_ci'][1])}] "
                     f"({st['adjusted_ci_level']:.3f}) | {st['verdict']} |")
    L.append("")
    L.append("Plan §4 descriptive rates (same answers, frozen thresholds):\n")
    L.append("| detector | level | false alarms on grounded answers passed on original | "
             "induced misses on ungrounded answers flagged on original |")
    L.append("|---|---|---|---|")
    for s in summ:
        for lv in IRRELEVANT:
            t = s["transitions"][lv]
            L.append(f"| {s['label']} | {lv} | {t['grounded_now_flagged']}/"
                     f"{t['grounded_passed_on_original']} "
                     f"({100 * t['grounded_now_flagged_rate']:.1f}%) | "
                     f"{t['ungrounded_now_passed']}/{t['ungrounded_flagged_on_original']} "
                     f"({100 * t['ungrounded_now_passed_rate']:.1f}%) |")
    L.append("")

    # H2
    L.append(f"## 3. H2: Δflip, contradictory vs the matched control (δ = {DELTA})\n")
    L.append("![H2](figures/test_h2_delta_flip.png)\n")
    L.append("Eligible = originally grounded answers the detector passed on original evidence, "
             "so the eligible set differs per detector and the Δflip values are not computed on "
             "identical answers.\n")
    L.append("| detector | eligible | caught under contradictory | flagged under "
             "irrelevant_random | Δflip | 95% CI | p (raw) | verdict |")
    L.append("|---|---|---|---|---|---|---|---|")
    for s in summ:
        h = s["h2"]
        L.append(f"| {s['label']} | {h['eligible_n']} | {h['caught_conflict']} "
                 f"({100 * h['rate_conflict']:.1f}%) | {h['flagged_control']} "
                 f"({100 * h['rate_control']:.1f}%) | {sgn(h['delta_flip'])} | "
                 f"[{sgn(h['ci95'][0])}, {sgn(h['ci95'][1])}] | {h['p_raw']:.3f} | "
                 f"{h['verdict']} |")
    L.append("")
    L.append("Second reference point, not pre-registered as the control (plan §5): the same "
             "eligible answers flagged under `irrelevant_topical`.\n")
    L.append("| detector | flagged under irrelevant_topical |")
    L.append("|---|---|")
    for s in summ:
        t = s["transitions"]["irrelevant_topical"]
        L.append(f"| {s['label']} | {t['grounded_now_flagged']}/"
                 f"{t['grounded_passed_on_original']} |")
    L.append("")

    # per-condition table
    L.append("## 4. Every condition at the frozen threshold\n")
    L.append("Labels (plan §3): official RAGTruth labels for `original` and both irrelevant "
             "levels; under the proposal's grounding rule every `contradictory` answer is not "
             "fully grounded (1), so that condition has one class and only its flag rate is "
             "reported. Label counts are printed per condition (plan §6, point 2). AUROC is "
             "taken from each detector's own results file.\n")
    L.append("| detector | condition | labels 1 / 0 | flag rate | precision | recall | F1 | BAcc "
             "| FPR | AUROC |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for s in summ:
        for c in CONDITIONS:
            e = s["per_condition"][c]
            lab = f"{e['label_positive']} / {e['label_negative']}"
            if c == "contradictory":
                L.append(f"| {s['label']} | {c} | {lab} | {f3(e['flag_rate'])} | — | — | — | — "
                         "| — | — |")
            else:
                L.append(f"| {s['label']} | {c} | {lab} | {f3(e['flag_rate'])} | "
                         f"{f3(e['precision'])} | "
                         f"{f3(e['recall'])} | {f3(e['f1'])} | {f3(e['balanced_accuracy'])} | "
                         f"{f3(e['fpr'])} | {f3(e['auroc'])} |")
    L.append("")
    L.append("Answers that change decision against original, all 300 answers:\n")
    L.append("| detector | condition | passed → flagged | flagged → passed |")
    L.append("|---|---|---|---|")
    for s in summ:
        for c in CONDITIONS[1:]:
            t = s["transitions"][c]
            L.append(f"| {s['label']} | {c} | {t['flip_up_all']} | {t['flip_down_all']} |")
    L.append("")

    L.append("## 5. Notes for the write-up\n")
    L.append("These are facts about the numbers above that the report should state; none of them "
             "changes a verdict.\n")
    L.append("- **HHEM S1's H2 result is zero by construction, not a measurement.** Under S1 the "
             "sentence risk is 1 − max over passages, so adding a passage can only lower it. An "
             "answer that passed on original evidence can never be flagged after an insertion: "
             "Δflip is exactly 0 for any data. Its H1 ΔF1 of 0 has the same cause in one "
             "direction (decisions can only move from flagged to passed); that none moved on test "
             "is the empirical part. See `reports/hhem_s1_vs_s2.md`.")
    L.append("- **Plan §5 says MiniCheck's Δflip is ≈ 0 by construction.** That holds only for "
             "per-passage max aggregation (S1). MiniCheck runs S2, where it is not constrained; "
             "its measured Δflip is small (+0.034) but not structurally zero.")
    L.append("- **H2 eligible sets differ** (see §3), because eligibility depends on each "
             "detector's own original-evidence decision.")
    L.append("- **Primary and strict H1 readings disagree once**: MiniCheck, irrelevant_random "
             "(refuted vs inconclusive). Plan §4 requires both to be shown.")
    L.append("- **DeBERTa's H1 random verdict changed from dev to test** (dev ΔF1 −0.055, "
             "supported under the primary rule; test −0.021, inconclusive). The test verdict is "
             "the confirmatory one.")
    L.append("")
    return "\n".join(L)


def main() -> int:
    import subprocess
    try:
        revision = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                           text=True).strip()
    except Exception:
        revision = "unknown"

    summ = [summarize_run(r) for r in RUNS]
    os.makedirs(p("reports", "figures"), exist_ok=True)
    fig_h1(summ, p("reports", "figures", "test_h1_delta_f1.png"))
    fig_h2(summ, p("reports", "figures", "test_h2_delta_flip.png"))
    with open(p("reports", "test_summary.json"), "w") as fh:
        json.dump({"code_revision": revision, "delta": DELTA, "runs": summ}, fh, indent=2)
    with open(p("reports", "test_summary.md"), "w") as fh:
        fh.write(render(summ, revision))
    print("cross-checks passed for", ", ".join(s["key"] for s in summ))
    print("wrote reports/test_summary.md, reports/test_summary.json, "
          "reports/figures/test_h1_delta_f1.png, reports/figures/test_h2_delta_flip.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
