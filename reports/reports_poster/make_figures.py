"""Figures and numbers for reports/reports_poster/report.md.

Reads committed outputs only; no model is re-run. Run from the repo root:
    ./.venv/bin/python reports/reports_poster/make_figures.py
Writes reports/reports_poster/figures/*.png and reports/reports_poster/numbers.json.
"""
import json
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
os.chdir(ROOT)
sys.path.insert(0, "scripts")
sys.path.insert(0, "src")
import hhem_control_analysis as hca  # noqa: E402

OUT = "reports/reports_poster"
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# Validated categorical palette (dataviz default, slots 1-4, fixed order by detector).
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
GRAY, INK, INK2 = "#bdbdbd", "#191919", "#666666"
DET = [("deberta_s1", "DeBERTa-NLI (S1)", BLUE), ("hhem_s1", "HHEM (S1)", ORANGE),
       ("hhem_s2", "HHEM (S2)", AQUA), ("minicheck_s2", "MiniCheck (S2)", YELLOW)]

plt.rcParams.update({
    "font.size": 12, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8, "axes.axisbelow": True,
    "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
})
N = {}
summ = {r["key"]: r for r in json.load(open("reports/test_summary.json"))["runs"]}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


# ---------------------------------------------------------------- Fig 1: H1 forest plot
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.axvspan(-0.05, 0.05, color="#f3f3f3", zorder=0)
ax.axvline(-0.05, color=INK2, ls="--", lw=1)
ax.axvline(0, color=INK2, lw=0.8)
labels, y = [], 0
for key, name, col in DET:
    for lvl, mk in (("irrelevant_random", "o"), ("irrelevant_topical", "s")):
        h = summ[key]["h1"]["levels"][lvl]
        lo, hi = h["ci95"]
        ax.plot([lo, hi], [y, y], color=col, lw=2)
        ax.plot(h["delta_f1"], y, mk, color=col, ms=9, mec="white", mew=1.5)
        labels.append(f"{name} · {lvl.split('_')[1]}")
        N.setdefault("h1", {})[f"{key}/{lvl}"] = {"delta_f1": h["delta_f1"], "ci95": h["ci95"],
                                                 "verdict": h["verdict"]}
        y -= 1
ax.set_yticks(range(0, y, -1), labels)
ax.set_xlim(-0.09, 0.06)
ax.set_xlabel("ΔF1 after inserting one irrelevant passage (95% CI)")
ax.text(-0.051, -7.4, "δ = −0.05\n(pre-registered)", ha="right", va="bottom", color=INK2, fontsize=10)
ax.grid(axis="y", visible=False)
ax.set_title("Irrelevant evidence: no detector loses ≥ 0.05 F1", loc="left", color=INK)
save(fig, "fig1_h1_irrelevant.png")

# ---------------------------------------------------------------- Fig 2: H2 catch vs control
fig, ax = plt.subplots(figsize=(8, 4.2))
x = np.arange(len(DET))
w = 0.36
for i, (key, name, col) in enumerate(DET):
    h = summ[key]["h2"]
    rc, rr = h["rate_conflict"] * 100, h["rate_control"] * 100
    ax.bar(i - w / 2 - 0.01, rc, w, color=col, edgecolor="white")
    ax.bar(i + w / 2 + 0.01, rr, w, color=col, alpha=0.35, edgecolor="white", hatch="//")
    ax.text(i - w / 2, rc + 1.5, f"{h['caught_conflict']}/{h['eligible_n']}", ha="center",
            fontsize=10, color=INK)
    ax.text(i + w / 2, rr + 1.5, f"{h['flagged_control']}/{h['eligible_n']}", ha="center",
            fontsize=10, color=INK2)
    N.setdefault("h2", {})[key] = {k: h[k] for k in ("eligible_n", "caught_conflict",
                                                      "flagged_control", "delta_flip", "ci95",
                                                      "verdict")}
ax.set_xticks(x, [d[1] for d in DET])
ax.set_ylabel("% of grounded answers flagged")
ax.set_ylim(0, 75)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=GRAY, label="contradicting passage added"),
                   Patch(facecolor=GRAY, alpha=0.35, hatch="//", label="irrelevant passage added (control)")],
          frameon=False, loc="upper right")
ax.grid(axis="x", visible=False)
ax.set_title("Contradicting evidence: only DeBERTa reacts", loc="left", color=INK)
save(fig, "fig2_h2_contradiction.png")

# ---------------------------------------------------------------- Fig 3: flag rate by condition
conds = [("original", "original"), ("irrelevant_random", "+ irrelevant"),
         ("contradictory", "+ contradicting")]
fig, ax = plt.subplots(figsize=(8, 4.2))
for key, name, col in DET:
    pc = summ[key]["per_condition"]
    v = [pc[c]["flagged"] for c, _ in conds]
    ax.plot(range(3), v, "-o", color=col, lw=2, ms=8, mec="white", mew=1.5)
    nudge = {"hhem_s1": 4, "minicheck_s2": -5}.get(key, 0)
    ax.text(2.08, v[2] + nudge, f"{name}  {v[0]}→{v[2]}", va="center", color=INK, fontsize=10)
    N.setdefault("flagged", {})[key] = dict(zip([c for c, _ in conds], v))
ax.set_xticks(range(3), [c[1] for c in conds])
ax.set_xlim(-0.2, 3.0)
ax.set_ylabel("answers flagged (of 300)")
ax.grid(axis="x", visible=False)
ax.set_title("Adding a contradiction lowers the flag count for HHEM and MiniCheck",
             loc="left", color=INK, fontsize=12)
save(fig, "fig3_flag_counts.png")

# ---------------------------------------------------------------- HHEM pair-level analysis
d = hca.load("test")
tg = hca.target_sentences(d)
ids = sorted(tg)
pr1, an2 = d["pairs"]["s1"], d["answers"]["s2"]
cut = 1 - d["frozen"]["s1"]["threshold"]
best_orig = defaultdict(float)
for (c, a, si, _), v in pr1.items():
    if c == "original":
        best_orig[(a, si)] = max(best_orig[(a, si)], v)
p_con = np.array([pr1[("contradictory", a, tg[a]["sentence"], tg[a]["slot"])] for a in ids])
p_irr = np.array([pr1[("irrelevant_random", a, tg[a]["sentence"], tg[a]["slot"])] for a in ids])
p_org = np.array([best_orig[(a, tg[a]["sentence"])] for a in ids])
N["hhem_pairs"] = {
    "n": len(ids), "flag_cut_p_consistent": cut,
    "median": {"contradicting": float(np.median(p_con)), "irrelevant": float(np.median(p_irr)),
               "best_original": float(np.median(p_org))},
    "contradicting_above_irrelevant": int((p_con > p_irr).sum()),
    "contradicting_above_every_original": int((p_con > p_org).sum()),
    "pair_alone_flags": {"contradicting": int((p_con <= cut).sum()),
                         "irrelevant": int((p_irr <= cut).sum())},
}

# Fig 4: distribution of P(consistent), three small multiples sharing x
bins = np.linspace(0, 1, 26)
fig, axs = plt.subplots(3, 1, figsize=(8, 5.2), sharex=True)
for ax, (vals, lab, col) in zip(axs, [(p_org, "best original passage", GRAY),
                                       (p_con, "contradicting passage", ORANGE),
                                       (p_irr, "irrelevant passage (same slot)", BLUE)]):
    ax.hist(vals, bins=bins, color=col, edgecolor="white", linewidth=1.5)
    ax.axvline(np.median(vals), color=INK, lw=1.5)
    ax.text(0.5, 0.82, f"{lab} — median {np.median(vals):.2f}", transform=ax.transAxes,
            ha="center", color=INK, fontsize=11)
    ax.set_ylabel("sentences", fontsize=10)
    ax.grid(axis="x", visible=False)
axs[-1].set_xlabel("HHEM P(consistent) for the targeted answer sentence  (high = \"supported\")")
axs[0].set_title("A contradicting passage scores far above an irrelevant one", loc="left",
                 color=INK)
save(fig, "fig4_hhem_pair_scores.png")

# Fig 5: by contradiction type, share that a single pair would flag
bt = defaultdict(list)
for a, v in zip(ids, p_con):
    bt[tg[a]["type"] or "unknown"].append(v)
order = sorted(bt, key=lambda k: np.mean(np.array(bt[k]) <= cut))
names = {"numeric": "changed number", "temporal": "changed date/order", "entity": "swapped entity",
         "causal": "changed cause", "polarity": "negation", "meta_evidence": "meta-evidence"}
fig, ax = plt.subplots(figsize=(8, 3.8))
rates = [np.mean(np.array(bt[k]) <= cut) * 100 for k in order]
ax.barh(range(len(order)), rates, color=ORANGE, edgecolor="white", height=0.7)
for i, k in enumerate(order):
    ax.text(rates[i] + 1, i, f"{sum(np.array(bt[k]) <= cut)}/{len(bt[k])}", va="center",
            fontsize=10, color=INK)
ax.set_yticks(range(len(order)), [names.get(k, k) for k in order])
ax.set_xlabel("% of contradicting passages HHEM scores as not supporting the claim")
ax.set_xlim(0, 75)
ax.grid(axis="y", visible=False)
ax.set_title("Which contradictions HHEM notices, by type", loc="left", color=INK)
save(fig, "fig5_by_type.png")
N["by_type"] = {k: {"n": len(v), "flagged": int(sum(np.array(v) <= cut)),
                    "median_p": float(np.median(v))} for k, v in bt.items()}

# Fig 6: S2 change in target-sentence risk
dc = np.array([an2[("contradictory", a)]["sentence_risks"][tg[a]["sentence"]]
               - an2[("original", a)]["sentence_risks"][tg[a]["sentence"]] for a in ids])
di = np.array([an2[("irrelevant_random", a)]["sentence_risks"][tg[a]["sentence"]]
               - an2[("original", a)]["sentence_risks"][tg[a]["sentence"]] for a in ids])
N["hhem_s2_target_delta_risk"] = {"contradicting_mean": float(dc.mean()),
                                  "irrelevant_mean": float(di.mean()),
                                  "contradicting_up_gt_0.2": int((dc > 0.2).sum()),
                                  "irrelevant_up_gt_0.2": int((di > 0.2).sum())}
fig, ax = plt.subplots(figsize=(8, 3.6))
b2 = np.linspace(-1, 1, 41)
ax.hist(dc, bins=b2, color=ORANGE, alpha=0.85, edgecolor="white", label=f"contradicting (mean {dc.mean():+.3f})")
ax.hist(di, bins=b2, color=BLUE, alpha=0.5, edgecolor="white", label=f"irrelevant (mean {di.mean():+.3f})")
ax.axvline(0, color=INK, lw=1)
ax.set_yscale("log")
ax.set_xlabel("change in the targeted sentence's risk vs original (HHEM S2, all passages joined)")
ax.set_ylabel("sentences (log)")
ax.legend(frameon=False)
ax.grid(axis="x", visible=False)
ax.set_title("Seeing both passages together does not raise risk", loc="left", color=INK)
save(fig, "fig6_hhem_s2_delta.png")

# ---------------------------------------------------------------- Fig 7: AUROC trade-off
deb = pd.read_csv("outputs/deberta/test_scores.csv")
s1 = pd.read_csv("outputs/hhem/test_s1_scores.csv")
s2 = pd.read_csv("outputs/hhem/test_s2_scores.csv")
mc = pd.read_csv("outputs/minicheck/test_scores.csv")
mc = mc[mc.condition == "original"][["answer_id", "support"]]
sup = {}
for line in open("outputs/deberta/test/answers.jsonl"):
    r = json.loads(line)
    if r["condition"] == "original":
        sup[r["answer_id"]] = max(1 - e for e in r["sentence_max_entailment"])
df = deb[["answer_id", "source_id", "official_has_hallucination", "original_risk"]].rename(
    columns={"original_risk": "deb"})
df["deb_sup"] = df.answer_id.map(sup)
df = (df.merge(s1[["answer_id", "original_risk"]].rename(columns={"original_risk": "h1"}))
        .merge(s2[["answer_id", "original_risk"]].rename(columns={"original_risk": "h2"}))
        .merge(mc.assign(mc=1 - mc.support)[["answer_id", "mc"]]))
assert len(df) == 300
cols = [("deb", "DeBERTa-NLI\n(full)", BLUE), ("deb_sup", "DeBERTa-NLI\n(support only)", BLUE),
        ("h1", "HHEM (S1)", ORANGE), ("h2", "HHEM (S2)", AQUA), ("mc", "MiniCheck (S2)", YELLOW)]
yv = df.official_has_hallucination.values
rng = np.random.default_rng(0)
grp = {s: np.where(df.source_id.values == s)[0] for s in df.source_id.unique()}
srcs = list(grp)
boots = {c: [] for c, _, _ in cols}
for _ in range(2000):
    idx = np.concatenate([grp[s] for s in rng.choice(srcs, len(srcs))])
    for c, _, _ in cols:
        boots[c].append(roc_auc_score(yv[idx], df[c].values[idx]))
N["auroc_original"] = {}
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, (c, lab, col) in enumerate(cols):
    a = roc_auc_score(yv, df[c])
    lo, hi = np.percentile(boots[c], [2.5, 97.5])
    hatch = "//" if c == "deb_sup" else None
    ax.bar(i, a - 0.5, 0.62, bottom=0.5, color=col, alpha=0.45 if hatch else 1,
           hatch=hatch, edgecolor="white")
    ax.plot([i, i], [lo, hi], color=INK, lw=1.5)
    ax.text(i, hi + 0.01, f"{a:.3f}", ha="center", fontsize=10, color=INK)
    N["auroc_original"][c] = {"auroc": a, "ci95": [lo, hi]}
diffs = {}
for c in ("deb", "deb_sup"):
    for o in ("h1", "h2", "mc"):
        dd = np.array(boots[c]) - np.array(boots[o])
        diffs[f"{c}-{o}"] = {"diff": roc_auc_score(yv, df[c]) - roc_auc_score(yv, df[o]),
                             "ci95": list(np.percentile(dd, [2.5, 97.5]))}
N["auroc_diffs"] = diffs
ax.set_xticks(range(len(cols)), [c[1] for c in cols], fontsize=10)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("AUROC, original evidence (95% CI)")
ax.grid(axis="x", visible=False)
ax.set_title("The conflict-aware detector ranks answers worst", loc="left", color=INK)
save(fig, "fig7_auroc_tradeoff.png")

N["_note"] = ("AUROC comparisons, support-only DeBERTa and all HHEM pair-level numbers are "
              "exploratory (not pre-registered). Bootstrap resamples source questions, seed 0.")
json.dump(N, open(os.path.join(OUT, "numbers.json"), "w"), indent=1, default=float)
print(json.dumps({k: N[k] for k in ("hhem_pairs", "hhem_s2_target_delta_risk", "auroc_original",
                                     "auroc_diffs", "flagged")}, indent=1, default=float))
