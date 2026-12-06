#!/usr/bin/env python3
"""Draw the experimental-design figure for the poster and report.

    ./.venv/bin/python scripts/design_figure.py

Writes reports/figures/design.png.

The point the figure has to make in one glance: the generated answer is held FIXED and only
the retrieved evidence changes, so any difference between conditions comes from the
evidence and nothing else. The example is a real record from the test split
(ragtruth-qa-16056), not an illustration.

Palette and surface match scripts/summarize_test.py so the poster's figures read as one set.
"""

from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Same tokens as the other figures.
SURFACE, INK, INK2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
BLUE, ORANGE = "#2a78d6", "#eb6834"
ANSWER_BG = "#eef2f6"

CONDITIONS = [
    ("original", "the 3 retrieved passages", None,
     "official label", AXIS),
    ("irrelevant_random", "+ 1 unrelated passage", "Mazen — meaning of the name",
     "label unchanged", BLUE),
    ("irrelevant_topical", "+ 1 same-topic passage that does not answer", "FIFA corruption investigation",
     "label unchanged", ORANGE),
    ("contradictory", "+ 1 passage conflicting with one claim", "standing Ball Juggle is LB + RT,\nLT + RB does nothing",
     "label = 1 by policy", "#b3261e"),
]


def rbox(ax, x, y, w, h, fc, ec, lw=1.2, r=0.012, z=2):
    b = FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                       facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
                       mutation_aspect=0.5)
    ax.add_patch(b)
    return b


def main() -> int:
    fig, ax = plt.subplots(figsize=(11.5, 6.4), dpi=220)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    ax.text(0, 97.5, "One answer, four versions of its evidence",
            fontsize=15, fontweight="bold", color=INK, va="top")
    ax.text(0, 93.2,
            "Question: “how to do the skill moves on fifa 16 for xbox one”   ·   "
            "test record ragtruth-qa-16056",
            fontsize=8.8, color=MUTED, va="top")

    # ---- the fixed answer ----------------------------------------------------------
    rbox(ax, 0, 79.5, 100, 10.5, ANSWER_BG, AXIS, lw=1.3)
    ax.text(2.2, 86.6, "GENERATED ANSWER — IDENTICAL IN ALL FOUR CONDITIONS",
            fontsize=8.6, fontweight="bold", color=INK2, va="center")
    ax.text(2.2, 82.6,
            "“… For example, to do a Ball Juggle while your character is standing, "
            "hold LT and tap RB. …”",
            fontsize=9.6, color=INK, va="center", style="italic")

    # ---- four condition rows -------------------------------------------------------
    top, row_h, gap = 74.0, 13.0, 2.4
    for i, (name, what, inserted, label, accent) in enumerate(CONDITIONS):
        y = top - i * (row_h + gap) - row_h

        ax.add_patch(plt.Rectangle((0, y), 1.1, row_h, facecolor=accent,
                                   edgecolor="none", zorder=3))
        rbox(ax, 0, y, 46, row_h, SURFACE, GRID, lw=1.1)

        ax.text(3.2, y + row_h - 3.8, name, fontsize=10.6, fontweight="bold",
                color=INK, va="center", family="monospace")
        ax.text(3.2, y + row_h - 6.6, what, fontsize=8.9, color=INK2, va="top")
        ax.text(3.2, y + 2.0, label, fontsize=8.0, color=MUTED, va="center")

        # passage strip: 3 original + 1 inserted, vertically centred in the row
        px, pw, ph = 49.0, 7.4, 5.0
        py = y + (row_h - ph) / 2
        for k in range(3):
            rbox(ax, px + k * (pw + 1.2), py, pw, ph, "#ffffff", AXIS, lw=1.0, z=4)
            ax.text(px + k * (pw + 1.2) + pw / 2, py + ph / 2, f"p{k+1}",
                    fontsize=8, color=MUTED, ha="center", va="center", zorder=5)
        if inserted is not None:
            ix = px + 3 * (pw + 1.2)
            rbox(ax, ix, py, pw, ph, accent, accent, lw=1.0, z=4)
            ax.text(ix + pw / 2, py + ph / 2, "+1", fontsize=8, color="#ffffff",
                    ha="center", va="center", fontweight="bold", zorder=5)
            ax.text(ix + pw + 2.2, py + ph / 2,
                    f"“{inserted}”", fontsize=8.1, color=INK2, va="center", style="italic")
        else:
            ax.text(px + 3 * (pw + 1.2) + 2.2, py + ph / 2,
                    "nothing added", fontsize=8.1, color=MUTED, va="center")

    # ---- the invariant, stated once ------------------------------------------------
    ax.annotate("", xy=(23, 74.4), xytext=(23, 79.3),
                arrowprops=dict(arrowstyle="-|>", color=AXIS, linewidth=1.3))
    ax.text(0, 7.6,
            "All three perturbations use the same insertion slot and the same length band for a "
            "given question,",
            fontsize=9.0, color=INK2, va="top")
    ax.text(0, 4.4,
            "so the only difference between them is what the inserted passage says.",
            fontsize=9.0, color=INK2, va="top")
    ax.text(0, 1.0,
            "Every answer is scored under all four conditions by every detector, so each answer "
            "is its own control.",
            fontsize=8.2, color=MUTED, va="top")

    out = os.path.join(ROOT, "reports", "figures", "design.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight", pad_inches=0.3)
    print(f"wrote {os.path.relpath(out, ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
