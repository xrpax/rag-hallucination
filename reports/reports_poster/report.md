# Poster report: conclusions, with the evidence behind each

Source material for the poster's Results and Conclusion blocks. Every number comes from
committed files (test split, 300 answers × 4 evidence conditions, frozen thresholds). No
model was re-run.

- Figures: `figures/`. Regenerate them with
  `./.venv/bin/python reports/reports_poster/make_figures.py`, which needs
  `requirements/requirements-analysis.txt`.
- Machine-readable numbers: `numbers.json`.
- Code revision when generated: `320ffe0`.

**Pre-registered vs exploratory.** Conclusions 1 and 2's headline, plus the H2 rates in
Conclusion 5, are the pre-registered H1/H2 tests. Everything else is exploratory: the HHEM
passage-level analysis, the AUROC comparison, and support-only DeBERTa. Those analyses were
chosen after the test results were committed, so they explain the pre-registered result
and decide nothing. Mark them that way on the poster.

![design](figures/fig0_design.png)

**Setup in one paragraph.** Each answer is held fixed and only its retrieved evidence
changes. There are four conditions:
- **original:** the 3 retrieved passages;
- **+ irrelevant (random):** plus an unrelated passage;
- **+ irrelevant (topical):** plus a same-topic passage that doesn't answer the question;
- **+ contradicting:** plus a passage that contradicts exactly one sentence of the answer.

All inserted passages use the same slot and length band. Three detectors are tested in
four runs:
- **DeBERTa-v3 NLI**, S1 (each passage scored separately, best taken);
- **HHEM-2.1-Open**, both S1 and S2 (all passages joined into one document);
- **MiniCheck**, S2.

---

## Conclusion 1: Irrelevant evidence barely matters, for any detector

![H1](figures/fig1_h1_irrelevant.png)

Inserting one unrelated or same-topic passage changes F1 by at most 0.021. The
pre-registered H1 says a detector "degrades" if F1 drops by at least δ = 0.05.

| run | ΔF1 random [95% CI] | ΔF1 topical [95% CI] |
|---|---|---|
| DeBERTa (S1) | −0.021 [−0.055, +0.008] · inconclusive | +0.004 [−0.017, +0.028] · refuted |
| HHEM (S1) | 0.000 · refuted | 0.000 · refuted |
| HHEM (S2) | −0.001 [−0.024, +0.022] · refuted | 0.000 [−0.020, +0.020] · refuted |
| MiniCheck (S2) | −0.011 [−0.045, +0.023] · refuted | −0.009 [−0.040, +0.023] · refuted |

**How to read it.** Every point sits near 0, and every interval except one stays inside
the grey band. The exception is DeBERTa with a random passage: its interval just crosses
−0.05, so that result is *inconclusive*, not a detected loss. Don't write "DeBERTa degrades
with irrelevant evidence."

"Refuted" means the CI rules out a loss of 0.05 or more. It does not mean there is no
effect at all.

---

## Conclusion 2: A contradicting passage can make an answer look *more* grounded

![H2](figures/fig2_h2_contradiction.png)

**The pre-registered test (H2).** Take the grounded answers each detector passed on
original evidence, then add a contradicting passage. How many are now flagged? The control
is the same answers with an irrelevant passage in the same slot.

- **DeBERTa:** 56 of 87 flagged vs 3 of 87 for the control. Δflip +0.61, CI [+0.49, +0.72],
  **supported**.
- **HHEM (S2):** 3/115 vs 6/115. Inconclusive.
- **MiniCheck:** 7/119 vs 3/119. Inconclusive.
- **HHEM (S1):** 0/118 vs 0/118. This is zero by construction, not a measurement: under S1,
  adding a passage can only lower risk.

For HHEM and MiniCheck, the catch rate under a contradiction is no higher than their
false-alarm rate under an irrelevant passage.

![flag counts](figures/fig3_flag_counts.png)

**The surprising part: the flag counts go *down*.** Across all 300 answers, adding a
contradicting passage *lowers* the number of flagged answers:

| run | original | + contradicting |
|---|---|---|
| HHEM S1 | 147 | 135 |
| HHEM S2 | 162 | 155 |
| MiniCheck | 144 | 134 |
| DeBERTa | 171 | 254 |

DeBERTa is the only run that moves the way a conflict-aware detector should.

![pair scores](figures/fig4_hhem_pair_scores.png)

**Why the flags go down: HHEM scores the contradiction as support** (exploratory). Each
contradicting passage targets one answer sentence. Fig 4 plots HHEM's P(consistent) for
that sentence against each kind of passage, scored alone:

- **best original passage:** median 0.90;
- **contradicting passage:** median 0.34, spread across the whole range;
- **irrelevant passage in the same slot:** median 0.01, almost always ≈ 0.

The contradicting passage scores above the irrelevant one for 295 of 300 sentences. For
54 of 300, it scores above *every* real passage, so it becomes the sentence's strongest
"support." A passage that disagrees about a fact still talks about that fact, and a
support-only model reads the overlap as support.

Word overlap alone explains little of this: Spearman ρ = 0.18 between claim-word coverage
and P(consistent).

### Example for the poster callout (real test case)

> **Answer sentence:** "it appears that patterned rollers can work well for certain applications"
> **Inserted passage:** "Patterned and texture rollers … **do not work well for any application**."
>
> HHEM P(consistent): **0.98** for the contradicting passage · 0.98 for the best original
> passage · 0.04 for an irrelevant passage in the same slot.

This case was hand-picked for clarity from the 54 where the contradiction outscores every
real passage, so it is not typical: the median is 0.34. Caption it "example." Other clear
cases:

- **FIFA 16 controls, entity swap:** the answer says "hold LT, tap RB"; the passage says
  "LB + RT; LT + RB does nothing." Scores 0.978 contradicting / 0.889 best original / 0.020
  irrelevant.
- **Graph paper, reversed cause:** scores 0.943 / 0.844 / 0.007.

More cases: `./.venv/bin/python reports/reports_poster/find_examples.py`.

---

## Conclusion 3: Seeing all the passages together doesn't fix it, so the problem is the model's output

![S2](figures/fig6_hhem_s2_delta.png)

One might expect a detector that reads all passages at once (S2) to notice that two of them
disagree. It doesn't. With the original and the contradicting passage in the same document,
the targeted sentence's HHEM risk *falls* on average:

- **contradicting passage added:** mean change −0.058;
- **irrelevant passage added:** mean change −0.011;
- **risk rose by more than 0.2** for only 1 of 300 sentences.

Re-aggregating the per-passage scores doesn't rescue S1 either. A rule that flags any
low-scoring pair would catch at most 111 of 300 contradicting pairs, and it would flag 296
of 300 *irrelevant* pairs. A two-way supported/not-supported score has no way to say "this
passage disagrees" as opposed to "this passage is off-topic." Used to tell the two apart,
its AUROC is 0.046, which is systematically backwards.

**Implication.** The S1-vs-S2 difference between DeBERTa and MiniCheck cannot explain why
only DeBERTa catches conflicts: HHEM, run both ways, catches them in neither. What DeBERTa
has is a separate *contradiction* output.

Caveat: this mechanism was measured on HHEM. MiniCheck has no comparable passage-level
scores, so for MiniCheck we know only *that* it misses contradictions, not why.

---

## Conclusion 4: Some contradictions are much harder to catch than others

![by type](figures/fig5_by_type.png)

Share of contradicting passages that HHEM, scored per passage, rates as *not* supporting
the targeted sentence:

| contradiction type | caught (scored as not supporting) | median P(consistent) |
|---|---|---|
| changed date / order (temporal) | 24/42 (57%) | 0.13 |
| changed number | 25/53 (47%) | 0.19 |
| swapped entity | 37/111 (33%) | 0.43 |
| changed cause | 12/40 (30%) | 0.40 |
| negation (polarity) | 12/47 (26%) | 0.52 |
| meta-evidence | 1/7 | 0.77 |

Changing a specific value is noticed most often. Negations, entity swaps and reversed
causes keep most of the sentence's wording, and are usually scored as consistent: these
are the contradictions most likely to slip through.

This is exploratory and HHEM-only, and the groups are small (7–111). Present it as a
pattern, not a ranking.

---

## Conclusion 5: Conflict awareness costs accuracy

![AUROC](figures/fig7_auroc_tradeoff.png)

AUROC on original evidence (95% CI from a source-level bootstrap):

| run | AUROC | 95% CI |
|---|---|---|
| DeBERTa-NLI, full score | 0.717 | [0.653, 0.776] |
| DeBERTa-NLI, support term only | 0.783 | [0.729, 0.833] |
| HHEM (S1) | 0.850 | [0.802, 0.896] |
| HHEM (S2) | 0.883 | [0.840, 0.920] |
| MiniCheck (S2) | 0.859 | [0.812, 0.904] |

Paired differences (exploratory, same 300 answers):

| comparison | ΔAUROC | 95% CI |
|---|---|---|
| DeBERTa full − HHEM S1 | −0.133 | [−0.198, −0.072] |
| DeBERTa full − MiniCheck | −0.142 | [−0.207, −0.080] |
| DeBERTa full − HHEM S2 | −0.165 | [−0.227, −0.110] |
| DeBERTa support-only − HHEM S1 (same S1 setup) | −0.068 | [−0.121, −0.015] |

**The trade-off.**

1. **DeBERTa catches contradictions but ranks answers worst.** It is the only detector that
   catches contradictions (56/87, Conclusion 2), and it ranks ordinary answers worst, about
   0.13–0.17 AUROC behind the others.
2. **Removing its contradiction term helps accuracy but loses the conflict signal.** Its
   AUROC rises from 0.717 to 0.783. The contradiction term is also what fires on conflicts:
   its mean rises +0.347 under contradicting evidence vs +0.026 under the control
   (`reports/deberta_test.md`). So the term that makes DeBERTa conflict-aware also produces
   many of its false alarms on ordinary evidence (FPR 0.42).
3. **Even support-only, DeBERTa trails HHEM run under the same S1 setup** (0.783 vs 0.850).
   For HHEM, S1 vs S2 is worth about 0.03 AUROC (0.850 → 0.883), so scoring passages one at
   a time explains only part of DeBERTa's gap. Most of it is the model: a general-purpose
   NLI model trained on short sentence pairs, against models trained to check whether a
   claim is supported by its evidence.

Say "observed in this study," not "intrinsic." It is one NLI model, and its S1-only setup
(forced by the 512-token limit) is a partial confound.

---

## Takeaway (poster line)

> **Support-only detectors handle irrelevant passages well only because they are blind to
> contradicting ones, and the same property explains both. Catching conflicting sources in
> RAG needs a dedicated contradiction check alongside a strong support scorer, because
> neither does both jobs.**

---

## Caveats to print in small type

- **Contradictions are explicit and targeted.** Each passage was written to conflict with
  one identified claim. Real retrieval conflicts are often partial or spread across
  passages.
- **Labels for changed evidence come from rules, not human annotation.** Contradictory
  answers are all positive by rule; irrelevant conditions inherit the original label.
- **Prevalence is artificially 50% hallucinated** (the natural RAGTruth rate is 20–30%).
  F1 and precision depend on it; AUROC does not.
- **H2 eligible sets differ by detector** (87 / 118 / 115 / 119), because eligibility
  depends on each detector's own decisions on original evidence.
- **Three detectors, no non-neural baseline.** TF-IDF was dropped.
- **Exploratory material** (Conclusions 2b–5 beyond the H2 rates) was chosen after the
  test results and is not corrected for multiple comparisons. The DeBERTa AUROC gaps are
  large enough that this doesn't matter; finer differences (HHEM S1 vs S2, HHEM vs
  MiniCheck) should not be ranked.

## Files

| file | what |
|---|---|
| `figures/fig0_design.png` | experimental design (copy of `reports/figures/design.png`) |
| `figures/fig1_h1_irrelevant.png` | H1 ΔF1 forest plot |
| `figures/fig2_h2_contradiction.png` | H2 catch vs control |
| `figures/fig3_flag_counts.png` | flagged answers per condition |
| `figures/fig4_hhem_pair_scores.png` | HHEM pair-level P(consistent) distributions |
| `figures/fig5_by_type.png` | HHEM catch rate by contradiction type |
| `figures/fig6_hhem_s2_delta.png` | HHEM S2 change in targeted-sentence risk |
| `figures/fig7_auroc_tradeoff.png` | AUROC with CIs, incl. support-only DeBERTa |
| `make_figures.py` | regenerates all figures and `numbers.json` |
| `numbers.json` | every number above, machine-readable |
| `find_examples.py` | lists test cases where a contradicting passage outscores every real passage |
