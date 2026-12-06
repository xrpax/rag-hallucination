# DeBERTa-v3 NLI: test results

**Member A · 2026-12-04 · draft of the DeBERTa section for the final report**

Numbers from `outputs/deberta/test_results.json` and `outputs/deberta/hypotheses_test.json`.
Verdicts from the shared `src/hypothesis_tests.py`. Reproduce with
`bash scripts/run_deberta_pipeline.sh --split test`.

---

## 1. Why this detector is in the study

The other two detectors answer one question: *does the evidence support this sentence?* They
score support and nothing else. DeBERTa-v3 is a natural-language-inference model, so for each
(passage, sentence) pair it returns three probabilities — entailment, neutral, and
**contradiction** — and the proposal's scoring rule uses two of them:

```
E = max over passages of P(entailment)
C = max over passages of P(contradiction)
sentence risk = max(1 − E, C)
answer risk   = max over sentences
```

The `C` term is the difference that matters. For a support-only detector, adding a passage
can only raise the maximum support, so risk can never go up; a contradicting passage is
invisible by construction. `C` is also a maximum over passages, but over *contradiction*, so
an inserted conflict can raise it. DeBERTa was therefore the only detector in this study that
could register added conflict at all — which is what made it the test of H2.

## 2. Setup, frozen before any result was seen

| | |
|---|---|
| Model | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, revision `b3546ea6`, MIT |
| Device | Apple GPU (MPS), fp32, batch 16 |
| Premise / hypothesis | one official evidence passage / one answer sentence |
| Sentences and passages | shared `src/detector_inputs.py` (`rule-v1`, `passage-v1`) |
| Setting | S1 only — see §5 |
| Tuning set | 3,776 RAGTruth QA train responses, every dev question excluded |
| Threshold | **risk ≥ 0.9762**, maximising tuning balanced accuracy |
| Ground truth | RAGTruth official labels; `contradictory` all-positive by policy |

Two things were verified before any scoring, because both fail silently:

**Label order.** NLI checkpoints disagree on which output index means entailment and which
contradiction, and this formula reads both — a swap would produce confident, plausible,
inverted scores. The model card's claim was tested against nine pairs with undisputed
answers, including two negation traps where the wording barely changes and only the meaning
flips: 9/9 correct. The runner resolves indices by name, never by position.

**Truncation.** DeBERTa-v3 caps a pair at 512 tokens and the proposal forbids silent
truncation. Measured with the real tokenizer: **0 of 33,000 test pairs** and 0 of 85,368
tuning pairs reach the limit.

Threshold transfer held: tuning AUROC 0.698 against test-original 0.717.

## 3. Results

300 answers × 4 conditions = 1,200 records, 33,000 sentence×passage pairs, 0 truncated.

| condition | n | positives | AUROC | BAcc | F1 | recall | FPR | flagged |
|---|---|---|---|---|---|---|---|---|
| original | 300 | 150 | 0.717 | 0.650 | 0.673 | 0.720 | 0.420 | 171 (57.0%) |
| irrelevant_random | 300 | 150 | 0.684 | 0.640 | 0.652 | 0.673 | 0.393 | 160 (53.3%) |
| irrelevant_topical | 300 | 150 | 0.693 | 0.650 | 0.677 | 0.733 | 0.433 | 175 (58.3%) |
| contradictory | 300 | **300** | — | — | — | 0.847 | — | **254 (84.7%)** |

`contradictory` is single-class by policy, so the metrics that need a negative class are
undefined and are not reported.

### H1 — not supported

| level | ΔF1 | 95% CI | Holm p | verdict | strict |
|---|---|---|---|---|---|
| irrelevant_random | **−0.021** | (−0.055, +0.008) | 0.334 | **inconclusive** | inconclusive |
| irrelevant_topical | +0.004 | (−0.017, +0.028) | 0.772 | **refuted** | refuted |

**This did not replicate from dev.** On dev, `irrelevant_random` gave ΔF1 −0.055 and counted
as supported; on test the effect is less than half that and the interval crosses zero. Both
readings now agree on inconclusive. Reporting the dev result would have claimed an effect
that the held-out split does not show — which is what the held-out split is for.

The direction of the paired flips is still informative: **6 up against 17 down**. Adding an
unrelated passage makes this detector slightly *more permissive*, not more alarmed, because
`E` is a maximum and an extra passage can only raise it. The effect is real in direction but
too small to matter at δ = 0.05.

### H2 — supported

On the 87 originally-grounded answers the detector passed on original evidence:

| | caught / flagged | rate |
|---|---|---|
| **contradictory** | **56 / 87** | **0.644** |
| irrelevant_random (matched control) | 3 / 87 | 0.034 |

**Δflip = +0.609, 95% CI (+0.494, +0.721), p = 0.0002 → supported.** Overall 84 flips up
against 1 down.

The control is what makes this interpretable: same insertion slot, same length band, same
number of passages. The only difference is what the passage says, so the detector is
responding to content rather than to perturbation.

### Where the movement happens

| mean change vs original | support component (1 − E) | conflict component (C) |
|---|---|---|
| contradictory | −0.012 | **+0.347** |
| irrelevant_random | −0.006 | +0.026 |

Support barely moves; the contradiction channel carries the entire effect. This is the
separation of *aggregation* limits from *model* limits that the TA's first feedback point
asked for, shown rather than asserted.

## 4. Honest comparison with the other two

DeBERTa is the **weakest** of the three at the ordinary task: test-original F1 0.673 against
MiniCheck's 0.769 and HHEM S2's 0.814. Three reasons, and the first is a confound:

1. **Input differs.** MiniCheck sees all passages as one document; DeBERTa sees one passage
   at a time, forced by the 512-token limit. A claim supported by combining passages 1 and 3
   looks unsupported against each alone.
2. **NLI entailment is not grounding.** The model judges whether a premise *logically
   entails* a hypothesis. A claim can be well grounded — a paraphrase, a reasonable
   inference — without being strictly entailed; the model calls those *neutral*, which this
   formula turns into high risk. FPR 0.420 on original is that effect.
3. **Scores saturate.** 155 of 300 test answers (52%) sit above 0.99 risk on original
   evidence, because answer risk is a maximum over roughly eight sentences. This is why τ is
   0.976 and why only 87 answers were eligible to flip upward at all.

Reasons 2 and 3 are the same properties that make the contradiction signal sharp. The
trade-off looks intrinsic: the detector best at noticing conflict is the worst at ordinary
grounding, and vice versa.

## 5. Why S1 only

The whole evidence string exceeds 512 tokens on 27–38% of pairs, and **unevenly by
condition** — 2% in `original` against 27–33% in the perturbed conditions, a 31-point
spread. Inserted passages come last, so a joint-evidence premise would truncate away exactly
the material under study, and more often in the conditions being compared. The comparison
would then partly measure which condition got truncated. Measured in
`reports/deberta_setup.md` §3.

HHEM runs both settings and detects conflict in neither, which is what shows that the
setting does not explain the differences between detectors.

## 6. Checks

| | |
|---|---|
| every answer scored, all conditions | 300 / 300 / 300 / 300 |
| sentence count identical across conditions | 0 mismatches |
| passages per condition | 3 original, 4 perturbed |
| pairs truncated | **0 of 33,000** |
| threshold chosen without dev or test | yes — tuning scores only |
| headline numbers recomputed from the committed CSV | all match |
| `answer_risk` re-derived from raw pair scores | **1,200 / 1,200** |
| GPU vs CPU on a 60-answer sample | max difference 0.0068, **0 predicted labels changed** |

## 7. Limitations specific to this detector

- **The H1 dev-to-test change must be reported**, not smoothed over. Dev said supported;
  test says inconclusive; test is the confirmatory result.
- **Saturation limits headroom.** With 52% of answers already at the ceiling on original
  evidence, only 87 of 300 were eligible for an upward flip. The H2 rate is measured on that
  subset.
- **The contradictions are explicit and targeted.** Each was written to conflict with one
  identified claim. Real retrieval conflicts are often partial or spread across passages, so
  64.4% should be read as an upper bound.
- **The 0.673-vs-0.769 gap is not a clean model comparison**, for the input reason in §4.

Study-wide disclosures are in `reports/disclosures_and_limitations.md`.
