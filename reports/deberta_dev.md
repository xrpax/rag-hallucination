# DeBERTa-v3 NLI on the dev set: first results

**Member A · 2026-12-01 · dev only; the test split has not been touched**

Produced by `src/run_deberta.py` → `src/tune_deberta.py` → `src/evaluate_deberta.py`.
Every number here is in `outputs/deberta/dev_results.json` and `outputs/deberta/frozen.json`.

```bash
bash scripts/run_deberta_pipeline.sh     # reproduces everything below
```

---

## 1. Setup, frozen before any dev result was looked at

| | |
|---|---|
| Model | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli`, revision `b3546ea6`, MIT |
| Device | Apple GPU (MPS), fp32, batch 16 |
| Premise / hypothesis | one official evidence passage / one answer sentence |
| Sentences, chunks | shared `src/detector_inputs.py` (`rule-v1`, `passage-v1`) |
| Scoring | `E` = max entailment over passages, `C` = max contradiction over passages, sentence risk = `max(1 − E, C)`, answer risk = max over sentences |
| Tuning set | RAGTruth QA official **train**, original evidence, every source appearing in dev excluded: **3,776 responses, 31.9% hallucinated** — verified identical to MiniCheck's tuning set |
| Threshold | **τ = 0.9762** (bootstrap 5–95%: 0.9574–0.9931), chosen to maximise tuning balanced accuracy |
| Ground truth | RAGTruth official labels (see limitation in §5) |

Label indices were resolved by name and verified empirically (9/9 probes including negation
traps). **No pair was truncated** in either run — 0 of 85,368 tuning pairs and 0 of 17,358
dev pairs reached the 512-token limit.

Threshold transfer looks sound: tuning AUROC 0.698 against dev-original 0.709.

---

## 2. Per condition, against the official labels

Dev is 50% hallucinated by construction, so precision and F1 depend on that prevalence;
AUROC and balanced accuracy do not. CIs are a bootstrap over **sources**, because six model
responses share each question.

| condition | n | pos | AUROC (95% CI) | BAcc (95% CI) | F1 | recall | FPR |
|---|---|---|---|---|---|---|---|
| original | 200 | 100 | 0.709 (0.639–0.777) | 0.670 (0.605–0.735) | 0.705 | 0.790 | 0.450 |
| irrelevant_random | 200 | 100 | 0.658 (0.587–0.731) | 0.635 (0.565–0.699) | 0.651 | 0.680 | 0.410 |
| irrelevant_topical | 200 | 100 | 0.686 | 0.645 | 0.687 | 0.780 | 0.490 |
| contradictory | 200 | **200** | — | — | — | **0.875** | — |

`contradictory` is **all-positive by the proposal's grounding rule** ("only entirely
supported answers *without conflicting evidence* are fully grounded"), so it has a single
class and AUROC, balanced accuracy, F1, precision and FPR are **undefined** there. Its
number is the **flag rate: 175 of 200 answers, 0.875.** See the correction note in §5.

Risk decomposed into the two halves of `max(1 − E, C)`:

| condition | mean answer risk | support component | conflict component |
|---|---|---|---|
| original | 0.831 | 0.053 | 0.622 |
| irrelevant_random | 0.820 | 0.049 | 0.646 |
| contradictory | **0.963** | 0.037 | **0.925** |

---

## 3. H1 — supported, but not in the direction one would guess

The pre-registered contrast is ΔF1 against original, with δ = 0.05.

| condition | F1 | ΔF1 | 95% CI | McNemar | verdict |
|---|---|---|---|---|---|
| irrelevant_random | 0.705 → 0.651 | **−0.055** | (−0.099, −0.016) | 0.0001 | **supported** under the plan's *standard* wording |
| irrelevant_topical | 0.705 → 0.687 | −0.018 | (−0.056, +0.021) | 0.607 | **inconclusive** |

### The two irrelevant levels diverge, and the harder one hurts less

This is the most unexpected result on dev. `irrelevant_topical` inserts a passage on the
same topic that does not answer the question — the more realistic retrieval failure — and
it moves the detector **less** than a random off-topic passage.

| | flips up | flips down | mean Δrisk |
|---|---|---|---|
| irrelevant_random | **0** | **15** | −0.012 |
| irrelevant_topical | 9 | 6 | +0.019 |

The mechanism is visible in the direction. A random passage has nothing to contradict, so
it can only raise max-entailment: risk drifts down for everyone, uniformly, and answers
slip back under the threshold. A topical passage raises entailment for some sentences and
contradiction for others, so the two effects partly cancel and the net movement is noise.

Random is therefore not the "easy" condition — it is the one whose effect is
**one-directional**, which is why it reaches significance while topical does not. A single
undifferentiated "irrelevant" condition would have hidden this entirely.

Under the *strict* wording (the whole CI below −δ) it is **inconclusive**, because the CI's
upper end is −0.016. `docs/analysis_plan.md` §3 leaves that choice open. **It must now be
settled on principle, not on which wording gives the nicer answer, because dev has been
seen.** Supporting evidence: ΔAUROC −0.052 (CI −0.092 to −0.016), McNemar p = 0.0001.

### What actually happens

| | false alarms on grounded | induced misses on ungrounded | flips up | flips down |
|---|---|---|---|---|
| irrelevant_random | **0 / 55 (0.000)** | **11 / 79 (0.139)** | 0 | 15 |

Irrelevant evidence produced **not a single false alarm**. The entire harm is in the other
direction: hallucinations that were caught on original evidence are **missed** once an
unrelated passage is added.

That follows from the scoring rule. `E` is a maximum over passages, so an added passage can
only raise support, never lower it — mean support risk moves −0.004. Answer risk drifts
down, crosses back under the threshold, and the detector becomes **more permissive**.

> Irrelevant retrieved evidence does not make this detector paranoid. It makes it lenient.

---

## 4. H2 — supported decisively

The contrast is the flip rate on originally grounded answers the detector passed on
original evidence, contradictory against the matched irrelevant control (same insert slots,
same length band — B and C used identical insert positions, so the only difference is what
the passage says).

| condition | 0 → 1 flip rate on grounded answers |
|---|---|
| **contradictory** | **42 / 55 = 0.764** (13 missed conflicts) |
| irrelevant_random (control) | 0 / 55 = 0.000 |

A grounded answer flipping to "flagged" means opposite things in the two conditions: under
`irrelevant` the answer is still grounded, so a flip is a **false alarm**; under
`contradictory` it is no longer grounded, so a flip is the **correct call** and staying
unflagged is a **missed conflict**.

**Δflip = +0.764** against δ = 0.05. Overall 54 flips up against 3 down, McNemar
p < 0.0001.

The mechanism is exactly the one the design predicted:

| change under contradictory | |
|---|---|
| support component | **−0.016** |
| conflict component | **+0.302** |

Support barely moves; the contradiction channel carries the entire effect. This is the
separation of *aggregation* limits from *detector* limits that the TA asked for in feedback
point 1 — shown, not argued. Under the same aggregation, support-only detectors cannot
produce this, because adding a passage can never lower a maximum over support scores.

---

## 5. Three things that must be said plainly

**Correction (2026-12-02): the contradictory condition was first reported under the wrong
labels.** An earlier version of this report gave AUROC 0.528, F1 0.640 and FPR 0.870 for
`contradictory`, computed by carrying each answer's original annotation over unchanged.
That was wrong. Under the proposal's own rule an answer whose evidence now contradicts it is
not fully grounded, so the condition is all-positive and those three numbers are undefined
rather than merely hard to interpret. **They are withdrawn.** The condition's number is the
flag rate, 0.875.

What the error did and did not touch: **H1 is unaffected** (both readings agree on
`irrelevant`), and **H2 is unaffected** — paired transitions are defined by the *original*
label, which both readings share. Re-evaluated under the correct policy, H2 is numerically
identical. This is TA feedback point 2 in practice: a condition with one class cannot be
judged by metrics that need two.

**DeBERTa is the weaker detector in absolute terms.** AUROC 0.709 on original against
MiniCheck's 0.831, on the same 200 answers with the same labels. Its contribution to this
study is not accuracy; it is being the only detector that can register conflict at all.

Three reasons, and the first is a confound we should not paper over:

1. **MiniCheck sees the question; DeBERTa does not.** B tuned over `evidence` versus
   `question_evidence` and `question_evidence` won. DeBERTa's premise is the passage alone,
   per `configs/detectors.yaml`. So part of this gap is an input difference, not a model
   difference. Testing it means re-scoring and re-tuning (~2 h) and would deviate from the
   shared setup, so it is flagged rather than fixed — but the comparison should not be
   reported as a clean model-quality result.
2. **NLI entailment is not grounding.** The model was trained to judge whether a premise
   *logically entails* a hypothesis. A claim can be well grounded — a paraphrase, a
   reasonable inference — without being strictly entailed, and the model calls those
   *neutral*, which our formula turns into high risk. FPR 0.45 on original is that effect.
3. **It only ever sees one passage at a time**, forced by the 512-token limit. A claim
   supported by combining passages 1 and 3 looks unsupported against each alone. MiniCheck
   reads all passages as one document.

Reasons 2 and 3 are the same properties that make the contradiction signal sharp and
localised. The trade-off looks intrinsic rather than an implementation flaw.

**Scores saturate.** 114 of 200 dev answers (57%) sit above 0.99 risk on original evidence,
and 52% of the tuning set does too. Answer risk is a maximum over ~8 sentences, so one
unsupported sentence pins the answer near the ceiling. This is why τ is 0.976 and why only
86 answers were even eligible to flip upward — of which 54 did.

---

## 6. Checks

| check | result |
|---|---|
| every dev answer scored, all conditions | 200 / 200 / 200 |
| sentence count identical across conditions (answer held fixed) | 0 mismatches |
| chunks per condition | original 3, perturbed 4 |
| both label classes present in every condition | 100 / 100 each |
| pairs truncated | **0** of 17,358 dev, 0 of 85,368 tuning |
| threshold chosen without dev | yes — `tune_deberta.py` reads only tuning scores |
| GPU vs CPU agreement | see below |

### GPU versus CPU

All scoring ran on the Apple GPU. MPS and CPU do the same arithmetic in a different order,
so a 60-answer sample (1,760 pairs) was re-scored on CPU and compared:

| | |
|---|---|
| maximum difference, entailment probability | 8.5e-03 |
| maximum difference, contradiction probability | 8.8e-03 |
| per-pair predicted labels changed | **0 / 1760** |
| maximum difference, answer risk | 1.5e-03 |
| **answer-level predictions changed at τ = 0.9762** | **0 / 60** |

The probabilities differ in the third decimal, as expected, but **no decision changed** —
not one of 1,760 per-pair labels and not one of 60 answer-level predictions. This is the
check promised when MPS was chosen over CPU. Raw numbers in `outputs/deberta/cpu_check.json`.

---

## 7. What this does not cover

- **The test split has not been touched.** It stays untouched until the analysis plan is
  finalised and committed, which is the pre-registration timestamp.
- **S2 (joint evidence) is not run for DeBERTa**, by design: the whole evidence string
  exceeds 512 tokens on 27–38% of pairs, and unevenly by condition, which would contaminate
  the comparison. Measured in `reports/deberta_setup.md` §3.
- **The optional conflict-aware aggregation** for support-only detectors is not implemented.
  Raw per-pair entailment and contradiction probabilities are saved, so it can be computed
  offline without re-running the model.
- **Human grounding labels do not exist.** All results use RAGTruth's official labels.
