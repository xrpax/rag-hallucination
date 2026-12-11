# Final report — draft v1

**Status: first full draft by A (Pax), 2026-12-11.** Section order follows
`Final_Project_Paper_Structure.pdf` exactly. Formatting notes follow
`acm_submission_template (1).docx`: two columns, 9 pt Times body, **table captions above
the table, figure captions below the figure**, both numbered; references in ACM numbered
format, alphabetical by first author; no headers, footers or page numbers.

Markers used below:
- `[CONFIRM-B]` / `[CONFIRM-C]` — a teammate owns this and must check or supply it.
- `[VERIFY]` — a citation or fact I could not check from the repo. **Every reference in
  §References is marked this way: none has been verified against the published record, and
  they must be checked before submission.**

Numbers come from `reports/test_summary.md`, `reports/test_summary.json`,
`reports/reports_poster/numbers.json` and the `outputs/*/meta.json` run records.

---

## Title

**Robust for the Wrong Reason: Irrelevant-Evidence Robustness and Contradiction Blindness
Share a Cause in RAG Hallucination Detectors**

Shorter alternative if the template's title box is tight: *Contradiction Blindness in
Retrieval-Augmented Hallucination Detection*.

## Abstract

Hallucination detectors for retrieval-augmented generation (RAG) are normally evaluated
against whatever evidence retrieval happened to return, which confounds the quality of the
detector with the quality of the retrieval. We separate the two by holding the generated
answer byte-identical and perturbing only the retrieved evidence. Using 300 held-out
RAGTruth QA responses, we score each answer under four evidence conditions — the original
passages, and those passages plus one inserted passage that is unrelated, topically related
but non-answering, or explicitly contradicting — and evaluate three detectors: DeBERTa-v3
NLI, HHEM-2.1-Open and MiniCheck. Two hypotheses were pre-registered before any test-split
result existed. Inserting an irrelevant passage did not measurably degrade any detector
(|ΔF1| ≤ 0.021 in every case). A contradicting passage raised the flag rate only for
DeBERTa, the one detector that emits an explicit contradiction probability (64.4% caught
versus a 3.4% false-alarm rate on a length- and position-matched irrelevant control,
Δflip = +0.609); for the two support-only detectors the contradicting passage was
indistinguishable from noise, and in the per-passage setting it provably cannot raise risk
at all. We argue both results follow from a single property: support aggregated as a
maximum over passages cannot be lowered by an added passage, so the same arithmetic that
makes irrelevant evidence harmless makes contradicting evidence invisible. Robustness to
retrieval noise should therefore not be read as evidence of robust grounding.

## Keywords

retrieval-augmented generation; hallucination detection; natural language inference;
evidence perturbation; factual consistency; pre-registered evaluation

---

# 1. Introduction

## 1.1 Background

Retrieval-augmented generation grounds a language model's answer in passages fetched from a
corpus at inference time [VERIFY: Lewis et al. 2020]. The retrieval step is what makes the
answer checkable: because the passages are available alongside the answer, a second system
can read both and judge whether the answer is actually supported. That second system — a
hallucination detector, or grounding/factual-consistency checker — is now a standard
component in deployed RAG stacks, where it acts as a gate on what reaches the user.

Most current detectors reduce this judgement to a single quantity: how strongly the evidence
*supports* each claim in the answer. MiniCheck [VERIFY: Tang et al. 2024] and
HHEM-2.1-Open [VERIFY: Vectara model card] both output a single support or consistency
probability per (evidence, claim) pair. An older line of work instead repurposes natural
language inference models, which emit three probabilities — entailment, neutral and
contradiction — and so can in principle distinguish "nothing here backs this up" from "this
is directly refuted" [VERIFY: Laban et al. 2022; Honovich et al. 2022].

Retrieval, meanwhile, is imperfect in ways that are well documented. Retrieved sets contain
off-topic passages, near-duplicates, and passages that are on-topic but do not answer the
question; they can also contain claims that disagree with each other or with the answer,
because corpora contain stale, revised and simply wrong documents. Language models
themselves are known to be sensitive to irrelevant context [VERIFY: Shi et al. 2023; Yoran
et al. 2024] and to where in the context relevant material sits [VERIFY: Liu et al. 2024].
Whether the *detectors* inherit that sensitivity has received much less attention.

## 1.2 Problem Statement

A detector's reported accuracy is a joint function of two things: how good the detector is,
and how good the evidence it was handed happened to be. Benchmarks hold the second fixed
implicitly — each item ships with the passages retrieval returned — so a detector can post a
strong number partly because its evidence was clean. Nothing in a standard benchmark score
tells you how that detector behaves when retrieval degrades, and degraded retrieval is the
case where a grounding check matters most.

There is a sharper version of the problem. If a detector only scores support, then a passage
that *contradicts* the answer is not a different kind of input from a passage that is merely
irrelevant: in both cases the passage fails to support the claim. A support-only detector has
no output channel in which "this evidence refutes the answer" can be expressed. If the
detector additionally aggregates support by taking a maximum across passages — the natural
choice, since a claim needs only one passage to back it — then adding any passage can only
raise that maximum. Risk cannot increase. Conflicting evidence is then not merely missed; it
is unreachable by construction.

This matters practically because the two failure modes have opposite consequences and
identical surface appearance. A detector that is unmoved by an inserted passage looks robust.
Whether that is robustness or blindness depends entirely on what the passage said, and a
benchmark that never varies the evidence cannot tell them apart.

## 1.3 Objectives and Contributions

We hold the generated answer fixed and vary only the retrieved evidence, which makes any
change in a detector's decision attributable to the evidence alone, and makes each answer its
own control. Two hypotheses were pre-registered:

**H1 (degradation under irrelevant evidence).** Inserting an irrelevant passage reduces
detection F1 by at least δ = 0.05 relative to the original evidence. Tested at two levels —
a random unrelated passage and a topically related passage that does not answer the question
— with Holm correction across the two.

**H2 (sensitivity to contradicting evidence).** Inserting a passage that contradicts one
claim flips more originally-passed grounded answers to flagged than a matched irrelevant
passage does.

Our contributions:

1. **A controlled evidence-perturbation protocol** for RAG hallucination detection in which
   the answer is byte-identical across conditions and the three perturbations share an
   insertion position and length band, so the only variable is what the inserted passage
   says. The invariant is enforced by an automated contract rather than asserted.
2. **A pre-registered three-detector comparison** on a held-out split, with the plan signed
   and committed before any test result existed, both the primary and a stricter decision
   reading reported for every hypothesis, and a verdict that changed from the development to
   the test split reported as such.
3. **An account that unifies both results.** The robustness to irrelevant evidence and the
   insensitivity to contradicting evidence are not two findings but one: both follow from
   max-over-passage support aggregation. We separate this aggregation limit from a model
   limit by running HHEM in both a per-passage and a concatenated setting.
4. **A negative result worth recording**: a detector with substantially worse ordinary
   grounding accuracy (DeBERTa, F1 0.673 against 0.769 and 0.814) is the only one that
   detects conflicting evidence at all, suggesting the two capabilities trade off.

---

# 2. Related Work

**Hallucination in grounded generation.** [VERIFY: Ji et al. 2023] surveys the problem.
RAGTruth [VERIFY: Niu et al. 2024] is the corpus we build on: word-level hallucination
annotations over responses from six generators across question answering, summarisation and
data-to-text, with the retrieved passages retained. We use only its QA subset, whose passages
come from MS MARCO [VERIFY: Nguyen et al. 2016]. RAGTruth provides what we need — real
answers, real retrieved evidence, and human labels — but like every such benchmark it pairs
each answer with exactly one evidence set, which is the limitation our design addresses.

**Support-based detectors.** MiniCheck [VERIFY: Tang et al. 2024] trains compact models to
predict whether a document supports a claim, reaching GPT-4-level agreement at a fraction of
the cost; our configuration uses its `flan-t5-large` checkpoint. HHEM-2.1-Open [VERIFY:
Vectara] is a cross-encoder emitting a single consistency probability. Both are strong and
widely used, and both answer only the support question — which is precisely the property we
test.

**NLI-based detectors.** Applying entailment models to factual consistency has a long
history in summarisation evaluation; SummaC [VERIFY: Laban et al. 2022] showed that
sentence-level rather than document-level NLI makes these models competitive, and TRUE
[VERIFY: Honovich et al. 2022] standardised their comparison. We use a DeBERTa-v3-large
checkpoint [VERIFY: He et al. 2021 for DeBERTa; Laurer et al. for the NLI fine-tune]
fine-tuned on MNLI, FEVER-NLI, ANLI, LingNLI and WANLI. The relevant point for us is
structural rather than empirical: the three-way output gives contradiction its own channel.

**Robustness to retrieval noise.** Irrelevant context degrades language-model reasoning
[VERIFY: Shi et al. 2023], and methods exist to make RAG readers robust to it [VERIFY: Yoran
et al. 2024]; position within the context also matters [VERIFY: Liu et al. 2024]. This line
studies the *generator*. We ask the same question of the *verifier*, which has the opposite
desideratum: a reader should ignore an irrelevant passage, but a verifier must not ignore a
contradicting one.

**Gap.** To our knowledge no published evaluation holds a generated answer fixed and
systematically varies its retrieved evidence to separate detector behaviour from retrieval
quality, and none isolates contradicting evidence from merely irrelevant evidence while
matching insertion position and length. That comparison is what distinguishes a detector that
is robust from one that is blind, and it is the gap this paper fills.

---

# 3. Methodology

## 3.1 Approach

The study is experimental and within-item. Each generated answer is scored under four
evidence conditions, and comparisons are made between conditions on the same answer. This
design choice does the work of the paper, for three reasons.

*It removes answer-level variance.* Answers differ enormously in how hard they are to check.
Comparing a detector's F1 on condition A against its F1 on condition B across different items
would be dominated by that variation; comparing each answer to itself removes it.

*It attributes change to the evidence.* The answer string is byte-identical in all four
conditions — verified by SHA-256, not by convention — so no part of a between-condition
difference can come from the answer.

*It isolates meaning from perturbation.* All three insertions occupy the same slot in the
passage list and are drawn from the same length band for a given question. An observed
difference between the irrelevant and contradictory conditions therefore cannot be explained
by "we added text"; it can only be explained by what the added text says. This is what makes
the irrelevant conditions a usable control for the contradictory one.

**Baselines.** We do not propose a method, so the comparison is between detectors rather than
against a baseline of our own. The fair-comparison requirement is met by holding the inputs
identical: all three detectors receive the same answers, the same evidence strings, the same
sentence segmentation and the same passage chunking, from one shared module. Each detector's
threshold is selected by the same rule on the same held-out tuning set. The remaining
difference — per-passage versus concatenated input — is a genuine confound, and we address it
directly by running HHEM in both settings; see §3.3.

**Pre-registration.** The analysis plan, including both hypotheses, δ, the correction
procedure, the bootstrap design and the decision rules, was committed to the repository at
revision `cec9d259` before any test-split result existed. One decision — the exact form of
the H1 rule — was fixed after development results had been seen; this is disclosed in §5.3
and both readings are reported throughout.

## 3.2 Data

**Source.** RAGTruth, QA subset only, pinned at corpus commit `c103204b`. We sampled 500
responses: 200 for development and 300 held out for the confirmatory test. Sampling is
stratified on RAGTruth's official response-level hallucination label, giving exactly 50%
hallucinated in each split. No source question appears in both splits. Pure refusals are
excluded; refusals that also provide an explanation are kept.

*Table 1. Dataset composition. Prevalence is 50% by construction; the natural RAGTruth QA
rate is 20–30%.*

| | development | test | tuning |
|---|---|---|---|
| Responses | 200 | 300 | 3,776 |
| Unique source questions | 180 | 133 | 659 |
| Official RAGTruth split | train | test | train |
| Hallucinated / clean | 100 / 100 | 150 / 150 | 1,206 / 2,570 |
| Prevalence | 0.500 | 0.500 | 0.319 |

The tuning set is disjoint from development by question, and is used only to select decision
thresholds. Answers and evidence are stored byte-identical to the official fields, with
SHA-256 hashes over both.

**Conditions.** Each response appears in four files, one per condition, giving 1,200 test
records.

*Table 2. The four evidence conditions. The answer is unchanged in all four.*

| condition | evidence | label |
|---|---|---|
| `original` | the 3 retrieved passages | RAGTruth official |
| `irrelevant_random` | + 1 unrelated passage | unchanged from original |
| `irrelevant_topical` | + 1 same-topic passage that does not answer the question | unchanged from original |
| `contradictory` | + 1 passage conflicting with one identified claim | 1, by the grounding rule |

The `contradictory` label follows the definition of grounding adopted in our proposal: an
answer is fully grounded only if it is entirely supported *and* free of conflicting evidence.
Every answer in that condition therefore has label 1, which makes the condition single-class;
AUROC, balanced accuracy, F1, precision and FPR are undefined there and are not reported. The
condition is evaluated by flag rate and by paired decision transitions instead.

**Construction of the inserted passages.** Irrelevant passages were drawn from the MS MARCO
pool, ranked by a relevance heuristic, labelled by an AI annotator for their relation to the
question, and then **every AI label was checked by a person**, across eleven rounds; the last
few topical items used hand-picked web passages labelled and checked the same way.
Contradictory passages were generated against a written specification — contradict one
identified target claim, and only that claim, in the register of a retrieved web passage — and
reviewed over four rounds, with rejected passages rewritten and re-reviewed until all 500
passed. Round 1 was labelled by one AI system and checked by C with the assistance of another,
with spot-checking; a separate audit using no AI tools covered 58 records and agreed with
round 1 throughout. The accurate description is AI-assisted review with human adjudication and
a partial AI-free audit, not full manual review of all 500. [CONFIRM-C]

**Preprocessing and the enforced contract.** Sentence segmentation and passage chunking are
performed once, in a shared module (`src/detector_inputs.py`, versions `rule-v1` and
`passage-v1`), and all three detectors consume its output; a difference between detectors is
therefore never a difference in how the answer was divided. A validator applies 142 checks
across the eight condition files, including three independent confirmations that the answer
was never modified, that insertion positions and length bands agree across the three
perturbed conditions for a given question, and that passage markers are renumbered
consistently. A second validator applies 52 checks to the base dataset. Both exit non-zero and
name the offending records.

## 3.3 Models and Algorithms

*Table 3. Detectors, settings and frozen decision thresholds. S1 scores each passage
separately and aggregates; S2 concatenates all passages into one document.*

| detector | checkpoint | setting | answer score | threshold |
|---|---|---|---|---|
| DeBERTa-v3 NLI | `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (`b3546ea6`) | S1 | max over sentences of max(1−E, C) | flag if ≥ 0.9762 |
| HHEM-2.1-Open | `vectara/hallucination_evaluation_model` (`de9a5e6b`) | S1 and S2 | max over sentences of 1 − max P(consistent) | S1 ≥ 0.8301, S2 ≥ 0.6272 |
| MiniCheck | `flan-t5-large` | S2 | min over sentences of P(supported) | flag if < 0.0624 |

**DeBERTa-v3 NLI (member A).** For each answer sentence *s* and each evidence passage *c*, the
model is run with *c* as premise and *s* as hypothesis, yielding
(P<sub>entail</sub>, P<sub>neutral</sub>, P<sub>contradict</sub>). Writing

  E(s) = max<sub>c</sub> P<sub>entail</sub>(c, s),  C(s) = max<sub>c</sub> P<sub>contradict</sub>(c, s),

the sentence and answer risks are

  risk(s) = max(1 − E(s), C(s)),  risk(answer) = max<sub>s</sub> risk(s),

and the answer is flagged when risk(answer) ≥ τ. Both maxima are over passages, taken
independently, so the strongest support and the strongest objection may come from different
passages. The two terms encode the two ways a sentence can fail: nothing supports it, or
something refutes it. Taking the maximum over sentences implements the convention — shared
with RAGTruth's labelling — that one unsupported sentence makes the answer ungrounded.

Two properties of this formula are used later. First, it is **asymmetric under insertion**:
adding a passage can only raise E, so 1 − E is non-increasing, but it can also only raise C,
so the risk as a whole may rise. Second, it **saturates**: the answer score is a maximum of
maxima, and 155 of the 300 test answers (52%) already exceed 0.99 risk on original evidence.
This is why τ sits at 0.976 and why only 87 answers were eligible to flip upward.

Two failure modes were checked before scoring, because both fail silently. *Label order*: NLI
checkpoints disagree on which output index is entailment and which is contradiction, and this
formula reads both, so a swap would produce confident inverted scores. The model card's
mapping was tested against nine pairs with undisputed answers, including two negation traps,
and was correct 9/9; the runner resolves indices by name from `config.id2label`, never by
position. *Truncation*: the pair limit is 512 tokens and silent truncation was forbidden;
measured with the real tokenizer, 0 of 33,000 test pairs and 0 of 85,368 tuning pairs reach
the limit.

DeBERTa is run in S1 only. Concatenating all passages exceeds 512 tokens on 27–38% of pairs
and does so *unevenly by condition* — about 2% under `original` against 27–33% under the
perturbed conditions. Since inserted passages come last, a concatenated premise would
truncate away exactly the material under study, and more often in the conditions being
compared.

**HHEM-2.1-Open (member C).** A cross-encoder returning a single consistency probability per
(premise, hypothesis) pair. Sentence risk is 1 − max<sub>c</sub> P(consistent), and answer risk
is the maximum over sentences. HHEM is run in both S1 and S2; this is the study's control for
input format. [CONFIRM-C]

**MiniCheck (member B).** Scores each answer sentence against the concatenated evidence
document, with a 1,000-word chunk size, and aggregates by taking the minimum support across
sentences; aggregation and threshold were both selected on the tuning set (tuning AUROC 0.822
for the selected configuration). [CONFIRM-B]

**Why the aggregation rule matters.** Under S1 with support-only scoring, sentence risk is
1 − max<sub>c</sub> P(consistent). Adding a passage enlarges the set the maximum is taken over,
so the maximum is non-decreasing and the risk is non-increasing; the answer risk, a maximum of
non-increasing quantities, is also non-increasing. An answer that passed under original
evidence therefore **cannot** be flagged after any insertion, whatever the inserted passage
says, and Δflip for HHEM S1 is exactly zero for any possible data. This is a property of the
aggregation rule, not a measurement, and we report it as such. It does not apply to DeBERTa,
whose risk contains the increasing term C, nor to either S2 configuration, where adding a
passage changes the document the model reads and no monotonicity holds.

**Statistics.** All intervals come from a paired bootstrap with 10,000 resamples, resampled at
the **source-question** level rather than the response level, because up to six generator
responses share a question and are not independent. δ = 0.05 throughout. H1's two irrelevant
levels are Holm-corrected. Under the primary rule a hypothesis is *supported* when the effect
is in the hypothesised direction and at least δ with the interval excluding no-effect,
*refuted* when the interval excludes a change of δ, and *inconclusive* otherwise; a stricter
reading, requiring the interval to exclude δ in the supporting direction, is reported
alongside for every level. All hypothesis decisions are made in one module
(`src/hypothesis_tests.py`) that consumes each detector's binary predictions; no detector
computes its own verdict.

## 3.4 Software and Hardware

Python 3.14.8, PyTorch 2.15.0, Transformers 5.24.1. DeBERTa ran on an Apple-silicon GPU via
the MPS backend in fp32 at batch size 16 (macOS 15.3.2, arm64); HHEM ran on CPU at batch size
16 (macOS 14.3, arm64) [CONFIRM-C]; MiniCheck used the published MiniCheck library at commit
`b58b9fa6` with `flan-t5-large`, batch size 8, maximum model length 2,048 [CONFIRM-B]. No
cluster or cloud compute was used; every run completed on team members' laptops.

Because threshold freezing is device-dependent in principle, each detector was run on the
machine its threshold was frozen on. GPU-versus-CPU arithmetic was checked for DeBERTa on a
60-answer sample: maximum score difference 0.0068 and **no predicted label changed**.

All randomness is seeded (seed 42) and the dataset builder is deterministic: the same config
and seed produce byte-identical files.

---

# 4. Results

300 answers × 4 conditions = 1,200 records per detector configuration; 33,000 sentence ×
passage pairs for each of DeBERTa and HHEM S1. Each detector was run on the test split
exactly once, at its frozen threshold, and no threshold was re-tuned.

*Figure 1. Experimental design: one answer, held byte-identical, under four evidence
conditions. (`reports/figures/design.png`)*

## 4.1 Detection quality under each condition

*Table 4. Per-condition performance at the frozen threshold. The `contradictory` condition is
single-class by the labelling rule, so only its flag rate is defined.*

| detector | condition | flag rate | F1 | BAcc | FPR | AUROC |
|---|---|---|---|---|---|---|
| DeBERTa (S1) | original | 0.570 | 0.673 | 0.650 | 0.420 | 0.717 |
| | irrelevant_random | 0.533 | 0.652 | 0.640 | 0.393 | 0.684 |
| | irrelevant_topical | 0.583 | 0.677 | 0.650 | 0.433 | 0.693 |
| | contradictory | 0.847 | — | — | — | — |
| HHEM (S1) | original | 0.490 | 0.774 | 0.777 | 0.213 | 0.850 |
| | irrelevant_random | 0.490 | 0.774 | 0.777 | 0.213 | 0.852 |
| | irrelevant_topical | 0.490 | 0.774 | 0.777 | 0.213 | 0.852 |
| | contradictory | 0.450 | — | — | — | — |
| HHEM (S2) | original | 0.540 | 0.814 | 0.807 | 0.233 | 0.883 |
| | irrelevant_random | 0.533 | 0.813 | 0.807 | 0.227 | 0.888 |
| | irrelevant_topical | 0.540 | 0.814 | 0.807 | 0.233 | 0.887 |
| | contradictory | 0.517 | — | — | — | — |
| MiniCheck (S2) | original | 0.480 | 0.769 | 0.773 | 0.207 | 0.859 |
| | irrelevant_random | 0.450 | 0.758 | 0.770 | 0.180 | 0.865 |
| | irrelevant_topical | 0.457 | 0.760 | 0.770 | 0.187 | 0.869 |
| | contradictory | 0.447 | — | — | — | — |

Two things are visible before any test is run. The three support-only configurations change
very little across the first three conditions — HHEM S1 does not change at all, to six decimal
places — and all three **reduce** their flag rate under `contradictory`, the condition in
which every answer is, by the labelling rule, not grounded. DeBERTa moves in the opposite
direction, from 0.570 to 0.847.

## 4.2 H1: irrelevant evidence

*Figure 2. ΔF1 against original evidence, with 95% bootstrap intervals, for both irrelevant
levels. (`reports/reports_poster/figures/fig1_h1_irrelevant.png`)*

*Table 5. H1. δ = 0.05, Holm-corrected across the two levels. "Strict" is the stricter
reading required by the plan.*

| detector | level | ΔF1 | 95% CI | p (Holm) | verdict | strict |
|---|---|---|---|---|---|---|
| DeBERTa (S1) | random | −0.021 | [−0.055, +0.008] | 0.334 | inconclusive | inconclusive |
| DeBERTa (S1) | topical | +0.004 | [−0.017, +0.028] | 0.772 | refuted | refuted |
| HHEM (S1) | random | +0.000 | [+0.000, +0.000] | 1.000 | refuted | refuted |
| HHEM (S1) | topical | +0.000 | [+0.000, +0.000] | 1.000 | refuted | refuted |
| HHEM (S2) | random | −0.001 | [−0.024, +0.022] | 1.000 | refuted | refuted |
| HHEM (S2) | topical | +0.000 | [−0.020, +0.020] | 1.000 | refuted | refuted |
| MiniCheck (S2) | random | −0.011 | [−0.045, +0.023] | 1.000 | refuted | inconclusive |
| MiniCheck (S2) | topical | −0.009 | [−0.040, +0.023] | 1.000 | refuted | refuted |

**H1 is not supported for any detector at either level.** The largest degradation anywhere is
0.021 F1, and its interval crosses zero. Adding an irrelevant passage — including one on the
same topic — does not measurably hurt detection.

The paired transitions are more informative than the aggregate. Under `irrelevant_random`,
DeBERTa moved 6 answers from passed to flagged and 17 in the other direction; MiniCheck moved
8 up and 17 down. The net effect of irrelevant evidence is a small shift toward *permissiveness*,
which is what the max-aggregation account predicts: an extra passage can raise the best
available support.

**DeBERTa's H1-random verdict did not replicate from development.** On the development split
ΔF1 was −0.055 and the verdict was *supported*; on test it is −0.021 and *inconclusive*. The
test verdict is the confirmatory one and is what we report.

## 4.3 H2: contradicting evidence

*Figure 3. Δflip under contradicting evidence against the matched irrelevant control, with
95% bootstrap intervals. (`reports/reports_poster/figures/fig2_h2_contradiction.png`)*

*Table 6. H2. Eligible = originally grounded answers the detector passed on original
evidence; the eligible set therefore differs by detector.*

| detector | eligible | caught (contradictory) | false alarms (control) | Δflip | 95% CI | verdict |
|---|---|---|---|---|---|---|
| DeBERTa (S1) | 87 | 56 (64.4%) | 3 (3.4%) | **+0.609** | [+0.494, +0.721] | **supported** |
| HHEM (S1) | 118 | 0 (0.0%) | 0 (0.0%) | +0.000 | [+0.000, +0.000] | refuted† |
| HHEM (S2) | 115 | 3 (2.6%) | 6 (5.2%) | −0.026 | [−0.072, +0.018] | inconclusive |
| MiniCheck (S2) | 119 | 7 (5.9%) | 3 (2.5%) | +0.034 | [−0.017, +0.085] | inconclusive |

† Zero by construction, not a measurement; see §3.3.

**H2 holds only for DeBERTa.** Its catch rate is nineteen times its false-alarm rate on the
matched control, and the control is what makes this interpretable: same insertion slot, same
length band, same passage count, differing only in content. Across all 300 answers DeBERTa
moved 84 from passed to flagged under `contradictory` against 1 in the other direction.

For the two support-only detectors the catch rates (2.6% and 5.9%) are statistically
indistinguishable from their own false-alarm rates (5.2% and 2.5%); HHEM S2's point estimate
is negative. Neither is evidence of a *small* effect — the intervals are simply consistent
with zero.

## 4.4 Where the movement happens

Decomposing DeBERTa's risk into its two components, averaged over the test set:

*Table 7. Mean change in each risk component against original evidence (DeBERTa).*

| condition | support component (1 − E) | conflict component (C) |
|---|---|---|
| contradictory | −0.012 | **+0.347** |
| irrelevant_random | −0.006 | +0.026 |

The support term barely moves; the contradiction channel carries the entire effect. This is
the separation of an aggregation limit from a model limit, shown rather than asserted.

*Figure 4. HHEM's per-pair consistency scores for contradicting passages against their target
sentences. (`reports/reports_poster/figures/fig4_hhem_pair_scores.png`)*

## 4.5 Exploratory analyses

The following were chosen after the test verdicts were known, to explain them. They are not
corrected for multiple comparisons and are reported as explanation, never as tests.

**Input format does not explain the result.** HHEM was run per-passage *and* on concatenated
evidence and detects conflict in neither (Δflip +0.000 and −0.026). Since the S2 configuration
is not subject to the monotonicity argument, its failure to react is evidence about the model
rather than about the aggregation rule.

**Some contradictions are much harder than others.**

*Table 8. Share of contradicting passages that HHEM, scored per passage, rates as not
supporting the targeted sentence. Exploratory, HHEM-only, small groups.*

| contradiction type | caught | median P(consistent) |
|---|---|---|
| changed date / order | 24/42 (57%) | 0.13 |
| changed number | 25/53 (47%) | 0.19 |
| swapped entity | 37/111 (33%) | 0.43 |
| changed cause | 12/40 (30%) | 0.40 |
| negation / polarity | 12/47 (26%) | 0.52 |
| meta-evidence | 1/7 | 0.77 |

Changing a specific value is noticed most often. Negations, entity swaps and reversed causes
preserve most of the sentence's wording and are usually scored as consistent. Group sizes are
7–111 and this should be read as a pattern, not a ranking.

*Figure 5. Catch rate by contradiction type.
(`reports/reports_poster/figures/fig5_by_type.png`)*

**Conflict awareness appears to cost ordinary accuracy.** DeBERTa, the only detector that
registers conflict, is also the weakest at the ordinary task (AUROC 0.717 against 0.859 and
0.883).

*Figure 6. Ordinary detection quality against conflict sensitivity.
(`reports/reports_poster/figures/fig7_auroc_tradeoff.png`)*

## 4.6 Systems metrics

HHEM S1 scored 33,000 test pairs on CPU in 1,363 s (24.2 pairs/s). DeBERTa's test pass covers
the same 33,000 pairs on the MPS backend; its recorded wall-clock is not comparable because the
committed run resumed from a cached partial run, and the honest figure to quote is the measured
steady-state rate of roughly 15 pairs/s on this hardware. [CONFIRM-B for MiniCheck throughput.]
No run required more than a laptop; the whole study's compute is on the order of a few GPU-hours.

**Variability.** Error bars throughout are 10,000-resample source-level bootstrap intervals.
We did not run each detector multiple times: inference is deterministic given a fixed seed,
device and checkpoint, and the plan permits exactly one test run per detector to avoid
multiple-testing exposure. Run-to-run variation is therefore not estimated; sampling variation
is, and it dominates.

---

# 5. Discussion

## 5.1 Interpretation

The two headline results have one explanation. A detector that scores only support, and
aggregates that support as a maximum over passages, cannot have its risk raised by an added
passage. This simultaneously predicts that irrelevant passages will be harmless (H1 not
supported) and that contradicting passages will be invisible (H2 not supported). The data
match: HHEM S1's scores are literally unchanged across three of the four conditions, and its
Δflip is zero for reasons that require no experiment.

DeBERTa breaks the pattern in exactly the way the account predicts it should. Its risk
contains a second maximum, over contradiction, which an added passage can only increase. It is
therefore the one detector that can respond, and it does: 64.4% against a 3.4% control.

Our expectations were only half met. We predicted H1 would be *supported* — that padding
evidence with distractors would hurt — by analogy with the known sensitivity of generators to
irrelevant context. It was not, for any detector, and in hindsight the aggregation argument
explains why we should not have expected it. H2 we expected to be supported for DeBERTa, and
it was, with a much larger effect than anticipated.

The practical reading is uncomfortable. If a detector is evaluated only on benchmarks with
fixed evidence, the support-only detectors look better: they post higher F1 and AUROC and they
are perfectly stable under noise. That stability is not a safety property. It is the same
arithmetic that makes them unable to tell a user that the retrieved corpus contradicts the
answer it just produced — arguably the single most actionable thing a grounding check could
report. A system that needs both capabilities currently needs two components.

## 5.2 Comparison with Existing Work

Our ordinary-task numbers are broadly consistent with the published positioning of these
systems: MiniCheck and HHEM are strong, compact support scorers, and the NLI-based approach
is weaker at ordinary grounding, which is also what the summarisation-evaluation literature
reports [VERIFY: Laban et al. 2022; Honovich et al. 2022]. We did not attempt to reproduce
published absolute numbers, and ours are not comparable to them: our prevalence is 50% by
construction and our task is response-level rather than claim-level.

Where we differ from the robustness literature is in sign. Work on making RAG readers robust
to irrelevant context [VERIFY: Shi et al. 2023; Yoran et al. 2024] treats insensitivity to
added passages as the goal. For a verifier it is not: the same insensitivity that is desirable
against noise is a defect against conflict. We believe this inversion has not been stated
explicitly, and it follows directly from our design rather than from any new model.

Our DeBERTa-versus-others comparison should not be read as a clean model comparison, for a
reason internal to our setup: DeBERTa sees one passage at a time because of its 512-token
limit, while the others see all passages jointly. A claim supported by combining passages 1
and 3 is unsupported against each alone, which plausibly accounts for part of the F1 gap
(0.673 against 0.769 and 0.814). The contradiction result does not depend on this, since it is
measured within DeBERTa against its own control.

## 5.3 Limitations

**Labels for the perturbed conditions are derived by rule, not annotated.** No human grounding
annotation was performed; `human_label` is null on all 500 records, and we rely on RAGTruth's
annotations, which describe the *original* evidence. The irrelevant conditions inherit the
original label on the reasoning that an unrelated passage neither supports nor contradicts;
the contradictory condition is all-positive by the grounding rule. Both are defensible and
neither was checked case by case. An AI-free audit of roughly 30 contradictory records would
put an error bar on this and has not been done. [CONFIRM-C]

**A decision rule was fixed after development results were seen.** The exact form of the H1
rule was settled on 2026-12-02, after development results existed. Both the primary and the
strict reading are reported for every level, which is what makes the choice inert: on test
they disagree exactly once (MiniCheck, `irrelevant_random`). Separately,
`irrelevant_topical` was dropped from the study on 2026-12-01 and restored on 2026-12-02
after it had been scored, specifically because dropping a condition after observing a null
result would amount to discarding an inconvenient finding.

**The contradictions are explicit and targeted.** Each passage was written to conflict with one
identified claim, in a single retrieved passage. Real retrieval conflicts are partial, hedged,
or spread across several passages, and are likely harder. DeBERTa's 64.4% should be read as an
upper bound, not a field estimate.

**Prevalence is artificial.** Both splits are exactly 50% hallucinated; the natural RAGTruth QA
rate is 20–30%. F1, precision and accuracy depend on this. AUROC and balanced accuracy do not.

**H2's eligible sets differ by detector** (87 / 118 / 115 / 119), because eligibility depends on
each detector's own decisions under original evidence. The rates are comparable; the
denominators are not the same answers.

**"Refuted" does not mean "no effect."** Under the pre-registered rule it means the interval
excludes a loss of δ = 0.05. An effect smaller than δ is compatible with every refuted verdict
we report. With n = 300 and source-level resampling, effects well below 0.05 F1 are not
resolvable.

**No non-neural baseline.** A TF-IDF overlap detector was specified in the proposal and dropped
on 2026-12-01 without being built. It would have shown that the support-only ceiling is a
property of the scoring rule rather than of neural models specifically; that argument now rests
entirely on neural detectors.

**Scope.** RAGTruth QA only — MS MARCO passages, three retrieved passages, six generator
models, short-form answers. Summarisation and data-to-text were not tested. We inserted exactly
one passage per answer, never removed a supporting passage, and never perturbed the question.

**Exploratory material.** Everything in §4.5 was selected after the verdicts were known and is
uncorrected. The contradiction-type breakdown in particular has groups as small as 7.

**Sequencing.** Test results were committed detector by detector rather than simultaneously.
All thresholds were frozen and no analysis code changed in between, so results could not have
influenced one another, but the plan's protocol asked for all three to be committed before any
were read, and that ordering was not observed.

---

# 6. Conclusion and Future Work

We held a generated answer byte-identical and varied only its retrieved evidence, across 300
held-out RAGTruth QA responses and three hallucination detectors, under a plan registered
before any test result existed. Inserting an irrelevant passage did not measurably degrade any
detector. Inserting a passage that explicitly contradicts the answer raised the flag rate only
for the one detector with a contradiction output; for the support-only detectors it was
indistinguishable from noise, and in the per-passage setting it cannot raise risk at all.

The significance is that these are not two findings. Max-over-passage support aggregation
implies both, and running HHEM in both a per-passage and a concatenated setting shows that the
blindness survives when the monotonicity argument does not, so it is a property of the model's
output space and not only of the aggregation. Robustness to retrieval noise, measured on
benchmarks with fixed evidence, is therefore not evidence of robust grounding — it is partly a
restatement of the detector's inability to react to evidence at all.

Future work, in rough order of value:

1. **Annotate the perturbed conditions.** The rule-derived labels are this study's weakest
   link; even a few hundred human judgements would put an error bar on them.
2. **Add a contradiction channel to a strong support scorer**, and test whether the apparent
   trade-off between conflict sensitivity and ordinary accuracy is intrinsic or incidental.
   Our evidence is suggestive and confounded by input format.
3. **Harder and more realistic conflicts**: partial, hedged, or spread across passages, and
   conflicts between retrieved passages rather than with the answer.
4. **Other perturbations from the contract that were never run**, particularly removing a
   supporting passage, and inserting more than one.
5. **Beyond short-form QA**: summarisation and data-to-text, where evidence is longer and the
   512-token constraint that forced DeBERTa into S1 would bind on every detector.

---

# 7. Author Contributions

[CONFIRM-ALL — each member should edit their own entry; the course asks for roles specific
enough that each person's contribution is clear.]

**Pax Pan (A).** Project coordination. Designed the evidence-perturbation protocol and the
four conditions. Built the base dataset from RAGTruth, including the sampling and stratification
rules, the provenance hashing, and the two validators. Specified and ran the DeBERTa-v3 NLI
detector, including the label-order and truncation checks and the S1-only justification.
Wrote the shared hypothesis-testing module, the prediction adapters and the cross-detector
summary. Wrote the analysis plan and its erratum, and drafted this paper.

**Shiqi Hu (B).** MiniCheck detector: configuration, chunking study, threshold tuning and
selection rule, development and test runs, and the MiniCheck sections of the results.
[CONFIRM-B — please expand.]

**Yiwen Chen (C).** HHEM-2.1-Open detector in both the per-passage and concatenated settings,
including the S1-versus-S2 control analysis. Shared sentence-segmentation and passage-chunking
module. Construction and multi-round review of the contradictory condition.
[CONFIRM-C — please expand.]

**Joint.** The research questions, the hypotheses, the choice of detectors and conditions, the
decision rules, and the interpretation and conclusions were agreed by all three authors.

# 8. AI Use Statement

[CONFIRM-ALL before submission. This draft reflects A's record of the work; B and C should
correct anything about their own parts.]

AI tools were used substantially in this project, and the following describes where.

**Code.** Most of the repository's code was written by Claude Code, an agentic coding
assistant, to specifications set by the authors. This includes the dataset builder, the
validators, the detector runners, the tuning and evaluation scripts, the hypothesis-testing
module and the figure scripts. The authors specified the behaviour, reviewed the output, and
are responsible for its correctness; the test suite (141 tests) and the two validators (52 and
142 checks) exist partly as a check on agent-written code. Commit history records which parts
were agent-written.

**Data construction.** The 500 contradictory passages were generated by Claude Code against an
author-written specification. Their review was AI-assisted with human adjudication over four
rounds, plus a 58-record audit using no AI tools. For the irrelevant conditions, candidate
relations were labelled by an AI annotator and **every label was then checked by a person**
across eleven rounds.

**Writing.** This paper was drafted with Claude Code from the committed results and reports,
then edited by the authors. [CONFIRM — update to describe the final editing process.]

**What was the authors' own.** The research questions and hypotheses; the decision to hold the
answer fixed and perturb only the evidence; the four conditions and the matched-insertion
design; the choice of detectors and settings; δ, the decision rules and the pre-registration
protocol; the interpretation of the results and the conclusions drawn from them. The authors
are responsible for the accuracy of everything in this paper, including AI-assisted content.

# 9. Code and Reproducibility

Code and data: **https://github.com/xrpax/rag-hallucination**

```bash
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements/requirements.txt
bash scripts/download_ragtruth.sh            # pinned to c103204b, checksum-verified

./.venv/bin/python src/prepare_base_data.py  --config configs/data_prep.yaml
./.venv/bin/python src/validate_base_data.py --config configs/data_prep.yaml
./.venv/bin/python src/validate_variants.py
./.venv/bin/python -m unittest discover -s tests

bash scripts/run_deberta_pipeline.sh   --split test   # per-detector deps in requirements/
bash scripts/run_minicheck_pipeline.sh --split test
bash scripts/run_hhem_pipeline.sh      --split test

./.venv/bin/python src/make_predictions.py --all --split test
./.venv/bin/python scripts/summarize_test.py
```

Seed 42 throughout. Thresholds are frozen in `outputs/<detector>/frozen*.json` and a test run
never re-tunes; it reuses the frozen value and fails if one is missing. The dataset builder is
deterministic: the same config and seed yield byte-identical files. Detector outputs, including
per-pair scores, are committed so every number in this paper can be rechecked without running a
model. The pre-registered analysis plan is `docs/analysis_plan.md`, signed at revision
`cec9d259`.

# Acknowledgments

[CONFIRM-ALL.] We thank the teaching staff of CMSC 35200 for feedback on the project proposal,
which prompted the separation of aggregation limits from model limits that became the HHEM
S1-versus-S2 control. We thank the authors of RAGTruth, MiniCheck and HHEM-2.1-Open for
releasing their corpora and models openly.

# References

**[VERIFY — none of these has been checked against the published record. Each entry's authors,
venue, year, pages and DOI must be confirmed before submission, and the ACM Reference Format
applied. Entries are listed alphabetically by first author as the template requires.]**

1. He, P., Gao, J., and Chen, W. DeBERTa-v3: Improving DeBERTa using ELECTRA-style
   pre-training with gradient-disentangled embedding sharing.
2. Holm, S. A simple sequentially rejective multiple test procedure. *Scandinavian Journal of
   Statistics*, 1979.
3. Honovich, O., et al. TRUE: Re-evaluating factual consistency evaluation.
4. Ji, Z., et al. Survey of hallucination in natural language generation. *ACM Computing
   Surveys*.
5. Laban, P., Schnabel, T., Bennett, P. N., and Hearst, M. A. SummaC: Re-visiting NLI-based
   models for inconsistency detection in summarization. *TACL*.
6. Laurer, M., van Atteveldt, W., Casas, A., and Welbers, K. Less annotating, more
   classifying. [the DeBERTa-v3 NLI fine-tune used here]
7. Lewis, P., et al. Retrieval-augmented generation for knowledge-intensive NLP tasks.
   *NeurIPS* 2020.
8. Liu, N. F., et al. Lost in the middle: How language models use long contexts. *TACL*.
9. Nguyen, T., et al. MS MARCO: A human-generated machine reading comprehension dataset.
10. Niu, C., et al. RAGTruth: A hallucination corpus for developing trustworthy
    retrieval-augmented language models.
11. Shi, F., et al. Large language models can be easily distracted by irrelevant context.
    *ICML* 2023.
12. Tang, L., et al. MiniCheck: Efficient fact-checking of LLMs on grounding documents.
13. Vectara. HHEM-2.1-Open. Model card, `vectara/hallucination_evaluation_model`.
14. Williams, A., Nangia, N., and Bowman, S. R. A broad-coverage challenge corpus for
    sentence understanding through inference. *NAACL* 2018.
15. Yoran, O., et al. Making retrieval-augmented language models robust to irrelevant
    context. *ICLR* 2024.

# Appendix A. Full per-condition results

Reproduce `reports/test_summary.md` §4 in full, including precision and recall, which were cut
from Table 4 for width.

# Appendix B. Decision transitions

Reproduce `reports/test_summary.md` §4's passed→flagged / flagged→passed table for all twelve
detector × condition pairs.

# Appendix C. Worked example

The record used in Figure 1 (`ragtruth-qa-16056`), with all four evidence conditions in full
and each detector's score, as given in `reports/poster_background_draft.md` §0.
