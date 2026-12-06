# Poster draft — Title, Methods, Limitations

**For A (Pax), who owns these three blocks plus the flowchart.** This is raw material to cut
down, not finished copy. Every number here is traceable to `reports/test_summary.md`,
`docs/analysis_plan.md`, or the committed outputs; nothing is rounded differently than in the
report. Delete freely — posters fail from too many words, not too few.

The flowchart is `reports/figures/design.png` (regenerate: `./.venv/bin/python
scripts/design_figure.py`).

---

## 1. Title options

The first draft of this section recommended *"Robust to Noise, Blind to Conflict"*. It is
withdrawn: "robust" asserts more than a refuted H1 supports (§5 of the disclosures —
*refuted* means the CI excludes a loss of ≥ 0.05, not that there is no effect), "blind to
conflict" is false of DeBERTa, and "noise" misdescribes a perturbation that inserts one
fluent, coherent, real passage. A title should not need the poster to correct it.

The finding worth naming is structural, not just empirical: **a detector that scores only
"is this supported?" cannot react to a passage that says the opposite, because support is a
maximum over passages and adding a passage can only raise it.** That single sentence explains
H1 and H2 at the same time.

1. **Detectors That Only Score Support Cannot See Contradicting Evidence**
   *A controlled perturbation study of three RAG hallucination detectors*
   — Names the subject, the mechanism and the scope. Accurate for all three detectors:
   MiniCheck and HHEM are support-only and did not react; DeBERTa has a contradiction output
   and did. The claim is structural, so it survives the caveat that our effect sizes are
   small.

2. **Only the Detector With a Contradiction Output Noticed the Contradiction**
   *Holding the answer fixed and changing only the retrieved evidence*
   — The most concrete option, and the result in one line. Reads a little like a figure
   caption, which is a real cost for a title that has to work from three metres away.

3. **Support Is Not Grounding**
   *What three RAG hallucination detectors miss when the retrieved evidence disagrees*
   — Short enough to set large. Both terms are precise, so it is abstract without being
   vague — but it states a definition rather than a finding, and a reader could agree with
   it before seeing any of our data.

4. **What Hallucination Detectors Do When the Evidence Contradicts the Answer**
   *Three detectors, four evidence conditions, the answer held fixed*
   — Descriptive, no claim, nothing to over-read. The fallback if the course prefers
   neutral titles.

**Recommendation: #1.** It is specific, it is the contribution, and it is the only one that
is still true after reading the limitations. If it is too long to set at poster size, #3 with
#1 as the subtitle gets most of the way there.

---

## 2. Methods

### 2a. Poster version (~150 words — cut to fit around the figure)

> **Design.** We hold the generated answer byte-identical and change only the retrieved
> evidence, so any difference between conditions is attributable to the evidence alone.
>
> **Data.** 500 RAGTruth QA responses (MS MARCO passages, pinned corpus commit `c103204b`),
> split into 200 dev / 300 test with no question shared between them. Sampling is stratified
> to exactly 50% hallucinated.
>
> **Conditions.** Each answer appears under four evidence conditions: `original` (the 3
> retrieved passages) and three single-passage insertions — `irrelevant_random`,
> `irrelevant_topical`, and `contradictory`. All three insertions use the same slot and the
> same length band for a given question, so the only difference between them is what the
> inserted passage says.
>
> **Detectors.** DeBERTa-v3 NLI, MiniCheck, and HHEM-2.1-Open. Decision thresholds were tuned
> on a separate set of 3,776 RAGTruth train responses — excluding every dev question — and
> frozen before dev or test was scored.
>
> **Analysis.** Pre-registered: the plan was signed at commit `cec9d259`, before any test
> result existed. Source-level paired bootstrap, 10,000 resamples, δ = 0.05, Holm-corrected
> across the two irrelevant levels.

### 2b. Longer version, if the poster has room (or for the report)

**The question the design answers.** Published detector scores confound two things: how good
the detector is, and how good the retrieval was. Changing the evidence under a fixed answer
separates them. Each answer is its own control — it is scored under all four conditions by
every detector — so between-condition differences carry no between-answer variance.

**Dataset.** RAGTruth's QA subset only, which uses MS MARCO passages and six generator
models. 500 responses: 200 dev (from the official train split) and 300 test (official test
split). Stratified on RAGTruth's official hallucination label, so both splits are exactly 50%
hallucinated — well above the natural 20–30%. Pure refusals are excluded; refusals that also
explain are kept. Answers and evidence are stored byte-identical to the official fields with
SHA-256 hashes over both, and a validator enforces that the answer is never modified.

**Conditions and labels.** `original` keeps RAGTruth's official label. The two `irrelevant_*`
conditions keep it too, on the reasoning that an unrelated passage neither supports nor
contradicts the answer. `contradictory` is labelled positive by the proposal's own definition
of grounding — only answers entirely supported *and free of conflicting evidence* count as
grounded — which makes that condition single-class and means AUROC, F1 and FPR are undefined
there; it is judged by flag rate and paired transitions instead.

**Perturbation construction.** Irrelevant passages were ranked from MS MARCO, labelled by an
AI annotator, and every label then checked by a person over eleven rounds. Contradictory
passages were generated against a specification (contradict one identified claim, and only
that claim) and reviewed over four rounds until all 500 passed, with a 58-record audit
conducted without AI tools.

**Detectors and settings.** S1 scores each passage separately and takes the best; S2 joins
all passages into one document. DeBERTa is S1-only (its 512-token limit would truncate the
inserted passage, and unevenly by condition), MiniCheck is S2-only by construction, and HHEM
runs both — which is the control showing that input format does not explain the differences
between detectors.

**Shared machinery.** All three detectors call the same `src/detector_inputs.py` for sentence
splitting and passage chunking, so a difference between detectors is never a difference in
how the answer was cut up. H1 and H2 are decided in exactly one place,
`src/hypothesis_tests.py`, which takes each detector's binary predictions and applies the
pre-registered rules. No detector computes its own verdict.

**Hypotheses.** H1: inserting an irrelevant passage degrades detection by at least δ = 0.05
F1 relative to `original`. H2: a contradicting passage flips more originally-passed grounded
answers to flagged than a matched irrelevant passage does. Bootstrap is resampled at the
source-question level, because six model responses share each question.

---

## 3. Limitations

### 3a. Poster version — six bullets, ~120 words

> - **Perturbed-condition labels are derived by rule, not annotated.** No human grounding
>   annotation was done; we rely on RAGTruth's labels, which describe the *original* evidence.
> - **The contradictions are explicit and targeted** — each written to conflict with one
>   identified claim. Real retrieval conflicts are partial and spread out, so DeBERTa's 64.4%
>   catch rate is an upper bound, not a field estimate.
> - **Prevalence is artificial** (50% by construction vs. a natural 20–30%), so F1 and
>   precision must be read with that stated.
> - **HHEM S1's Δflip of 0 is zero by construction**, not a measurement: under S1 adding a
>   passage can only lower risk. The S2 run is what provides the evidence.
> - **Scope is short-form RAG QA**: one corpus, three passages, one insertion per answer. We
>   never removed a supporting passage or perturbed the question.
> - **No non-neural baseline.** TF-IDF was dropped from the study and never built.

### 3b. The two that are easiest to forget but a reviewer will ask about

Include at least the first if there is room; it is the one that bears on pre-registration.

- **The H1 decision rule was fixed after dev results had been seen** (2026-12-02). Both the
  primary and the strict reading are reported for every level, which is what makes the choice
  inert — on test they disagree exactly once, and the reader sees both.
- **`irrelevant_topical` was dropped and then restored** after it had been scored on dev.
  It was restored *because* it had been seen: dropping a condition after observing a null
  would be discarding an inconvenient finding.

### 3c. What was cut and why

`reports/disclosures_and_limitations.md` is the complete list and should be cited on the
poster as the full account. Cut from the poster for space: H2's differing eligible-set sizes
per detector (87/118/115/119), the device/determinism check, the sequencing of the three test
commits, and the exploratory status of the HHEM pair-level analysis. None of them changes a
verdict; all four belong in the report.

---

## 4. One thing to check with B and C before printing

The poster claims "H1 is not supported for any detector" and "H2 holds only for DeBERTa."
Both follow from the committed verdicts, but B and C own their detectors' sections — the
wording of a cross-detector claim should be theirs to confirm, not A's to assert.
