# Analysis plan

**Status: AGREED AND SIGNED OFF 2026-12-03.** v2, rewritten by A on 2026-12-01 from C's v1
of 2026-11-28; all open decisions closed 2026-12-02.

**This commit is the pre-registration timestamp.** No test-split result existed anywhere in
the repository before it — verifiable with `git log` and by the absence of any
`outputs/*/test*` path in earlier commits. From here the test split may be run, once per
detector, under the protocol in §7.

**Agreed by all three: A (Pax Pan), B (Shiqi Hu), C (Yiwen Chen).** A signed the plan in
commit `cec9d259`; B and C confirmed agreement, recorded here.

Their agreement is also visible in the work itself — every decision in this plan was
already implemented in their own commits before it was signed: the contradictory label
policy (`c4b23f4`), the shared sentence splitter (`32f80bd`), and thresholds frozen on the
shared tuning set (`f5f3b88`, `0026f84`).

v1 was written before several things changed, and four of its statements no longer matched
what we do — one of them made its own H2 test impossible to run. This version states what
is actually true, marks what is genuinely still open, and nothing else. Changes from v1 are
listed in §8.

---

## 1. What we are testing, in one paragraph

We hold each generated answer **fixed** and change only the retrieved evidence it is judged
against. If a detector's accuracy falls when we add an irrelevant passage, it is fragile to
retrieval noise (**H1**). If adding a *contradicting* passage affects it differently from
adding an irrelevant one, it is responding to the content of the evidence rather than
merely to a change in it (**H2**). The irrelevant condition is the control that makes the
contradictory result interpretable.

---

## 2. Frozen scope

| | |
|---|---|
| **Conditions (4)** | `original`, `irrelevant_random`, `irrelevant_topical`, `contradictory` |
| **Detectors (3)** | MiniCheck (B), DeBERTa-v3 NLI (A), HHEM-2.1-Open (C) |
| **Dev** | 200 answers, 100 hallucinated / 100 clean |
| **Test** | 300 answers, 150 / 150 — **not yet touched** |
| **Inputs** | `src/detector_inputs.py` for sentences and passages, shared by all three detectors (§6) |
| **Thresholds** | one per detector, chosen on the held-out tuning set, then frozen for every condition and split |

**`irrelevant_topical` is back in scope (2026-12-02), and the reason matters.** It was
dropped on 2026-12-01, then scored for all three detectors. On DeBERTa dev the two
irrelevant levels behave *differently*: random gives ΔF1 −0.055 (CI −0.099 to −0.016,
McNemar p = 0.0001), topical gives ΔF1 −0.018 (CI −0.056 to +0.021, p = 0.607). The harder,
more realistic distractor hurts **less**.

It is included **because that result has now been seen**, not in spite of it. Dropping a
condition after observing it is a null would be discarding an inconvenient finding — the
exact failure mode TA feedback point 3 warns about, just pointed the other way. Both levels
are reported whatever the test set shows.

Because H1 is now tested twice, **the two tests are Holm-corrected**; two independent
chances at δ would otherwise inflate the error rate.

**TF-IDF is removed from the study** (decided 2026-12-01). The proposal named it as a cheap
lexical baseline alongside three pretrained checkers; it was never built, and we are not
building it. Two consequences to state in the report rather than pass over:

- The study compares **three** detectors, not the proposal's four.
- We no longer have a **non-neural reference point**. TF-IDF would have shown that the
  support-only ceiling is a property of the aggregation rather than of neural models in
  particular. MiniCheck and HHEM still demonstrate the same ceiling, so the argument
  survives, but it rests entirely on neural detectors.

---

## 3. Ground truth, and its limitation

Two separate things, which must not be run together (they were once, and it produced wrong
numbers — see §8):

**(a) Where the label comes from.** **RAGTruth's official hallucination annotations.** Our
own human grounding annotation was planned but never done; `human_label` is null on all 500
records.

**(b) Whether the proposal's grounding rule applies after perturbation.** It does. The
proposal defines grounding as:

> "Only entirely supported answers **without conflicting evidence** are fully grounded (0);
> all others are not fully grounded (1)."

An inserted passage that conflicts with a claim therefore makes the answer not-fully-grounded
whatever its original annotation said. An irrelevant passage neither supports nor
contradicts, so it leaves groundedness untouched.

| condition | grounded (0) | not grounded (1) | rule |
|---|---|---|---|
| `original` | 100 dev / 150 test | 100 / 150 | official annotation |
| `irrelevant_random` | 100 / 150 | 100 / 150 | unchanged from original |
| `contradictory` | **0** | **200 / 300** | **1 by policy — conflicting evidence** |

**Consequence, and it is not a caveat but a rule:** `contradictory` has only one class, so
**AUROC, balanced accuracy, F1, precision and FPR are undefined there and must not be
reported.** That condition is judged by two things that need no negative class:

- **flag rate** — what fraction of answers the detector flags;
- **paired transitions** (§5) against the detector's own prediction on original evidence.

Note that a grounded answer going 0 → 1 means opposite things in the two conditions: under
`irrelevant` it is a **false alarm**, under `contradictory` it is the **correct call**, and
staying at 0 there is a **missed conflict**. Same arithmetic, opposite meaning.

**The limitation that remains:** the original labels come from RAGTruth's annotation of the
original evidence, and we have not hand-checked that our perturbations behave as the policy
assumes. The last item in §8 would put an error bar on that.

---

## 4. H1 — does irrelevant evidence hurt?

**Contrast:** ΔF1 = F1(irrelevant level) − F1(`original`) on the test set, at the frozen
threshold, computed **separately for `irrelevant_random` and `irrelevant_topical`**, with
the two tests **Holm-corrected**.

**Minimum effect of interest:** δ = 0.05.

**Uncertainty:** paired bootstrap over **sources** (10,000 resamples, 95% percentile CI).
Resampling whole sources, not individual answers, because six model responses share each
question and are not independent.

**Uncertainty, stated precisely.** The bootstrap yields, per level, a 95% percentile CI
for ΔF1 and a two-sided bootstrap p-value against ΔF1 = 0. Because H1 is tested at two
levels, the two p-values are **Holm-corrected**.

**Decision, per level — AGREED 2026-12-02:**

> - **Supported** — Holm-adjusted p < 0.05 **and** point estimate ΔF1 ≤ −δ.
> - **Refuted** — the 95% CI lies entirely above −δ.
> - **Inconclusive** — otherwise.

**Sensitivity, reported alongside and never in place of the above:** the *strict* reading,
under which a level counts as supported only if its entire Holm-adjusted CI lies below −δ.
**Both verdicts appear in the results table for every level**, so the choice of primary
rule cannot change which results are visible.

**Disclosure.** This rule was fixed on 2026-12-02, **after** dev results had been seen. It
was chosen because the two-part form — the effect is real, and it is at least δ — is the
ordinary convention, whereas the strict form requires confidence that the effect is at
least δ and would return "inconclusive" at almost any effect size this sample can resolve.
On dev the two readings already disagree for DeBERTa (ΔF1 −0.055, CI −0.099 to −0.016:
supported under the primary rule, inconclusive under the strict one) and agree for
MiniCheck (both refuted). Reporting both is what makes the choice inert.

**Reported alongside, descriptively:** false-alarm rate on originally grounded answers and
induced-miss rate on originally ungrounded ones.

---

## 5. H2 — is contradictory different from irrelevant?

**Contrast:** on originally **grounded** answers that the detector passed on original
evidence,

> Δflip = P(flag | `contradictory`) − P(flag | `irrelevant_random`)

`irrelevant_random` is the matched control: **same insertion slots, same length band, same
number of passages** — verified, B and C used identical insert positions. `irrelevant_topical`
is reported alongside as a second reference point, but `irrelevant_random` is the
pre-registered control for H2 because its insert positions are the ones verified identical
to `contradictory`'s. The only
difference is what the added passage says, so a difference here is a response to content,
not to perturbation as such.

**Decision rule:** supported if the CI of Δflip excludes 0 and the point estimate is ≥ δ;
refuted (indistinguishable) if the CI lies within (−δ, δ); otherwise inconclusive. Same
bootstrap as H1.

**Prediction, and why it is the point of the study:** under the shared aggregation, a
detector that scores only *support* takes a maximum over passages, and adding a passage can
never lower a maximum. For MiniCheck and HHEM, Δflip ≈ 0 **by construction**.
DeBERTa scores `max(1 − E, C)`, where `C` is a maximum over per-passage contradiction, so it
can rise. Observed on dev: DeBERTa flipped 42/55 under contradictory against 0/55 under the
control, with the movement entirely in the conflict channel.

---

## 6. How this answers the three feedback points

**Point 1 — best-support aggregation cannot register added conflict.** Accepted, and it is
now the study's main finding rather than a flaw to patch. The support-only detectors are
labelled **support-only baselines** wherever they appear. Two settings separate the
aggregation's limits from the model's:

| | premise | what it shows | detectors |
|---|---|---|---|
| **S1** support-only (the proposal's rule) | each passage separately | the proposal's pipeline, which cannot register conflict by construction | DeBERTa, HHEM |
| **S2** joint evidence | all passages in one premise | whether the model itself notices conflict when it can see both | MiniCheck, HHEM |

**Which setting each detector runs in is a property of the detector, not a choice
(AGREED 2026-12-02):**

| detector | setting | why |
|---|---|---|
| DeBERTa | **S1 only** | the whole evidence exceeds its 512-token limit on 27–38% of pairs, unevenly by condition |
| MiniCheck | **S2 only** | it joins all passages into one document by design (`n_chunks` is 1 on every record); scoring passages separately is not how the model is meant to be used |
| HHEM | **both** | it can do either, and does |

**This is what makes the cross-detector comparison defensible.** DeBERTa is compared in S1
and MiniCheck in S2, which would normally be apples to oranges — except that HHEM runs
*both* and its conflict sensitivity is near zero in each. The setting therefore does not
explain the differences we observe; the presence or absence of an explicit contradiction
output does. HHEM's S1-versus-S2 pair is reported as the control for exactly this
objection.

With TF-IDF removed, every detector is a neural model; see the note in §2.

DeBERTa is excluded from S2 on measured grounds: the whole evidence string exceeds its
512-token limit on 27–38% of pairs, and unevenly across conditions (a 31-point spread),
which would contaminate the comparison. Measured in `reports/deberta_setup.md` §3.

**Point 2 — raw F1 change mixes difficulty with label balance.** Addressed three ways: label
counts are printed for every condition; results are reported separately for originally
grounded and originally ungrounded answers; and the contradictory condition is judged by
paired transitions rather than by F1 against labels that no longer apply (§3).

**Point 3 — H2 needs a measurable decision rule.** §4 and §5 give one contrast per
hypothesis, one δ, one uncertainty method, and explicit support / refute / inconclusive
outcomes, fixed before the test run. No other contrast decides either hypothesis.

---

## 7. Running the test split

**AGREED 2026-12-02.** Each detector's owner runs their own detector **once** on the test
split, using the threshold already frozen in their `frozen.json`. No re-tuning, no second
run, and no inspection of any test result before all three detectors' results are
committed. If a run fails technically it may be repeated, and the failure is recorded in
the run log.

This is the one rule the pre-registration actually protects: it prevents a result being
looked at and then adjusted. Nothing else in this document matters as much.

Order of operations:

1. This plan is agreed by A, B and C and committed. **That commit is the timestamp.**
2. Each owner runs their detector on test and commits scores, frozen threshold unchanged.
3. Only then are results read and the H1 / H2 verdicts computed.

## 8. Every decision and its status

| # | question | who | note |
|---|---|---|---|
| 1 | H1 wording | all three | **AGREED 2026-12-02** — see §4. |
| 2 | S2 for MiniCheck | B | **RESOLVED**: MiniCheck is S2 by construction (`n_chunks` = 1 on every record). No S1 variant will be built. |
| 3 | Per-detector settings | all three | **AGREED 2026-12-02** — see the table in §6. |
| 4 | Sentence splitting | — | **RESOLVED 2026-12-02**: all three detectors use `src/detector_inputs.split_sentences` (`rule-v1`). B re-scored and re-tuned MiniCheck on it and verified claim-by-claim agreement. |

**Closed by decision on 2026-12-02, recorded here so they are not silently reopened:**

- **Conflict-aware aggregation for support-only detectors — not included.** It needs a
  lexical-relevance threshold, which would itself have to be tuned, and that is new scope
  this close to the deadline. HHEM's S2 already answers the question it was meant to answer
  (giving a support-trained model the whole evidence does not make it see conflict). Raw
  per-pair scores are committed for all three detectors, so it can be computed offline at
  any time with no re-run. **Reported as future work.**
- **Hand-checking a sample of perturbed-condition labels — not done.** The §3 limitation is
  stated instead. If time appears, 30 `contradictory` records checked against the policy
  would put an error bar on it, but it does not block the test run.
- **An LLM judge (Qwen) for the contradictory condition — not included.** The labels there
  are fixed by the proposal's own rule rather than estimated, and C already human-reviewed
  all 500 contradictory passages over four rounds, so there is nothing for a judge to
  adjudicate. As a fourth detector it could not be compared fairly: the other three produce
  a continuous risk score with a threshold frozen on the tuning set, and a judge returns a
  verdict with no threshold to freeze. **Reported as future work.**

Item 1 is agreed (§4). Items 2–4 are resolved. Nothing now blocks the test run except
sign-off.

---

## 9. What changed from v1

| v1 said | reality |
|---|---|
| `contradictory` is all-positive by policy | **v1 was right and v2 initially dropped this** — see the note below |
| 4 conditions including `irrelevant_topical` | dropped 2026-12-01, **restored 2026-12-02** after it was scored and found to behave differently from random — see §2 |
| 4 detectors including TF-IDF | **3 detectors; TF-IDF removed from the study on 2026-12-01** — see the note in §2 |
| thresholds chosen on **dev `original`** | chosen on a **held-out tuning set** (RAGTruth train, every dev source excluded) — what B and A both did, and what keeps dev a real held-out check |
| H2 control is `irrelevant_topical` | `irrelevant_random` — v1's H2 named a condition we deleted, so as written it could not be run |

Unchanged from v1: the S1/S2 framing, the grounded/ungrounded split, source-level
bootstrap, δ = 0.05, and the response to all three feedback points. Those were right; they
had just gone out of sync with the data.

**A correction to v2 itself (2026-12-02).** The first draft of v2 replaced v1's
all-positive policy for `contradictory` with a flat "use official labels", and did not list
that in this section — the one place meant to catch exactly this. Two separate decisions had
been conflated: *where labels come from* (which A had decided: official annotations) and
*whether the proposal's grounding rule survives perturbation* (which nobody had decided, and
which the proposal itself answers). v1 was right. §3 now restores it and states the two
decisions apart.

What it affected: DeBERTa's reported AUROC, F1 and FPR for `contradictory` were computed
against labels that no longer applied; they are withdrawn and replaced by a flag rate. H1 is
unaffected — both readings agree on `irrelevant`. H2 is unaffected — paired transitions use
the *original* label to define the stratum, which both readings share. Re-evaluated under
the corrected policy, the H2 result is identical: 42 of 55 grounded answers caught under
`contradictory` against 0 of 55 under the control.

---

## Erratum, 2026-12-04

Two statements in the signed text are incorrect. They are corrected here rather than edited
in place, so that the document as signed on 2026-12-03 remains intact and comparable.
**Neither is a decision rule, and neither changes any reported result.**

**1. §5 — "For MiniCheck and HHEM, Δflip ≈ 0 by construction."**

That argument holds only for the S1 aggregation, where sentence risk is a maximum over
per-passage scores and an added passage therefore cannot lower it. MiniCheck runs S2: all
passages are joined into a single document, so there is no maximum over passages and the
prediction does not apply to it. The measured value on test is **Δflip = +0.034
(inconclusive)** — small, but not zero by construction.

The claim remains correct for **HHEM S1**, where the measured Δflip is indeed 0 and is a
structural consequence rather than an empirical finding.

No verdict depended on this prediction: every H1 and H2 verdict is computed by
`src/hypothesis_tests.py` from the observed predictions.

**2. §8 — "C already human-reviewed all 500 contradictory passages over four rounds."**

This overstates the review. What actually happened: round 1 was labelled by Codex and
checked by C with the help of Gemini, with C spot-checking a portion; a separate audit
using no AI tools covered **58 records** and agreed with round 1 throughout. Rejected
passages were rewritten and re-reviewed across four rounds until all 500 passed.

The accurate description is therefore *AI-assisted review with human adjudication and a
58-record AI-free audit*, not full manual review of all 500. The final report must use the
accurate version.
