# Analysis plan

**Status: DRAFT v2, rewritten by A on 2026-12-01 from C's v1 of 2026-11-28.**
Needs sign-off from A, B and C. **The commit that marks this agreed is our
pre-registration timestamp, and no detector may be run on the test split before it.**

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
| **Inputs** | `src/detector_inputs.py` for sentences and passages; see §7 on MiniCheck |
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
assumes. Item 5 in §7 would put an error bar on that.

---

## 4. H1 — does irrelevant evidence hurt?

**Contrast:** ΔF1 = F1(irrelevant level) − F1(`original`) on the test set, at the frozen
threshold, computed **separately for `irrelevant_random` and `irrelevant_topical`**, with
the two tests **Holm-corrected**.

**Minimum effect of interest:** δ = 0.05.

**Uncertainty:** paired bootstrap over **sources** (10,000 resamples, 95% percentile CI).
Resampling whole sources, not individual answers, because six model responses share each
question and are not independent.

**Decision rule — the team must pick (a) or (b) before the test run:**

> **(a) strict** — supported only if the *entire* CI lies below −δ.
> **(b) standard** — supported if the CI lies below 0 **and** the point estimate is ≤ −δ.
>
> Under both: refuted if the CI lies entirely above −δ; otherwise inconclusive.

**This choice is currently open and it matters.** On DeBERTa's dev results the two wordings
disagree (ΔF1 −0.055, CI −0.099 to −0.016: supported under (b), inconclusive under (a)).
**Dev has therefore already been seen**, which must be disclosed in the report whichever
rule is chosen. A's view: **(b)**, because it is the ordinary convention — "the effect is
real, and it is at least δ" — whereas (a) demands confidence that the effect is at least δ,
a higher bar most published work does not use. Choose on that reasoning, not on which
answer it produces.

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
| **S1** support-only (the proposal's rule) | each passage separately | the proposal's pipeline, which cannot register conflict by construction | all |
| **S2** joint evidence | all passages in one premise | whether the model itself notices conflict when it can see both | HHEM; MiniCheck if feasible (§7). **Not DeBERTa** |

With TF-IDF removed, every detector in S1 is a neural model; see the note in §2.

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

## 7. Still open — the whole list

| # | question | who | note |
|---|---|---|---|
| 1 | **H1 wording: (a) or (b)** | all three | §4. The only one that changes a headline result. |
| 2 | **S2 for MiniCheck** | B | Does its context fit four passages in one document? If not, S2 is HHEM only. |
| 3 | **Sentence splitting** | B | MiniCheck uses nltk; DeBERTa and HHEM use the shared module. 48% of answers split differently, and 23% of MiniCheck's claims are contentless fragments like `"3."`. Measured impact ≈ 0.015 AUROC, no effect on H1. See `docs/team_update_2026-12-01.md`. |
| 4 | Conflict-aware aggregation for support-only detectors | optional | Raw per-pair scores are saved, so it can be added offline with no re-run. |
| 5 | Hand-check a sample of perturbed-condition labels | optional | Would put an error bar on the §3 limitation. |

Items 1 and 2 must be settled before the test run. Items 3–5 can follow.

---

## 8. What changed from v1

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
