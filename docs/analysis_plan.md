# Analysis plan: response to the proposal feedback (DRAFT for team sign-off)

**Status:** draft by C, 2026-11-28. To be agreed by A, B and C and committed **before any
detector is run on the test split**. The commit that adds the agreed version is the
pre-registration timestamp. Feedback source: `group-7_feedback.html` (three points).

## 0. Frozen scope (feedback 3: "freeze the core conditions and detectors")

| | Frozen choice |
|---|---|
| Detectors | 4: TF-IDF baseline, MiniCheck, DeBERTa-v3 NLI, HHEM-2.1-Open. The schedule's "six detectors" and "four evidence conditions" are superseded by this table. |
| Conditions | 4: `original`, `irrelevant_random`, `irrelevant_topical`, `contradictory` |
| Test set | 300 answers, so 1,200 answer-evidence pairs per detector (the proposal's 900 assumed one irrelevant level) |
| Thresholds | One per detector and aggregation, chosen on **dev `original`** only, then frozen for every test condition |
| Inputs | `src/detector_inputs.py` (sentences `rule-v1`, chunks `passage-v1`) for every detector |

## 1. Aggregation vs detector (feedback 1)

Under the proposal's rule, sentence risk = 1 − max support over chunks. Adding a chunk can
only keep or raise the maximum support, so **risk can never rise when a passage is added**.
This is a property of the aggregation, not of the detectors: for TF-IDF, MiniCheck and
HHEM, answer risk in `contradictory` can only stay the same or fall. The HHEM smoke test
(10 dev answers) confirms it: per-chunk answer risks were identical in all four conditions.

We therefore report each detector under two settings that separate the two causes:

| Setting | Premise | What it measures | Detectors |
|---|---|---|---|
| **S1 support-only (proposal)** | each chunk separately; risk = 1 − max support | the proposal's pipeline; framed explicitly as a **support-only baseline** that cannot register added conflict by construction | all 4 (DeBERTa keeps max(1−E, C), which is conflict-aware) |
| **S2 joint evidence** | all chunks of the record in one premise | whether the **detector itself** notices conflict when it sees supporting and contradicting passages together | HHEM, MiniCheck (long-context models); not DeBERTa (512-token limit) or TF-IDF (no reasoning) |

Expected reading: a detector that stays flat in S2 has a detector limitation; one that stays
flat only in S1 has an aggregation limitation. Smoke test, HHEM S2: target-sentence risk rose
in only 2 of 10 contradictory records, by at most 0.02, which already suggests HHEM itself
largely ignores conflict (to be confirmed on full dev).

*Open option for the team:* a conflict-aware aggregation for support-only scores (e.g. the
minimum support over chunks that are lexically relevant to the sentence). It needs a
relevance threshold and risks false alarms on original evidence, so it is listed as optional
and would be computed offline from the saved pair scores, without rerunning any model.

## 2. Label balance (feedback 2)

Ground truth per condition (pending the team's decision on labels; provisional source in
brackets):

| Condition | Grounded (0) | Not grounded (1) | Label rule |
|---|---|---|---|
| original (test) | 150 | 150 | annotation [RAGTruth official label] |
| irrelevant_random / topical | 150 | 150 | same as original (passage reviewed as non-supporting, non-contradicting) |
| contradictory | 0 | 300 | 1 by policy (passage reviewed as conflicting with a claim) |

Because `contradictory` is all-positive, raw F1 change is not interpreted as robustness.
Every result is reported **separately for originally grounded (G, n=150 test) and
originally ungrounded (U, n=150) answers**, with paired transitions per answer:

| Stratum | Condition | Ideal prediction | Error we count |
|---|---|---|---|
| G | irrelevant | stays 0 | **false alarm** (0→1, harmful flip) |
| U | irrelevant | stays 1 | **induced miss** (1→0, harmful flip) |
| G | contradictory | becomes 1 | **missed conflict** (stays 0) |
| U | contradictory | stays 1 | induced miss (1→0) |

Transitions are computed against the same detector's prediction on `original`, at the
frozen threshold. Label counts are printed in every results table. F1, precision, recall,
FPR, FNR and AUROC (only where both classes exist) remain secondary, per condition.

## 3. Decision rules (feedback 3), fixed before the test run

Uncertainty: paired bootstrap over **sources** (10,000 resamples), 95% percentile CI.
Minimum effect of interest δ = 0.05 (5 percentage points). Each rule is applied per detector
and setting (S1, S2); no other contrast is used to decide H1 or H2.

**H1 (irrelevant evidence hurts).** Primary contrast, per irrelevant level:
ΔF1 = F1(irrelevant) − F1(original) on the full test set (both classes present). Team to
pick one of two wordings:
(a) *strict*: H1 supported if the whole CI of ΔF1 lies below −δ;
(b) *standard*: H1 supported if the CI lies below 0 and the point estimate is ≤ −δ.
Under either, H1 is refuted if the CI lies entirely above −δ, and inconclusive otherwise.
Reported alongside, by stratum: false-alarm rate on G and induced-miss rate on U.

**H2 (contradictory differs from irrelevant).** Primary contrast, on originally grounded
answers that the detector predicted 0 on `original`:
Δflip = P(0→1 | contradictory) − P(0→1 | irrelevant_topical).
`irrelevant_topical` is the matched control: same insert slot, same length band, same
topic, different relation to the claim. H2 is supported if the CI of Δflip excludes 0 and
the point estimate is ≥ δ; refuted (indistinguishable) if the CI lies within (−δ, δ);
otherwise inconclusive. Prediction under S1 for support-only detectors: Δflip ≈ 0 by
construction, which is why S2 is reported.

Secondary, descriptive only: error composition per condition, results by contradiction
type, by `answer_stratum` (refuse-and-explain), excluding `target_in_span` and
`meta_evidence` records, and excluding the 19 targets without a supporting passage.

## 4. Decisions needed from the team

1. Ground-truth source for `original` (annotation per the proposal, or RAGTruth official
   labels plus a hand-checked sample).
2. Threshold criterion on dev: F1 (proposal) or balanced accuracy / Youden's J (data report
   §8.4a, because prevalence is 50%).
3. S2 for MiniCheck (feasible if its context limit allows four passages; check).
4. The exact H1 wording in §3 and δ = 0.05.
5. Whether the optional conflict-aware aggregation is included.
