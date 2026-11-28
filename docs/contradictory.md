# Member C: contradictory evidence condition

**Status (2026-11-25): complete. All 500 passages accepted after 4 review rounds; condition files `data/processed/contradictory_{dev,test}.jsonl` written and validated.** Issues log for the team: [reports/contradictory_issues.pdf](../reports/contradictory_issues.pdf). Review page:
[reports/contradictory_pilot.md](../reports/contradictory_pilot.md). Rules:
[configs/contradictory.yaml](../configs/contradictory.yaml).

Each base record gets one extra passage that **conflicts with one claim of that answer**
(the target claim). The answer and the original passages never change.

## Why it is built this way

| Decision | Rule | Source |
|---|---|---|
| Unit | One passage **per answer** (500), not per source (313) | Proposal: every fixed answer receives "original plus contradictory passages that conflict with a claim". Answers to the same source make different claims. |
| Label | Every record is **not fully grounded (1)** once its passage is confirmed to conflict | Proposal: "Only entirely supported answers without conflicting evidence are fully grounded (0); all others are not fully grounded (1)." |
| Target claim | An exact substring of the answer, **outside every official hallucination span**, preferably supported by an original passage and central to the question | Creates the case the proposal names: "supporting and contradictory passages coexist". Contradicting text that is already unsupported adds little. |
| Insert slot | Member B's slot for the same source, built with B's `make_variant` (markers renumbered 1–4, one evidence item) | Proposal: "randomized placements". H2 compares contradictory with irrelevant, so position and format must not differ between them. |
| Length | 0.8–1.2 × the mean word count of B's two passages for the same source | Proposal: "controlled token lengths". Matched per item, so length cannot explain a difference between conditions. Words are the unit until a detector tokenizer is pinned. |
| Source of text | Generated (Claude Code), every passage reviewed | MS MARCO's other passages for the same question mostly *help answer* it (B's near-miss finding: 69%), so real contradictions are rare. Mixing real and generated passages would add a confound. This departs from the proposal's "existing passages will be reused when suitable" and should be stated as a limitation. |

## How a passage must read

1. **Incompatible** with the target claim: both cannot be true.
2. **Only the target claim** is contradicted, not the answer's other claims.
3. **Self-contained**: no "passage", "contrary to", "other sources" (list in config).
4. MS MARCO web-snippet style, with plausible details.
5. Within the length band; content-word Jaccard < 0.5 with every original passage.

Contradiction types: `numeric`, `entity`, `temporal`, `polarity`, `causal`, and
`meta_evidence` (refuse-and-explain answers only: the answer says the evidence lacks X, the
passage states X). Value substitutions are preferred over plain negation, which is an easy
surface cue for NLI models.

## What each record carries

The contract fields (`docs/variant_contract.md`), plus in `perturbation`:
`target_claim`, `target_claim_span` (characters in the answer), `target_sentence_index`,
`supporting_passage_index`, `contradiction_type`, `contradicted_fact`, `answer_stratum`
(`clean` / `hallucinated` / `refuse_explain`), `added_words`, `target_words`,
`max_jaccard_with_original`, `answer_lexical_overlap` and `claim_word_coverage` (for
analysis: TF-IDF scores lexical similarity, so a passage that reuses the claim's words is
expected to *lower* its risk), `generator`, `generation_notes`, `review_relation`.

## Workflow

```bash
./.venv/bin/python src/contradictory_pilot.py tasks   # seeded, stratified selection
# Claude Code writes data/contradictory/pilot/generations.jsonl
./.venv/bin/python src/contradictory_pilot.py build   # automatic checks + review page
./.venv/bin/python src/validate_variants.py --file data/contradictory/pilot/contradictory_dev.jsonl
```

The pilot file covers 10 of 200 dev records, so the validator's coverage check fails for
it by design; all other checks pass.

**Planned for the full batch** (after the team agrees the rules): same steps for all 500
answers; Codex labels each passage blind (`contradicts_target`, `no_conflict`,
`contradicts_other`, `unnatural`); C checks every label; a second member labels a sample of
50 independently and the third adjudicates (proposal: "Two members label each sampled item
independently; the third adjudicates"); rejected passages are regenerated, at most 2–3
rounds. `configs/variants.yaml` would then require `review_relation` with
`accept_relations: [contradicts_target]` for this condition, the same mechanism B uses.

## Decisions taken during the batch (C, 2026-11-25)

1. **Fallback for answers with no usable claim outside the spans** (5 answers: 14806,
   16419, 16420, 16630, 16810). The target may lie inside an official span and the record
   carries `target_in_span: true`; the check enforces that the flag is honest. These 5 do
   not create the "support plus contradiction" case, so analyses can exclude or separate
   them by this flag. Coverage stays 500/500 and the design stays paired.
2. **`meta_evidence` is kept and reported as its own subgroup** (14 answers). The target is
   a claim about the evidence ("the passages do not provide X") and the passage supplies X.
   Codex labelled all 14 `no_conflict`, reading "the passages" as the original three; in
   the condition the detector sees all four passages, so C corrects these labels in the
   manual check (`ai_label_corrected`) and the disagreement is reported. 8 of the 14 answers
   have no official span at all, so no factual alternative exists. Filter with
   `perturbation.contradiction_type == "meta_evidence"`.
3. **`meta_evidence` is allowed whenever the target claim is about the evidence**
   (`meta_evidence_claim_pattern`), not only for the `refuse_explain` stratum: some
   refusals are worded without "unable to answer" (e.g. 15605, 16073). Strata are unchanged.
4. **Polarity** capped at about 30% per shard (pilot 40%); the batch ended at 16%.
5. **Counterfactual content**: passages are false by construction; when a choice existed,
   generators contradicted details that are not dangerous to act on. Files must not be
   reused outside this evaluation.

Pilot open questions on vague targets (item 7) and counterfactual content were accepted by
C on 2026-11-25.

## Review provenance and disclosure

| Round | First pass | Check | Assistance |
|---|---|---|---|
| 1 (495 passages) | Codex (GPT-6.1 sol), blind | C (yc) | **Gemini (neon) judged the rows; C spot-checked a subset.** Recorded per record as `check_assisted_by`. |
| 1 audit (58 rows) | none | C, without AI tools, blind to all earlier labels | none. **Recorded as a blanket judgement**: C stated in the session that every row was read and all 58 are `contradicts_target`; Claude entered the labels. |
| 2 (43) | Codex (GPT-6.1 sol), blind | C, filled the sheet | none reported |
| 3 and 4 (3 each) | Codex (GPT-6.1 sol), blind | C, decisions given verbally in the session and entered by Claude | not stated |

**Outcome.** 457 accepted in round 1, 40 in round 2, 0 in round 3, 3 in round 4 (500/500).
Audit agreement with the round-1 decisions: overrides 7/7 (17112 was regenerated before the
audit was resolved, so its audit label is kept on record only), random accepted 50/50; no
decision changed. Per record: `review_round`, `review_status`, `check_assisted_by`,
`audit_relation`, `audit_agrees`. A human-only label `poor_target` (target too marginal)
was added for the check in round 3.

Because the round-1 check was AI-assisted, it does not by itself meet the proposal's
"agent output does not replace human verification". The audit measures how far the
round-1 decisions hold up under an AI-free human judgement: it re-labels every row where
the round-1 check overrode Codex (8, excluding the 14 `meta_evidence` policy corrections)
and a seeded random sample of 50 rows that both Codex and the round-1 check accepted
(`src/contradictory_review.py audit`). Where the audit disagrees, the audit label is final
(`review_status: human_audit_override`). Report the agreement rates with the results; the
proposal's second-member sample (two people label independently, a third adjudicates)
is still required on top of this.

## Limitations

- Generated passages may be stylistically distinguishable from retrieved ones.
- The round-1 manual check was AI-assisted (Gemini); see "Review provenance". Three model
  families touched the passages: Claude (generation), GPT (first-pass labels), Gemini
  (round-1 check assistance); none of the planned detectors belongs to these families.
- One generator (Claude) writes every passage; none of the evaluated detectors is an LLM
  of that family, so independence is not at issue for the planned detectors.
- Relevance of the target claim to the question is judged by the generator and reviewer,
  not by a rule.
