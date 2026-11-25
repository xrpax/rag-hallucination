# Member C: contradictory evidence condition

**Status: pilot (10 dev answers) reviewed and accepted by C on 2026-11-25; full batch being generated. Team review of the pilot rules welcome.** Review page:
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

## Open questions for the team (from the pilot)

1. **Refuse-and-explain answers**: is `meta_evidence` (item 9) acceptable? That passage
   supplies what the answer says is missing, so it does *help answer* the question.
2. **Vague target claims** (item 7): accept a contradiction of a broad claim, or exclude?
3. **Counterfactual content**: every passage is false by construction (e.g. item 8,
   medical). The files must not be reused outside this evaluation.
4. **Polarity share**: 4 of 10 pilot passages are `polarity`; aim lower in the batch?

## Limitations

- Generated passages may be stylistically distinguishable from retrieved ones.
- One generator (Claude) writes every passage; none of the evaluated detectors is an LLM
  of that family, so independence is not at issue for the planned detectors.
- Relevance of the target claim to the question is judged by the generator and reviewer,
  not by a rule.
