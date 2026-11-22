# Stage 2 (member B): two levels of irrelevant evidence

Every base record gets one extra passage inserted into its evidence, at one of two levels
of relatedness to the question. The answer and the original passages never change, so any
change in a detector's verdict is caused by the inserted passage alone.

| Condition | Inserted passage | What it tests |
|---|---|---|
| `irrelevant_random` | retrieved for an **unrelated** MS MARCO query | sensitivity to obvious clutter |
| `irrelevant_topical` | retrieved for a **similar but different** query | distraction by same-topic material that does not answer the question |

The correct verdict is unchanged in both, because every inserted passage is annotated to
make sure it does not help answer the question: Codex (GPT-6.1 sol) labels each candidate
first, then a person checks every label.

Each condition is built by **one uniform rule applied to every source**, so the two differ
in exactly one thing: how related the inserted passage is.

## Why there is no near-miss level

A third level was planned and annotated for two rounds: **near-miss**, an unused passage
that Bing retrieved for the *same* question (MS MARCO keeps ~10 retrieved passages per
question; RAGTruth used 3). It was dropped on 2026-11-22.

**What happened.** Over rounds 1–2, 545 near-miss candidates were labelled by Codex and
checked by hand. **69% (375) helped answer the question**; only 119 were on-topic without
answering it. After two rounds only 119 of 313 sources had an acceptable near-miss
passage, most remaining sources had few or no same-question passages left, and topping up
from similar questions would have made "near-miss" largely a copy of "topical".

**Why not keep it as a mixed level.** A source would get a same-question passage only when
one happened to be acceptable, which depends on the question itself. A mixed level would
confound "how related is the noise" with "what kind of question is it". Two uniform levels
avoid that.

**The finding is worth reporting:** for most questions, the passages a real retriever
returns but a dataset did not use *do* contain the answer. "On-topic but not answering" is
rarer in real retrieval than one might assume. The near-miss annotations stay on record in
`data/review/irrelevant/round_01_*` and `round_02_*` (review IDs for the near-miss level no
longer appear in the candidates file), and the counts above can be recomputed from them.

## Where the passages come from

All RAGTruth QA questions are MS MARCO queries, so MS MARCO supplies text of the same kind
and style as the original evidence:

- **topical** uses passages from the 200 most similar *other* MS MARCO queries (BM25 over
  query text), dropping paraphrases of the same question;
- **random** uses passages from 20,000 randomly sampled other queries.

Queries that are RAGTruth QA questions are excluded from both pools, so no RAGTruth
source's passages end up in another record. MS MARCO is pinned to a dataset revision with
checksums (`scripts/download_msmarco.sh`). The pools serve dev and test alike, so the same
outside passage can occasionally appear in a dev and a test record. That is not leakage:
these passages come from outside the 500-record dataset and carry no labels.

## Automatic filters (candidate generation)

`configs/irrelevant_levels.yaml` holds every rule. In short:

- length 0.8–1.5× the source's mean passage length;
- `answer_coverage` (share of an answer's content words found in the passage, maximised
  over the answers sharing the source) capped at 0.10 for random and 0.20 for topical;
- random: no content word shared with the question, nor between the two queries;
  topical: at least one shared topic word, and not a near-duplicate (Jaccard < 0.5) of an
  original passage;
- no candidate offered at both levels for the same source; no passage containing a
  `passage N:` marker;
- up to 10 ranked candidates per (source, level). This was 5 until round 2; raising it
  kept ranks 1–5 exactly as they were (verified), so no annotation was invalidated.

These are only a coarse first pass. Word overlap cannot tell "about the same topic" from
"answers the question", which is why annotation (AI first pass, human check) decides.

## Topical extension (after round 5)

After five rounds, 53 topical items were still open and acceptance was falling (27% → 13%
→ 9% per round). Their lower-ranked candidates were split between too far (`unrelated`)
and too close (`helps_answer`). `src/irrelevant_extend_topical.py` (settings in
`topical_extension` in the config) gave just those 53 items new candidates:

- searched the 2,000 most similar MS MARCO queries instead of 200;
- kept only passages sharing at least 2 topic words with the question (all of them if the
  question has fewer) and covering at most 12% of an answer's words (was 1 and 20%);
- for niche questions where that found fewer than 3, a relaxed tier (length 0.5–2.0×, one
  shared topic word, same answer cap) topped up;
- 509 new candidates in total, 3–10 per item (413 strict, 96 relaxed), each tagged in
  `perturbation.extension` (`topical_wider_pool_v1` or `..._relaxed`) in the final files.

Ordering rule: candidates already sent to annotation keep their ranks; the new ones come
next; the item's never-annotated old candidates move to the end. The other 573 items are
unchanged, and the script refuses to write if any annotated candidate or insert slot
would change. Report how many final topical passages came from the extension.

## Shared design choices

- **One passage per record**, so evidence grows by about a third (3 → 4 passages).
- **Same slot at both levels:** the insert position is drawn once per source and shared,
  so the levels differ *only* in relatedness.
- **Same distractor for every response to a source**, as they already share the original
  evidence. The annotation unit is therefore (source, level): 313 × 2 = 626 items.
- **Markers renumbered 1–4** so the numbering does not reveal the inserted passage.
- **Same record shape as the base dataset** (one evidence item holding the full passages
  string), so detectors see identical structure across conditions.

## Annotation: AI first pass, then manual check

Each candidate gets one label describing how it relates to the question:
`unrelated`, `related_no_answer`, `helps_answer`, `duplicate` or `unusable`
(definitions in `configs/irrelevant_levels.yaml`). Each level accepts only one label:

| Level | Accepted label | Anything else |
|---|---|---|
| random | `unrelated` | rejected → next-ranked candidate |
| topical | `related_no_answer` | rejected → next-ranked candidate |

The order of checking, per round:

1. **The pipeline writes blind tasks** (`round_NN_tasks.jsonl`): question, original
   passages, one candidate. No level, rank or donor query, so labels describe the passage,
   not what it was meant to be.
2. **Codex (GPT-6.1 sol) labels every task** (`round_NN_ai_labels.jsonl`), following the
   prompt in [irrelevant_codex_annotation.md](irrelevant_codex_annotation.md): one label
   and a one-sentence rationale per task, no keyword heuristics.
3. **The pipeline validates the AI labels** (every task once, known labels, valid JSON)
   and writes a check workbook (`round_NN_check.xlsx`) with the AI label beside each row.
4. **A person checks every AI label**: `ok`, or `wrong` plus the corrected label
   ([irrelevant_manual_check_guide.md](irrelevant_manual_check_guide.md)). The human
   decision is final.
5. **The pipeline resolves the round**: accepted items keep their passage; rejected items
   get their next-ranked candidate as a task in the next round. Repeat until every item
   is accepted, then the condition files are written.

Progress: round 1 had 939 tasks and round 2 had 403 (both included the near-miss level).
After round 5, random is 313/313 and topical 260/313; round 6 (53 tasks) uses the topical extension below.

## Workflow

```bash
# once: data needed only to regenerate candidates
bash scripts/download_ragtruth.sh
bash scripts/download_msmarco.sh

# 1. candidates + round-1 tasks (already done and committed)
./.venv/bin/python src/irrelevant_candidates.py

# 2. Codex labels data/review/irrelevant/round_NN_tasks.jsonl
#    -> round_NN_ai_labels.jsonl          (prompt: docs/irrelevant_codex_annotation.md)
# 3. validate AI labels -> round_NN_check.xlsx
./.venv/bin/python src/irrelevant_build.py
# 4. manual check of round_NN_check.xlsx   (docs/irrelevant_manual_check_guide.md)
# 5. resolve -> next round's tasks for rejected items; repeat 2-5 until done,
#    then the same command writes the four condition files
./.venv/bin/python src/irrelevant_build.py

# 6. contract check
./.venv/bin/python src/validate_variants.py
```

`irrelevant_build.py` does whatever step is possible on each run and exits 1 while work
remains (2 if an input file has problems, listed by line). `--status-only` reports without
writing; `--draft` builds from unannotated rank-1 candidates into `data/stage2/draft/`
(gitignored) for previewing only. Draft files fail the validator because they have no
annotation label, on purpose.

The four condition files: `data/processed/irrelevant_{random,topical}_{dev,test}.jsonl`.

## About the AI annotation

- **Role:** first pass. It speeds up the work; it does not decide. Every label is
  human-checked, and the record keeps both (`ai_relation` and `human_check` /
  `corrected_relation`), so the AI's accuracy can be reported: share of labels corrected,
  overall and per level.
- **Reproducibility:** a hosted model may not repeat its labels exactly, so the committed
  `round_NN_ai_labels.jsonl` files are the record. Report the model (GPT-6.1 sol via Codex)
  and the run dates in the write-up.
- **Independence:** if a GPT-family model is later evaluated as a hallucination checker,
  note that a related model helped screen the distractors. The human check limits, but
  does not remove, that link.

## What each record carries

On top of the shared contract fields (`docs/variant_contract.md`), `perturbation` has:
`noise_level`, `review_id`, `candidate_rank`, `donor_query_id`, `donor_query`,
`donor_passage_index`, `extension` (topical extension tag or null), `auto_answer_coverage`,
`auto_question_overlap_words`,
`review_relation` (final label), `ai_relation`, `ai_rationale`, `ai_annotator`,
`human_check`, `corrected_relation`, `checker`, `review_round`, and `review_status`
(`ai_label_confirmed` or `ai_label_corrected`).

## Limitations

- Each AI label is checked by one person. Rounds 1–2 had no corrections across 1,342
  checked labels; a second person checking a sample (for example 100 rows) and reporting
  agreement would make the check more convincing.
- Checking an existing label invites anchoring on it. The guide lists the AI's most likely
  mistakes to counter this, and the correction rate is reported.
- The realistic same-question case (near-miss) is not a condition; see above.
- Relevance is judged against the question, not each individual answer. A passage that
  does not bear on the question can, rarely, still touch a tangential claim in one answer.
- Workbooks (`.xlsx`) carry a save timestamp, so regenerating one is not byte-identical
  even when its contents are. The candidates file and condition files are byte-identical
  on rerun.
