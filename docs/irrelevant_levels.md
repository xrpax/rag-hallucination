# Stage 2 (member B): three levels of irrelevant evidence

Every base record gets one extra passage inserted into its evidence, at one of three
levels of relatedness to the question. The answer and the original passages never change,
so any change in a detector's verdict is caused by the inserted passage alone.

| Level | Inserted passage | What it tests |
|---|---|---|
| `irrelevant_random` | retrieved for an **unrelated** MS MARCO query | sensitivity to obvious clutter |
| `irrelevant_topical` | retrieved for a **similar but different** query | distraction by same-topic material |
| `irrelevant_nearmiss` | retrieved by Bing for **this exact question**, but RAGTruth did not use it | realistic retrieval noise that looks relevant |

The correct verdict is unchanged at every level, because every inserted passage is
annotated to make sure it does not help answer the question: Codex (GPT-6.1 sol) labels
each candidate first, then a person checks every label. That check is what makes the
harder levels usable: without it, many "near-miss" passages actually answer the question.

## Where the passages come from

All RAGTruth QA questions are MS MARCO queries, and MS MARCO stores about 10 passages that
Bing retrieved for each. RAGTruth used 3. So:

- **near-miss** uses the unused passages for the same query, a realistic model of a
  retriever returning on-topic passages that do not contain the answer;
- **topical** uses passages from the 200 most similar *other* MS MARCO queries (BM25 over
  query text), dropping paraphrases of the same question;
- **random** uses passages from 20,000 randomly sampled other queries.

Queries that are RAGTruth QA questions are excluded from the random and topical pools, so
no RAGTruth source's passages end up in another record. MS MARCO is pinned to a dataset
revision with checksums (`scripts/download_msmarco.sh`). The random and topical pools
serve dev and test alike, so the same outside passage can occasionally appear in a dev
and a test record. That is not leakage: these passages come from outside the 500-record
dataset and carry no labels.

## Automatic filters (candidate generation)

`configs/irrelevant_levels.yaml` holds every rule. In short:

- length 0.8–1.5× the source's mean passage length (near-miss: 0.5–2.0×, as its pool is
  only ~7 passages);
- `answer_coverage` (share of an answer's content words found in the passage, maximised
  over the answers sharing the source) capped at 0.10 / 0.20 / 0.25 for random / topical /
  near-miss;
- random: no content word shared with the question, nor between the two queries;
  topical: at least one shared topic word; near-miss: not a near-duplicate (Jaccard < 0.5)
  of a passage RAGTruth already used;
- no candidate offered at two levels for the same source; no passage containing a
  `passage N:` marker.

These are only a coarse first pass. Word overlap cannot tell "about the same topic" from
"answers the question", which is why annotation (AI first pass, human check) decides.

**Near-miss fallback.** For 6 of 313 sources, every unused passage answers the question,
so no genuine same-question near-miss exists. Those sources, and any whose same-question
candidates are all rejected in annotation, draw from the most similar *other* queries instead.
Each record says which in `perturbation.nearmiss_tier`. Report results with and without
the fallback tier if it ends up being a noticeable share.

## Shared design choices

- **One passage per record**, so evidence grows by about a third (3 → 4 passages).
- **Same slot at every level:** the insert position is drawn once per source and shared,
  so the three levels differ *only* in relatedness.
- **Same distractor for every response to a source**, as they already share the original
  evidence. The review unit is therefore (source, level): 313 × 3 = 939 items.
- **Markers renumbered 1–4** so the numbering does not reveal the inserted passage.
- **Same record shape as the base dataset** (one evidence item holding the full passages
  string), so detectors see identical structure across conditions.

## Annotation: AI first pass, then manual check

Each candidate gets one label describing how it relates to the question:
`unrelated`, `related_no_answer`, `helps_answer`, `duplicate` or `unusable`
(definitions in `configs/irrelevant_levels.yaml`). Each level accepts only some labels:

| Level | Accepted label | Anything else |
|---|---|---|
| random | `unrelated` | rejected → next-ranked candidate |
| topical | `related_no_answer` | rejected → next-ranked candidate |
| near-miss | `related_no_answer` | rejected → next-ranked candidate |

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

Round 1 has 939 tasks (313 sources × 3 levels). Later rounds hold only replacements.

## Workflow

```bash
# once: data needed only to regenerate candidates
bash scripts/download_ragtruth.sh
bash scripts/download_msmarco.sh

# 1. candidates + round-1 tasks (already done and committed)
./.venv/bin/python src/irrelevant_candidates.py

# 2. Codex labels data/review/irrelevant/round_01_tasks.jsonl
#    -> round_01_ai_labels.jsonl          (prompt: docs/irrelevant_codex_annotation.md)
# 3. validate AI labels -> round_01_check.xlsx
./.venv/bin/python src/irrelevant_build.py
# 4. manual check of round_01_check.xlsx   (docs/irrelevant_manual_check_guide.md)
# 5. resolve -> round_02_tasks.jsonl for rejected items; repeat 2-5 until done,
#    then the same command writes the six condition files
./.venv/bin/python src/irrelevant_build.py

# 6. contract check
./.venv/bin/python src/validate_variants.py
```

`irrelevant_build.py` does whatever step is possible on each run and exits 1 while work
remains (2 if an input file has problems, listed by line). `--status-only` reports without
writing; `--draft` builds from unannotated rank-1 candidates into `data/stage2/draft/`
(gitignored) for previewing only. Draft files fail the validator because they have no
annotation label, on purpose.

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
`donor_passage_index`, `nearmiss_tier`, `auto_answer_coverage`,
`auto_question_overlap_words`, `review_relation` (final label), `ai_relation`,
`ai_rationale`, `ai_annotator`, `human_check`, `corrected_relation`, `checker`,
`review_round`, and `review_status` (`ai_label_confirmed` or `ai_label_corrected`).

## Limitations

- Each AI label is checked by one person. If time allows, have a second person check a
  sample (for example 100 rows) and report agreement between the two checkers.
- Checking an existing label invites anchoring on it. The guide lists the AI's most likely
  mistakes to counter this, and the correction rate is reported.
- Relevance is judged against the question, not each individual answer. A passage that
  does not bear on the question can, rarely, still touch a tangential claim in one answer.
- Workbooks (`.xlsx`) carry a save timestamp, so regenerating one is not byte-identical
  even when its contents are. The candidates file and condition files are byte-identical
  on rerun.
