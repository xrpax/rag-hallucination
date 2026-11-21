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
checked by a human (and proofread by an LLM) to make sure it does not help answer the
question. That check is what makes the harder levels usable: without it, many "near-miss"
passages actually answer the question.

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
"answers the question", which is why human review decides.

**Near-miss fallback.** For 6 of 313 sources, every unused passage answers the question,
so no genuine same-question near-miss exists. Those sources, and any whose same-question
candidates are all rejected in review, draw from the most similar *other* queries instead.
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

## Workflow

```bash
# once: data needed only to regenerate candidates
bash scripts/download_ragtruth.sh
bash scripts/download_msmarco.sh

# 1. candidates + round-1 review workbook (already done and committed)
./.venv/bin/python src/irrelevant_candidates.py

# 2. label data/review/irrelevant/round_01.xlsx   (docs/irrelevant_review_guide.md)
# 3. resolve labels: issues round_02.xlsx for rejected items; repeat 2-3 until done
./.venv/bin/python src/irrelevant_build.py

# 4. LLM proofread of accepted labels; disagreements -> judge/adjudication_NN.xlsx
./.venv/bin/python src/irrelevant_llm_judge.py
# 5. adjudicate disagreements, then rebuild -> final condition files
./.venv/bin/python src/irrelevant_build.py

# 6. contract check
./.venv/bin/python src/validate_variants.py
```

`irrelevant_build.py` refuses to write the condition files until every item has an
accepted passage, and exits 1 while work remains. `--status-only` reports without writing;
`--draft` builds from unreviewed rank-1 candidates into `data/stage2/draft/` (gitignored)
for pipeline testing only. Draft files fail the validator because they have no review
label, on purpose.

## The LLM judge

- **Role:** proofreader, not decision-maker. It labels every accepted candidate with the
  same five labels; agreement confirms the human, disagreement goes to a human
  adjudicator. Final label = adjudicated if adjudicated, otherwise the reviewer's.
- **Model:** `qwen2.5:7b-instruct` via [Ollama](https://ollama.com), running locally.
  Temperature 0, seed 42, JSON output, prompt in `configs/prompts/irrelevant_judge.txt`.
- **Reproducibility:** every result stores the model digest, the prompt's SHA-256, the
  options and the raw response (`data/review/irrelevant/judge/results.jsonl`). Rerunning
  reuses results for an unchanged candidate, model digest and prompt. Identical output is
  guaranteed on the same machine and Ollama version; across machines a few borderline
  labels can differ, which is why the committed results file is the record.
- **Independence:** the judge model must not be one of the hallucination checkers
  evaluated later, or screening would bias that checker. Choose the checkers accordingly
  or change `llm_judge.model`.
- **Setup:** install Ollama, then `ollama pull qwen2.5:7b-instruct` (~4.7 GB). About
  5–15 seconds per candidate on an M-series Mac, so roughly 1–4 hours for ~940 accepted
  candidates. `--limit 20` tries a few first.

## What each record carries

On top of the shared contract fields (`docs/variant_contract.md`), `perturbation` has:
`noise_level`, `review_id`, `candidate_rank`, `donor_query_id`, `donor_query`,
`donor_passage_index`, `nearmiss_tier`, `auto_answer_coverage`,
`auto_question_overlap_words`, `review_relation` (final label), `human_relation`,
`reviewer`, `review_round`, `judge_relation`, `judge_model`, `judge_model_digest`,
`adjudicated_relation`, and `review_status` (`human_reviewed`, `judge_agreed`,
`adjudicated` or `judge_disagreed_unadjudicated`).

## Limitations

- Human review is one reviewer per row by default. If time allows, double-label a sample
  (for example 100 rows) and report agreement. The judge is a partial substitute.
- Relevance is judged against the question, not each individual answer. A passage that
  does not bear on the question can, rarely, still touch a tangential claim in one answer.
- Workbooks (`.xlsx`) carry a save timestamp, so regenerating one is not byte-identical
  even when its contents are. The candidates file and condition files are byte-identical
  on rerun.
