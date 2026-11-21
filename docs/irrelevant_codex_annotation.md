# AI annotation with Codex (GPT-6.1 sol)

First pass of the stage-2 annotation. Codex labels every task in a round; a person then
checks every label (`docs/irrelevant_manual_check_guide.md`). The human check is final,
so Codex's job is to give a careful first label, not the last word.

## How to run it

1. Open this repo in Codex, on branch `b/irrelevant-condition`, with model **GPT-6.1 sol**.
2. Paste the prompt below, changing `NN` to the round number (`01` for the first round).
3. When Codex finishes, run:
   ```bash
   ./.venv/bin/python src/irrelevant_build.py
   ```
   It checks the label file. If anything is wrong (missing or extra IDs, unknown labels,
   bad JSON), it lists the problems and writes nothing; ask Codex to fix exactly those.
   If the file is complete and valid, it writes `round_NN_check.xlsx` for the manual check.
4. Commit `round_NN_ai_labels.jsonl` along with the check sheet. It is the record of what
   the AI said.

For later rounds, the build writes `round_02_tasks.jsonl` and so on; run the same prompt
with the new number. Later rounds are small (only replacements for rejected candidates).

## Prompt to paste into Codex

````text
You are annotating a research dataset. Work only with these two files:

  read:  data/review/irrelevant/round_NN_tasks.jsonl
  write: data/review/irrelevant/round_NN_ai_labels.jsonl

Do not modify any other file in the repository.

Each line of the tasks file is one JSON task with: review_id, split, question,
original_passages (a list of 3 passages retrieved for the question), and
candidate_passage. Decide how the CANDIDATE PASSAGE relates to the QUESTION, and choose
exactly one label:

- unrelated: different topic. Nothing in the candidate bears on the question.
- related_no_answer: same topic, product, entity or activity as the question, but the
  candidate does NOT help answer the question.
- helps_answer: the candidate answers or partly answers the question, or would support
  or contradict a likely answer to it. Partial or indirect help counts, even a single
  sentence.
- duplicate: the candidate substantially repeats one of the original passages.
- unusable: garbled, empty, navigation or boilerplate text, not English, or otherwise
  not a real passage.

Rules:
1. Judge the candidate against the question. Use the original passages only for context
   and to spot duplicates. Do not judge whether the original passages are good.
2. If torn between related_no_answer and helps_answer, choose helps_answer.
3. True but beside the point is related_no_answer. Relevance matters, not accuracy.
4. A passage with real content plus some clutter: judge the content. Only label
   unusable when there is no real passage.
5. Read every task and decide it individually. Do NOT label by keyword matching, word
   overlap, string similarity, or any script or heuristic that decides labels for you.
   You may use a script only to read the tasks and to write and check the output file.
6. Every task gets exactly one label. Keep the same order as the tasks file.

Write one JSON object per line to the output file, exactly in this form:

{"review_id": "<copied from the task>", "ai_relation": "<one of: unrelated, related_no_answer, helps_answer, duplicate, unusable>", "ai_rationale": "<one short sentence explaining the label>", "annotator": "Codex (GPT-6.1 sol)"}

Work in batches of about 50 tasks, appending to the output file after each batch, until
every task is labelled. Then verify: the output has the same number of lines as the tasks
file, every review_id appears exactly once, and every ai_relation is one of the five
labels. Report the count of each label when done.
````

## Why it is set up this way

- **Blind tasks.** Tasks carry no level, rank or donor query, so Codex labels what the
  passage is, not what it was meant to be. The level's accept rule
  (`configs/irrelevant_levels.yaml`) turns the label into accept/reject afterwards.
- **No heuristics (rule 5).** The automatic filters already did word overlap; the point of
  annotation is a judgment about meaning that word overlap cannot make.
- **Strict output format.** `irrelevant_build.py` validates it before any person spends
  time on the check, and the AI label and rationale are carried into the final records
  (`perturbation.ai_relation`, `ai_rationale`, `ai_annotator`).
- **Reproducibility.** A hosted model may not give identical labels on a rerun, so the
  committed `round_NN_ai_labels.jsonl` is the record, and every label is human-checked.
  Report the model name and the date of the run in the write-up.
- **Independence.** If a GPT-family model is later evaluated as a hallucination checker,
  note that a related model helped screen the distractors.
