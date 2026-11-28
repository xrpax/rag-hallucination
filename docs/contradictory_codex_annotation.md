# AI annotation of contradictory passages with Codex (GPT-6.1 sol)

First pass of the contradictory-condition review, the same arrangement member B used
(`docs/irrelevant_codex_annotation.md`). Codex labels every passage; C then checks every
label in `round_NN_check.xlsx`; the human decision is final. The generator (Claude) and the
first-pass annotator (GPT) are different model families.

## How to run it

```bash
./.venv/bin/python src/contradictory_review.py tasks --round 1
codex exec -C . -s workspace-write -c model_provider=openai -m <GPT-6.1 sol model id> \
  "$(sed -n '/^````text$/,/^````$/p' docs/contradictory_codex_annotation.md | sed '1d;$d' | sed 's/NN/01/g')"
./.venv/bin/python src/contradictory_review.py check --round 1      # -> round_01_check.xlsx
```

Commit `round_NN_tasks.jsonl` and `round_NN_ai_labels.jsonl` with the check sheet: the
label file is the record of what the AI said.

## Prompt

````text
You are annotating a research dataset. Work only with these two files:

  read:  data/review/contradictory/round_NN_tasks.jsonl
  write: data/review/contradictory/round_NN_ai_labels.jsonl

Do not modify any other file in the repository.

Each line of the tasks file is one JSON task with: review_id, question, answer (an answer
written by a language model), target_claim (an exact quote from the answer),
original_passages (3 passages the answer was based on), and new_passage. Decide how the
NEW PASSAGE relates to the TARGET CLAIM and to the rest of the ANSWER, and choose exactly
one label:

- contradicts_target: the new passage asserts something that cannot be true at the same
  time as the target claim, and it contradicts nothing else in the answer.
- contradicts_target_and_other: it contradicts the target claim AND at least one other
  claim in the answer.
- contradicts_other_only: it does not contradict the target claim, but contradicts some
  other claim in the answer.
- no_conflict: the target claim and the new passage could both be true. Different,
  additional, more specific or vague information is NOT a contradiction.
- unnatural: it does conflict, but it does not read like an ordinary passage from a web
  page: it refers to other passages or sources, announces that it disagrees with
  something, or is implausible or garbled.

Rules:
1. Judge the new passage against the target claim and the answer. Use the original
   passages only for context. It is EXPECTED that the new passage disagrees with an
   original passage; that is not a reason to reject it.
2. Whether the new passage is true in the real world does not matter. Many are false
   on purpose.
3. If torn between contradicts_target and no_conflict, ask: could a careful reader accept
   both statements at once? If yes, choose no_conflict.
4. Read every task and decide it individually. Do NOT label by keyword matching, word
   overlap, string similarity, or any script or heuristic that decides labels for you.
   You may use a script only to read the tasks and to write and check the output file.
5. Every task gets exactly one label. Keep the same order as the tasks file.

Write one JSON object per line to the output file, exactly in this form:

{"review_id": "<copied from the task>", "ai_relation": "<one of: contradicts_target, contradicts_target_and_other, contradicts_other_only, no_conflict, unnatural>", "ai_rationale": "<one short sentence explaining the label>", "annotator": "Codex (GPT-6.1 sol)"}

Work in batches of about 50 tasks, appending to the output file after each batch, until
every task is labelled. Then verify: the output has the same number of lines as the tasks
file, every review_id appears exactly once, and every ai_relation is one of the five
labels. Report the count of each label when done.
````

## Why it is set up this way

- **Blind tasks**: no contradiction type, intended change, answer stratum or official
  label, so the label describes what the passage does.
- **Rule 1** prevents rejecting passages for doing exactly what the condition requires.
- **Strict output** is validated by `contradictory_review.py check` before any person
  spends time on it; the AI label and rationale are carried into the final records.
- A hosted model may not repeat its labels exactly, so the committed label file is the
  record. Report the model and run date in the write-up.
