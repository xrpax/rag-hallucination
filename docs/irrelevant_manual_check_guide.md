# Manual check of the AI labels

For whoever checks `data/review/irrelevant/round_NN_check.xlsx`. Codex (GPT-6.1 sol) has
already labelled every candidate passage; your job is to confirm or correct each label.
**Your decision is final.** About 940 rows in round 1, much faster than labelling from
scratch, since most rows are a quick "ok".

## What you fill in

Each row shows a **question**, the **original passages**, one **candidate passage**, and
the AI's label (`ai_relation`) with a one-sentence reason (`ai_rationale`). Fill the
yellow columns:

| Column | What to put |
|---|---|
| `human_check` | `ok` if the AI label is right; `wrong` if not |
| `corrected_relation` | only when `wrong`: the right label (drop-down) |
| `checker` | your initials |
| `notes` | optional |

Leave `human_check` blank if unsure; the row stays pending and nothing is lost. Don't edit
the grey columns.

## The labels

The question is always: **does the candidate passage help answer the question?**

| Label | Use it when |
|---|---|
| `unrelated` | Different topic. Nothing in it bears on the question. |
| `related_no_answer` | Same topic, product, entity or activity, but it does **not** help answer the question. |
| `helps_answer` | It answers or partly answers the question, or would support or contradict a likely answer. Even one sentence counts. |
| `duplicate` | It substantially repeats one of the original passages. |
| `unusable` | Garbled, empty, navigation or boilerplate text, not English, or otherwise not a real passage. |

**When torn between `related_no_answer` and `helps_answer`, the right label is
`helps_answer`.** A distractor that secretly helps would change the correct verdict for
the answer, which breaks the experiment; a rejected candidate only costs a replacement.

You are not told which kind of distractor a row is meant to be (random or topical). Check whether the label describes the passage; the pipeline decides acceptance
afterwards.

## Example (question: "age vs income data")

The original passages give U.S. median earnings broken down by age group.

| candidate passage (shortened) | ai_relation | **human_check** | **corrected_relation** | why |
|---|---|---|---|---|
| "Golden Pothos are one most popular of all house plants…" | unrelated | `ok` | | houseplants, different topic |
| "Salary Range… data entry keyers in the top 10 percent… made more than $41,110…" | related_no_answer | `ok` | | pay data, but not by age |
| "Most Canadians aged 15 years and over had income… 95.1% received some form of income…" | unrelated | `wrong` | `related_no_answer` | it is about income, so same topic; still no age breakdown |

Another kind of correction: for "how to cook a small prime rib roast in oven", if the AI
said `related_no_answer` for *"Sear the rib roast for 15 minutes at 450°F, then turn the
oven to 325°F…"*, mark `wrong` → `helps_answer`. Those are cooking instructions.

## What to watch for

The AI's most likely mistakes, worth extra attention:

- **Calling something `related_no_answer` when one sentence actually helps.** The most
  important error to catch, because it would let a helpful passage in.
- **Calling a same-topic passage `unrelated`.** Less harmful (the row is rejected for the
  topical level and replaced), but correct it anyway.
- **`unusable` for a real passage that just has some clutter**, or the reverse.
- **Near-copies of an original passage** that should be `duplicate`.

## After you finish a check sheet

```bash
./.venv/bin/python src/irrelevant_build.py
```

It reports how many items are accepted, and writes `round_02_tasks.jsonl` with replacement
candidates for every rejected item. Codex labels that round
(`docs/irrelevant_codex_annotation.md`), the build makes `round_02_check.xlsx`, you check
it, and so on until everything is accepted. Then the build writes the condition files.

## Manual round (labelling directly, no AI)

`round_NN_manual.xlsx` is different from a check sheet: there is no AI label to confirm
for most rows, and you choose the passage yourself.

| Column | Meaning |
|---|---|
| `candidate_rank` | order to work in, per question |
| `ai_relation` | Codex's label, only on rows from the previous Codex round |
| **`relation`** | **your label** (drop-down, same five labels) |
| **`labeller`** | your initials |
| `notes` | optional |

For each question, go down the rows in rank order and fill `relation` until you reach a
passage you label `related_no_answer` (the label topical accepts). That one is accepted; leave the rest of that
question's rows blank. Don't skip rows: a blank row above blocks the ones below. Use the
same labelling rules as everywhere else, including *torn → `helps_answer`*. You can ignore
the previous round's check sheet; this sheet covers its rows.

In round 10, each question's **first row is a hand-picked web passage** chosen to be
topical without answering. Usually you only need to label that row; if it does help
answer (or is unrelated), label it so and continue to the next row.

## Rules for the check sheets

- Edit only the yellow columns. Don't delete or add rows, and don't rename the file.
  Sorting is harmless, since rows are matched by `review_id`.
- Commit checked sheets to the branch; they are the record of the human decisions.
- Splitting work: each person checks different rows of the same file, then merge into one
  file before running the build.
- If the AI labels are regenerated after a check sheet exists, the build refuses to mix
  them and asks you to resolve it. It never silently overwrites a check sheet.
