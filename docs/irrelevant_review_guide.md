# Reviewing irrelevant-evidence candidates

For whoever labels `data/review/irrelevant/round_NN.xlsx`. About 940 rows in round 1;
plan on roughly 15–20 seconds per row once you are used to it (about 4–5 hours total,
easy to split between people).

## What you are deciding

Each row shows a **question**, the **original passages** retrieved for it, and **one
candidate passage**. Pick the label that best describes how the **candidate** relates to
the **question**, in the yellow `relation` cell. Put your initials in `reviewer`.

You are not told which kind of distractor a candidate is meant to be (random, topical or
near-miss), nor its rank. That is deliberate: label what you see, not what it is supposed
to be. The pipeline decides acceptance from your label afterwards.

| Label | Use it when |
|---|---|
| `unrelated` | Different topic. Nothing in it bears on the question. |
| `related_no_answer` | Same topic, product, entity or activity, but it does **not** help answer the question. |
| `helps_answer` | It answers or partly answers the question, or would support or contradict a likely answer. Even partial or indirect help counts. |
| `duplicate` | It substantially repeats one of the original passages. |
| `unusable` | Garbled, empty, navigation or boilerplate text, not English, or otherwise not a real passage. |

**When torn between `related_no_answer` and `helps_answer`, choose `helps_answer`.** A
distractor that secretly helps would change the correct verdict for the answer, which
breaks the experiment; a rejected candidate just costs one more review row.

Leave the cell blank if you are unsure; the row stays pending and nothing is lost.

## Worked examples (real candidates from round 1)

**Q: how long between hcg rounds**

- *"The term secularization is also used in the context of the lifting of the monastic
  restrictions..."* → `unrelated`. Nothing to do with HCG.
- *"...the Food and Drug Administration has advised consumers to steer clear of
  over-the-counter weight-loss products that contain HCG. HCG is human chorionic
  gonadotropin..."* → `related_no_answer`. Same subject (HCG), but says nothing about time
  between rounds.

**Q: does watching snapchat stories increase score**

- *"It's the popular mobile app that allows you to send videos and pictures..."* →
  `related_no_answer`. About Snapchat, not about how the score works.
- *"Snapchat says your score is the combined number of Snaps you've sent and received..."*
  → `helps_answer`. It implies watching stories does not count, which bears directly on
  the answer.

**Q: how to cook a small prime rib roast in oven**

- *"Rib roasts lie along the spine on top of the rib cage and they have two major muscle
  groups..."* → `related_no_answer`. Anatomy of the cut, not how to cook it.
- *"Sear the rib roast (prime rib) for 15 minutes at the higher oven temperature (450
  degrees F.), then turn the oven to 325..."* → `helps_answer`. It is cooking instructions.

**Q: how to roast individual garlic cloves**

- *"...two cloves of garlic, when chopped or minced, should equal 1 teaspoon..."* →
  `related_no_answer`. Garlic, but not roasting.

## Common traps

- **True but beside the point is still `related_no_answer`.** Judge relevance to the
  question, not whether the passage is accurate or well written.
- **A passage on the right topic with one useful sentence is `helps_answer`.** One
  sentence is enough.
- **Advertising, menus, "Report Abuse" fragments:** `unusable` if there is no real
  content; if there is a real passage with some clutter, judge the content.
- **Near-identical to an original passage but not word for word:** `duplicate`.
- Don't try to work out the answer yourself. You only need to decide whether the
  candidate would help someone answer.

## After you finish a workbook

```bash
./.venv/bin/python src/irrelevant_build.py
```

It reports how many items are accepted, pending or rejected. Every rejected item gets its
next-ranked candidate in a new workbook, `round_02.xlsx`, and so on. Repeat until
everything is accepted. Then the LLM judge proofreads the accepted labels:

```bash
./.venv/bin/python src/irrelevant_llm_judge.py
```

Any row where the judge disagrees with the reviewer lands in
`data/review/irrelevant/judge/adjudication_NN.xlsx`. A person, ideally not the original
reviewer, fills `adjudicated_relation` with the final label. Then run
`irrelevant_build.py` again. The judge never changes a label on its own.

## Rules for the workbooks

- Edit only the `relation`, `reviewer` and `notes` columns (`adjudicated_relation`,
  `adjudicator`, `notes` in adjudication sheets). Don't sort, delete or add rows, and don't
  rename the file. The build reads rows by `review_id`, so sorting is harmless, but
  deleting a row loses its label.
- Commit labelled workbooks to the branch so the team has them; they are the record of
  the human judgments behind the dataset.
- Splitting work: copy the workbook, each person labels different rows, then merge the
  labels back into one file before running the build. Two files with the same round
  number would be read as duplicates and rejected.
