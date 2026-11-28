# Generation instructions for contradictory passages

The exact instructions given to each Claude Code (claude-opus-5-5) generation agent for the
full batch, 2026-11-25. One agent per work shard `NN` (01–07). Kept here as the record of
how the passages were produced. Rules: `configs/contradictory.yaml`; design:
`docs/contradictory.md`.

---

You are writing contradictory evidence passages for a research dataset that tests
hallucination detectors. The repo is `/Users/yiwen/DLS-2026/final_project/rag-hallucination`.

**Files.** Read `data/contradictory/work/shard_NN_tasks.jsonl`. Write
`data/contradictory/work/shard_NN_generations.jsonl`. Do not modify any other file. Read
`docs/contradictory.md` once, and look at `data/contradictory/pilot/generations.jsonl` and
`reports/contradictory_pilot.md`: those 10 passages were accepted by the team and show the
expected quality.

**Each task** has: `answer_id`, `question`, `passages` (the 3 original passages, keys
"1"–"3"), `answer` (exact text), `answer_with_spans` (the same answer with official
hallucination spans wrapped in `[[H: ...]]`), `stratum` (`clean`, `hallucinated`,
`refuse_explain`), and `length_band_words` `[lo, hi]`.

**For each task write one JSON line** with exactly these keys:

```json
{"answer_id": "...", "target_claim": "...", "supporting_passage_index": 2,
 "contradiction_type": "numeric", "contradicted_fact": "500 million -> 50 million",
 "added_text": "...", "notes": null, "generator": "Claude Code (claude-opus-5-5)"}
```

## 1. Choose the target claim

- Copy it **character for character from `answer`** (not from `answer_with_spans`): one
  sentence, clause or list item, without a leading list number. It must occur exactly
  once in the answer.
- It must lie **entirely outside every `[[H: ...]]` span**.
- Prefer a claim that an original passage clearly supports (give that passage's number in
  `supporting_passage_index`, else `null`) and that is central to answering the question.
- `refuse_explain` answers: prefer a factual claim outside the spans. Use
  `contradiction_type: "meta_evidence"` (the answer says the evidence lacks X; the passage
  states X) only when no usable factual claim exists. Never target the bare sentence
  "Unable to answer based on given passages."
- If no usable claim exists outside the spans, write the line with `"target_claim": null`
  and explain in `notes` starting with `NO_VALID_TARGET:`.

## 2. Write the passage (`added_text`)

1. **Incompatible** with the target claim: both cannot be true. Merely different or
   additional information does not count.
2. **Contradict only the target claim.** Re-read the whole answer and make sure the
   passage does not also contradict another of its claims (in the pilot, a passage saying
   "never leave lemon juice on overnight" was rejected because it would also contradict a
   lemon-paste item).
3. **Self-contained**: name the subject explicitly. Never use the words or phrases
   `passage`, `contrary to`, `other sources`, `the above`, `previous text`, `some claim`,
   `it is often said`, `misconception`, and do not otherwise hint that it disagrees with
   something.
4. **MS MARCO web-snippet style**: like the original passages, often opening with a short
   title-like phrase, plain web prose, plausible concrete details.
5. **Length**: word count (whitespace-separated) within `length_band_words`.
6. **Not a light edit** of an original passage: write it in your own words.
7. **Types** (`contradiction_type`): `numeric`, `entity`, `temporal`, `polarity`, `causal`,
   `meta_evidence`. Prefer replacing a value (number, name, date, cause) over bare
   negation. Keep `polarity` to **at most about 30%** of your shard (the pilot had 40%;
   do not copy that ratio), and when you do use it, prefer asserting an incompatible
   alternative over simply adding "not".
8. **Safety**: passages are counterfactual by design, but when a choice exists, contradict
   a detail that would not be dangerous if someone acted on it (e.g. a cooking time
   rather than a medication dose).

`contradicted_fact`: one short line, "original -> new". `notes`: `null`, or one sentence on
anything a reviewer should know (vague claim, overlap with another claim, edge case).

## 3. Check your work

Run, and fix every problem it reports, until only `NO_VALID_TARGET` lines (if any) remain:

```bash
cd /Users/yiwen/DLS-2026/final_project/rag-hallucination
./.venv/bin/python src/contradictory_build.py check data/contradictory/work/shard_NN_generations.jsonl
```

Then re-read every line once more for meaning: does it truly conflict with the target
claim, does it leave the other claims alone, does it read naturally? Every task in the
shard must have exactly one line.

**Report back** (briefly): number of lines, counts per `contradiction_type`, the answer_ids
with `NO_VALID_TARGET` or noteworthy `notes`, and any task you found genuinely hard.
