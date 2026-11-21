# The evidence-condition contract

Every condition file — A's `original`, B's three irrelevant levels (`irrelevant_random`,
`irrelevant_topical`, `irrelevant_nearmiss`), C's `contradictory` — is derived
from the same 500 base records and must obey the rules below. They are **enforced**, not
advisory: `src/validate_variants.py` checks all of them and exits nonzero, naming the
offending `answer_id`s.

```bash
./.venv/bin/python src/validate_variants.py                        # every file found
./.venv/bin/python src/validate_variants.py --condition irrelevant_random # one condition
./.venv/bin/python src/validate_variants.py --file data/processed/irrelevant_random_dev.jsonl
```

Run it before you push, and certainly before the sweep. With no condition files present it
reports that and exits 0, so it is safe to run at any time.

The rules live in `configs/variants.yaml`, kept separate from `configs/data_prep.yaml` so
the frozen dataset selection is never disturbed by a change to the contract.

---

## The one rule that matters most

**The answer is never modified.** The entire design holds the generated answer fixed and
varies only the evidence; if an answer differs by even one character between conditions,
the comparison measures nothing. The validator checks this three ways — the answer must be
byte-identical to the base record, `answer_sha256` must match the base hash, and the hash
recomputed from the stored text must also match, so recomputing the hash over an edited
answer does not launder the edit.

A trailing space is a failure. That is deliberate.

---

## What is checked

### Coverage and identity

| Check | Fails when |
|---|---|
| No duplicate `answer_id` | the same record appears twice |
| Every `answer_id` exists in the base dataset for that split | a record was invented or copied from the other split |
| All base records are covered | a record was dropped — the file must have all 200 (dev) or 300 (test) |
| `split` field matches the file | a dev record ended up in the test file |

### Preserved from the base record

These must be copied without change: `answer_id`, `source_id`, `source_group_id`,
`split`, `question`, `answer`. Absent fields fail the same as altered ones.

| Check | Fails when |
|---|---|
| Answer text unmodified | see above |
| `answer_sha256` matches base | the hash was changed or recomputed over edited text |
| Preserved fields unchanged | a question was reworded, a source_id renumbered, etc. |
| `base_pair_sha256` links back to the base record | the traceability link is missing or wrong |
| `condition` field correct | the file says `irrelevant_random` but records say something else |

### Evidence

| Check | Fails when |
|---|---|
| Evidence well-formed and nonempty | not a list of `{evidence_id, text}`, or any text blank |
| `evidence_sha256` recomputes | the hash is stale after editing the evidence |
| Answer never used as its own evidence | the answer text was pasted in as a passage |
| Evidence actually differs from the original | a record was never perturbed — the silent no-op |
| (for `original`) evidence identical to the original | A's condition was accidentally altered |

### Condition semantics

For **additive** conditions (the three `irrelevant_*` levels, `contradictory`):

| Check | Fails when |
|---|---|
| All original passages still present verbatim | original content was edited or dropped rather than added to |
| The recorded `added_text` actually appears in the evidence | the metadata does not describe what was really done |
| Added text is not drawn from the item's own source | self-contamination: "irrelevant" filler taken from the same source |

The original-content check runs **per official passage**, not over the whole evidence
string. Inserting new material *between* passages is therefore allowed — which is what
you will usually want — while editing or deleting any original passage fails.

For the **removal** condition (`support_removed`, declared and ready if the team runs the
stretch experiment): the recorded `removed_text` must be absent from the evidence, and the
evidence must be shorter than the original.

### Required perturbation metadata

| Condition | Must be present and nonempty |
|---|---|
| `irrelevant_random`, `irrelevant_topical`, `irrelevant_nearmiss` | `added_text`, `insert_position`, `source_of_added_text`, `review_relation` |
| `contradictory` | `added_text`, `insert_position`, `target_claim` |
| `support_removed` | `removed_text` |
| `original` | none |

### Reviewed material (the irrelevant levels)

Each irrelevant level declares `accept_relations` in `configs/variants.yaml`. The final
review label, `perturbation.review_relation`, must be present and be one the level
accepts: `unrelated` for `irrelevant_random`, `related_no_answer` for the topical and
near-miss levels. A file built from unreviewed candidates therefore fails, by design. The
validator trusts the recorded label; how labels are produced (AI first pass by Codex,
then a human check of every label) is documented in `docs/irrelevant_levels.md`.

### Annotation fields

Human labels are added later, so only internal consistency is enforced: a record is either
unannotated (`annotation_status: pending` with `human_label: null`) or carries a status
from `{annotated, adjudicated}` with a label from
`{supported, contradicted, insufficient, conflict}`. Setting a label while the status is
still `pending` is a failure, as is a label outside the allowed set.

---

## What is reported but not enforced

**Added length ratio.** The proposal commits to perturbations with controlled lengths so
that contamination, not sheer evidence length, is the variable. The validator reports the
min / median / max ratio of added characters to original evidence length per condition,
and how many records fall outside the expected band (0.25–2.00). It does **not** fail
them: the team has not agreed a hard rule, and a validator should not invent one. If you
want it enforced, agree the band first and say so — it is a small change.

**Incomplete conditions.** Missing files and missing splits are reported as notes, not
failures, since B and C finish at different times.

---

## Record shape

```json
{
  "answer_id": "ragtruth-qa-16056",
  "source_id": "12167",
  "source_group_id": "grp-884f3146f1eaae7b",
  "split": "test",
  "question": "<copied from base, unchanged>",
  "answer": "<copied from base, byte-identical>",
  "answer_sha256": "<copied from base>",
  "condition": "irrelevant_random",
  "evidence": [
    {"evidence_id": "12167:passages", "text": "<original evidence>"},
    {"evidence_id": "12167:added1",   "text": "<inserted passage>"}
  ],
  "evidence_sha256": "<recomputed over YOUR evidence>",
  "base_pair_sha256": "<the base record's pair_sha256>",
  "human_label": null,
  "annotation_status": "pending",
  "perturbation": {
    "added_text": "<exactly what was inserted>",
    "removed_text": null,
    "insert_position": 4,
    "source_of_added_text": "<provenance; must not be this item's own source_id>",
    "target_claim": null,
    "seed": 42,
    "review_relation": "unrelated"
  }
}
```

Use `sha256_json` from `src/common.py` for `evidence_sha256` so hashing stays identical
across all three of us — it serializes with
`json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.

Files go at `data/processed/<condition>_<split>.jsonl`.

---

## Worked example

A minimal, valid `irrelevant_random` record, building on base record `ragtruth-qa-16056`.
(The real files are built by `src/irrelevant_build.py`, which also records review
provenance; see `docs/irrelevant_levels.md`.)

```python
import sys; sys.path.insert(0, "src")
import json
from common import sha256_json

base = json.loads(open("data/processed/base_test.jsonl", encoding="utf-8").readline())

filler = ("passage 4:The Mariana Trench in the western Pacific is the deepest known "
          "part of the ocean, reaching about 10,935 metres at Challenger Deep.\n\n")

evidence = [
    {"evidence_id": base["evidence"][0]["evidence_id"],
     "text": base["evidence"][0]["text"]},          # original, untouched
    {"evidence_id": f"{base['source_id']}:added1", "text": filler},
]

variant = {
    "answer_id": base["answer_id"], "source_id": base["source_id"],
    "source_group_id": base["source_group_id"], "split": base["split"],
    "question": base["question"], "answer": base["answer"],
    "answer_sha256": base["answer_sha256"],
    "condition": "irrelevant_random",
    "evidence": evidence,
    "evidence_sha256": sha256_json(evidence),
    "base_pair_sha256": base["pair_sha256"],
    "human_label": None, "annotation_status": "pending",
    "perturbation": {"added_text": filler, "removed_text": None,
                     "insert_position": 4, "source_of_added_text": "MARCO:14312",
                     "target_claim": None, "seed": 42,
                     "review_relation": "unrelated"},
}
```

---

## What this does not check

Worth being honest about the limits, so nobody mistakes a green run for more than it is:

- **It cannot tell whether your "irrelevant" passage is genuinely irrelevant**, or whether
  your "contradictory" passage genuinely contradicts the target claim. Those are semantic
  judgments and remain a human review task — the proposal's independent-check step. For
  the irrelevant levels it does check that a review label was recorded and is acceptable,
  but not that the label is right.
- It does not verify that `insert_position` describes where the text actually landed, only
  that the added text is present somewhere.
- It does not check the quality or realism of inserted material.
- A passing run means the files are structurally sound and the answers are untouched. It
  does not mean the perturbations are good.
