# Base dataset preparation report

**Project:** Evaluating Hallucination Detectors under Controlled Changes to Retrieved Evidence
**Stage:** 1 — shared base dataset (member A)
**Prepared:** 2026-11-19 · seed 42 · all 49 validation checks passed

This report covers only the shared base dataset. No evidence perturbations were generated,
no detectors were run, no thresholds were tuned, and no human grounding labels were
assigned.

---

## 1. Summary

| | dev | test |
|---|---|---|
| Responses selected | **200** | **300** |
| Unique sources | 170 | 140 |
| Unique source content groups | 170 | 140 |
| Official split of origin | `train` | `test` |
| Officially annotated as hallucinated | 57 (28.5%) | 58 (19.3%) |
| Officially annotated as clean | 143 (71.5%) | 242 (80.7%) |

The full requested sample size was achieved. Both splits contain both official annotation
classes. No source, no source content group, no evidence string, and no answer–evidence
pair is shared between dev and test.

---

## 2. Official data source

| | |
|---|---|
| Dataset | RAGTruth — *A Hallucination Corpus for Developing Trustworthy Retrieval-Augmented Language Models* (Niu et al., ACL 2024) |
| Repository | https://github.com/ParticleMedia/RAGTruth |
| Commit | `c103204b9ce28d6bbad859304bf30de72b8ed8fe` (2024-12-02, repository HEAD at download) |
| License | MIT |
| Paper | https://arxiv.org/abs/2401.00396 |

Downloaded files, pinned to that commit:

| File | SHA-256 | Bytes |
|---|---|---|
| `data/raw/ragtruth/response.jsonl` | `e4c2e4ac24fff676d8984cc61c35d791612fadc58015335d97dd632375e18073` | 21,458,735 |
| `data/raw/ragtruth/source_info.jsonl` | `0dffc26ea9f3c1c3d7c7e8336b56ef1646e3cec876edffcca3c9c624d12d578b` | 15,117,971 |

Byte sizes match the sizes reported by the GitHub tree API for that commit. The raw files
are never modified; `scripts/download_ragtruth.sh` re-downloads and re-verifies them.

### 2.1 Schema mapping

Every field below was confirmed against the actual data, not assumed from the README.
The corpus holds 2,965 sources and 17,790 responses; the QA subset is 989 sources × 6
responses = 5,934 responses.

| Question asked | Answer found in the data |
|---|---|
| How are QA examples identified? | `source_info.jsonl` → `task_type == "QA"`. All 989 QA sources come from the MARCO corpus. Verified: `task_type` ∈ {QA: 989, Data2txt: 1033, Summary: 943}. |
| Where is the question? | `source_info.source_info.question` (a string). For QA, `source_info` is always a dict with exactly the keys `{question, passages}` — verified for all 989 QA sources. No question had to be reconstructed. |
| Where is the generated response? | `response.jsonl` → `response` (a string). |
| Where is the original evidence? | `source_info.source_info.passages` (a single string). This is distinct from `source_info.prompt`, which additionally contains task instructions. |
| How do responses link to their source? | `response.source_id` → `source_info.source_id`. Verified: 0 responses have an unresolvable `source_id`, and 0 sources have no responses. |
| Do multiple responses share a source? | **Yes.** Exactly 6 responses per QA source, one from each of gpt-3.5-turbo-0613, gpt-4-0613, llama-2-7b/13b/70b-chat, mistral-7B-instruct. This is why split isolation must be enforced at the source level, not the response level. |
| Where are official train/test assignments? | `response.split` ∈ {`train`, `test`}, stored per response. Verified: all 6 responses of a QA source always share the same split; **0 sources span both splits**. QA totals: 839 train sources (5,034 responses), 150 test sources (900 responses). |
| How are hallucination annotations represented? | `response.labels`: a list of word-level span dicts with keys `{start, end, text, label_type, implicit_true, due_to_null, meta}`. `label_type` ∈ {Evident Baseless Info, Subtle Baseless Info, Evident Conflict, Subtle Conflict}. Verified: all 2,927 QA spans have all 7 keys, all offsets are in range, and `response[start:end] == text` for every span. |

### 2.2 Does an empty `labels` list mean "no hallucination" or "not annotated"?

**It means annotated-and-clean.** This was the one ambiguity that could have silently
corrupted the reference metadata, so it was resolved by reproducing the official numbers
rather than by assumption:

- QA responses with a nonempty `labels` list: **1,724**.
- The official README's statistics table reports **1,724** "Hallucination Responses" for
  Question Answering.
- QA label spans in the data: **2,927**. The README reports **2,927** QA "Hallucination
  Spans".

Both figures reproduce exactly. If empty lists meant "not annotated", the counted total
would be a lower bound that happened to match the published figure for two independent
quantities, which is not credible. `official_has_hallucination` is therefore set to
`len(labels) > 0` for every record.

**This remains reference metadata only.** It is not a human label for our evidence
variants, and it must not be copied into `human_label`.

---

## 3. Eligibility and exclusions

Applied rules (all recorded in `configs/data_prep.yaml`):

1. `task_type == "QA"`
2. nonempty generated answer (after `strip()`)
3. nonempty evidence (after `strip()`)
4. `source_id` resolves in `source_info.jsonl`
5. `split` is one of the official values
6. nonempty question
7. source content group does not straddle official train and test

| Outcome | Count |
|---|---|
| Responses in `response.jsonl` | 17,790 |
| Excluded: not QA (Summary / Data2txt) | 11,856 |
| QA responses considered | 5,934 |
| Excluded: empty answer | 0 |
| Excluded: empty evidence | 0 |
| Excluded: empty question | 0 |
| Excluded: unresolvable source link | 0 |
| Excluded: unknown split | 0 |
| Excluded: cross-split content group | 0 |
| **Eligible — dev pool (official train)** | **5,034** |
| **Eligible — test pool (official test)** | **900** |

Both pools comfortably exceed their targets (200 and 300), so no feasibility shortfall
arose and no target was reduced.

### Rules deliberately NOT applied

- **No answer-length cutoff.** Lengths are recorded for feasibility analysis instead.
  Flag thresholds were set at 2,000 characters (answer) and 2,600 (evidence); **zero
  selected records exceeded either**, so nothing needed flagging. Note this differs from
  the earlier build-guide draft, which proposed a "≤ 100 NLI tokens" filter — no such
  agreed rule exists in the repository, so none was applied. Tokenizer limits are a
  detector-stage concern, and §7 below records the one number that matters there.
- **No filtering on response `quality`.** RAGTruth marks some responses
  `incorrect_refusal` or `truncated`. These are retained and reported (§7.1), because
  dropping them is an extra selection rule the team has not agreed to.
- **No filtering on hallucination status.** Both classes are sampled.
- **No filtering on ease of perturbation**, and no detector was consulted.

---

## 4. Sampling and split rules

- **Split policy.** Official `train` → project `dev`; official `test` → project `test`.
  No official test example is used for development and no training example is reassigned
  to test (both checked explicitly in validation). The original official split is retained
  in every record as `official_split`.
- **Seed.** 42, configurable via `sampling.seed` or `--seed`.
- **Method.** Uniform sampling without replacement, independently per pool.
- **Stable ordering.** Candidates are sorted by `(source_id, official_response_id)` with
  numeric identifiers compared numerically before sampling, so the result never depends on
  the order records appear in the raw files. A test shuffles the input and asserts the
  selection is unchanged.
- **No quotas.** No per-model quota, no per-source quota, no class rebalancing. Generating
  models still came out near-even by chance (dev 28–39 each; test 47–57 each).
- **No resampling.** The selection was run once per seed and never re-drawn in search of a
  preferred class balance.

Because sampling is uniform over responses and each source has up to 6 responses, a source
can contribute more than one response:

| Responses from one source | dev sources | test sources |
|---|---|---|
| 1 | 144 | 43 |
| 2 | 22 | 46 |
| 3 | 4 | 41 |
| 4 | 0 | 8 |
| 5 | 0 | 2 |

This is expected and is not leakage — all responses of a source stay inside one split. It
does mean observations are **clustered by source**, which is exactly why the analysis plan
calls for bootstrap resampling grouped by `source_id`. The test split concentrates 300
responses into 140 sources because only 150 QA sources exist in the official test split.

### Official annotation distribution, before and after sampling

| Pool | Before sampling | After sampling |
|---|---|---|
| dev (official train) | 1,564 / 5,034 hallucinated = 31.1% | 57 / 200 = 28.5% |
| test (official test) | 160 / 900 hallucinated = 17.8% | 58 / 300 = 19.3% |

Both selected rates sit close to their pool rates, as uniform sampling predicts. **Neither
split is single-class**, so no single-class flag was raised.

Official span types across the 500 selected records: Evident Baseless Info 105, Subtle
Baseless Info 66, Evident Conflict 23, Subtle Conflict 3.

---

## 5. Duplicate and leakage checks

| Check | Result |
|---|---|
| Distinct QA source contents (question + passages) | 989 of 989 — **no duplicate content under different source_ids** |
| Passages-only duplicate groups | 0 |
| Question-only duplicate groups | 0 |
| Content groups spanning official train and test | 0 |
| `source_id` shared between dev and test | 0 |
| `source_group_id` shared between dev and test | 0 |
| Identical evidence content across splits | 0 |
| Identical answer–evidence pair across splits | 0 |
| Duplicate answer–evidence pair anywhere in the dataset | 0 |

Leakage is checked on canonical source **content**, not just on `source_id`:
`source_group_id` is `"grp-" + sha256({question, passages})[:16]`, so identical content
published under two different source IDs would collapse into one group and be caught. In
this corpus no such duplicates exist, so groups map 1:1 onto source IDs — but the check is
in place and is unit-tested with a synthetic duplicate.

### Repeated answer text (reported, not removed)

One group of **17 records** shares the exact answer text
`"Unable to answer based on given passages."` — the refusal string the official QA prompt
instructs models to emit when the passages are insufficient. The group spans both splits
(7 dev, 10 test).

This is **not** treated as leakage and nothing was removed: the answers pair with entirely
different questions and evidence, so every `pair_sha256` remains unique. Identical short
answers to unrelated questions are a property of the corpus, not contamination. It does
raise a design question for the team — see §8.1.

---

## 6. Output format

### Files

| File | Contents |
|---|---|
| `data/processed/base_dev.jsonl` | 200 canonical dev records |
| `data/processed/base_test.jsonl` | 300 canonical test records |
| `data/processed/original_dev.jsonl` | the same dev records, condition `original` |
| `data/processed/original_test.jsonl` | the same test records, condition `original` |
| `data/processed/selection_manifest.json` | provenance: checksums, seed, config, selected IDs, distributions |
| `data/review/original_annotation.csv` | 500-row blank human annotation sheet |

### Record schema

```json
{
  "answer_id": "ragtruth-qa-16056",
  "official_response_id": "16056",
  "source_id": "12167",
  "source_group_id": "grp-884f3146f1eaae7b",
  "split": "test",
  "official_split": "test",
  "question": "how to do the skill moves on fifa 16 for xbox one",
  "answer": "<exact original generated answer>",
  "evidence": [{"evidence_id": "12167:passages", "text": "<exact original passages string>"}],
  "generating_model": "gpt-4-0613",
  "official_annotations": {
    "labels": [ /* official span dicts, verbatim */ ],
    "quality": "good", "temperature": 0.7,
    "n_spans": 1, "n_spans_implicit_true": 0,
    "label_type_counts": {"Evident Baseless Info": 1}
  },
  "official_has_hallucination": true,
  "answer_sha256": "...", "evidence_sha256": "...", "pair_sha256": "...",
  "answer_char_count": 294, "evidence_char_count": 865,
  "official_task_type": "QA", "official_source_corpus": "MARCO",
  "official_passage_offsets": [
    {"index": 1, "declared_number": 1, "marker": "passage 1:",
     "marker_start": 0, "text_start": 10, "text_end": 304}
  ]
}
```

`official_annotations` preserves the official span list verbatim; `n_spans`,
`n_spans_implicit_true` and `label_type_counts` are additive conveniences, not
replacements. Nothing from the official annotation was discarded.

### Identifiers

`answer_id = "ragtruth-qa-" + official_response_id`. Derived from a stable official
identifier — not a random UUID, not a row number — so it is identical across reruns and
across machines. A unit test asserts stability.

### Evidence handling — a decision worth knowing about

RAGTruth QA supplies evidence as **one string** (`source_info.passages`), so it is stored
as **one evidence item**, verbatim. It was not split into chunks.

That string does contain official `passage N:` markers — exactly 3 per source, numbered
sequentially, the first always at position 0 (verified for all 989 QA sources). Rather
than either ignoring that structure or committing the team to a chunking scheme at this
stage, the record carries `official_passage_offsets`: character offsets into the evidence
text. B and C can insert passages at genuine document boundaries without re-parsing
anything, and whoever builds the detectors can still choose their own chunking later. The
offsets are derived metadata — a unit test asserts they reconstruct the original string
exactly.

Prompt instructions are excluded from evidence. This is safe because the official schema
separates them: `passages` is a separate field, and it appears verbatim inside `prompt`
for all 989 QA sources (checked), so dropping `prompt` removes only the instruction
wrapper, never evidence.

### Hash serialization

- Algorithm SHA-256; all strings encoded UTF-8.
- `answer_sha256` = hash of the answer string.
- `evidence_sha256` = hash of the evidence array under
  `json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))`.
- `pair_sha256` = same serialization applied to `{"answer": ..., "evidence": [...]}`.

`sort_keys` makes object key order irrelevant; JSON arrays preserve order, so evidence
ordering is part of the hash. Validation recomputes all three from the stored text.

---

## 7. Length summaries

Characters, over the selected records:

| Split | field | min | p50 | p90 | p99 | max | mean |
|---|---|---|---|---|---|---|---|
| dev | answer | 41 | 665 | 1,166 | 1,585 | 1,639 | 711.6 |
| dev | evidence | 527 | 1,422 | 1,967 | 2,205 | 2,462 | 1,375.4 |
| test | answer | 41 | 647 | 1,093 | 1,710 | 1,920 | 663.5 |
| test | evidence | 739 | 1,243 | 1,935 | 2,347 | 2,405 | 1,351.3 |

For the whole QA subset the extremes are slightly wider (answer max 2,338; evidence max
2,804), so nothing pathological was excluded by chance.

**Feasibility note for the detector stage.** Using a ~4-characters-per-token proxy, a
512-token pair budget corresponds to roughly 2,048 characters. Measured over the selected
records:

| Pairing | over ~512 tokens |
|---|---|
| whole answer + **whole** evidence | dev 104/200 (52%), test 133/300 (44%) |
| whole answer + **one** official passage | dev 15/600 (2%), test 20/900 (2%) |

So feeding the whole evidence string to DeBERTa-v3 as a single premise would hit the
512-token pair limit on **roughly half of all records**, whereas chunking by the official
passage boundaries brings it down to about 2%. Longest selected pair: 3,937 characters.

This is a detector-stage decision, not a data filter, and nothing was excluded on account
of it — but it should not be discovered in Week 2. It also has a direct bearing on the
proposal's framing: whatever "passage-level" means operationally, it cannot mean "the
entire evidence string in one forward pass" without truncation on half the data, and the
proposal commits to no silent truncation. The character proxy is approximate; confirm with
the real tokenizer before fixing the detector design.

### 7.1 Response quality composition

| Split | good | incorrect_refusal | truncated |
|---|---|---|---|
| dev | 194 | 6 | 0 |
| test | 289 | 10 | 1 |

Retained deliberately; see §8.1.

---

## 8. Limitations and open decisions

### 8.1 Refusal answers — needs a team decision

17 selected records (3.4%) are exact refusals, and a further 51 contain the refusal string
inside a longer answer — **68 of 500 records (13.6%) involve refusal language**.

Why it matters for this experiment specifically: our design holds the answer fixed and
perturbs the evidence. For a refusal, the perturbation conditions do not mean what they
mean elsewhere. "Support removed" from an answer that already asserts nothing is close to
a no-op; "contradictory evidence" has no claim to contradict. These items may therefore
dilute the measured effect in both H1 and H2.

I did **not** filter them, because excluding them is a selection rule the team has not
agreed to and would mean filtering on anticipated experimental behaviour — exactly what
the stage-1 brief rules out. The defensible options, for the team to choose:

1. Keep them and report refusal vs non-refusal as a planned subgroup (my recommendation —
   costs nothing now, and the subgroup split can be decided before test scores are seen).
2. Pre-register their exclusion as an explicit, documented eligibility rule, then re-run
   preparation. One config change and one command.

Either way the decision must be made **before** the main sweep, and recorded.

### 8.2 `implicit_true` spans

26 selected records carry official labels where *every* span is marked `implicit_true` —
meaning the span is factually correct but not stated in the retrieved context. RAGTruth
counts these as hallucination responses, and `official_has_hallucination` follows that
convention. Under our own grounding policy they are also "not fully supported by the
evidence", so the two notions agree here — but annotators should be told this explicitly
when the labelling guideline is written, since "true but unsupported" is the single most
likely source of annotator disagreement.

### 8.3 Source clustering in the test split

300 test responses come from only 140 sources (the official QA test split has just 150
sources), with up to 5 responses per source. Effective sample size is below 300 for any
source-level inference. The planned source-grouped bootstrap handles this correctly, but
per-item confidence intervals computed as if observations were independent would be too
narrow.

### 8.4 No version control yet

The project is not a git repository, so `code_revision` is `null` in the manifest. I did
not run `git init` — creating the repository under the right account and remote is the
coordinator's call. A `.gitignore` is in place and ready. Once initialised, re-running
preparation will populate `code_revision` automatically.

### 8.5 Scope boundaries honoured

No perturbations were generated, no detectors run, no thresholds tuned, and no human
grounding labels assigned. `human_label` is `null` and `annotation_status` is `pending` on
every original-condition record. Original evidence is **not** assumed to be grounded —
that is a question for the annotators, not a default.

---

## 9. Handoff to B and C

**Use `data/processed/base_dev.jsonl` and `data/processed/base_test.jsonl`** as the single
shared input. Do not re-derive the selection from the raw corpus, and do not edit these
files.

Preserve unchanged on every record you emit:

`answer_id` · `source_id` · `source_group_id` · `split` · `question` · `answer` ·
the original evidence text

Write your condition to a **separate file** — suggested names
`data/processed/irrelevant_{dev,test}.jsonl` (B) and
`data/processed/contradictory_{dev,test}.jsonl` (C) — mirroring the original-condition
shape, with:

```json
{
  "answer_id": "ragtruth-qa-16056",
  "condition": "irrelevant",
  "evidence": [ /* the perturbed evidence */ ],
  "human_label": null,
  "annotation_status": "pending",
  "perturbation": {
    "added_text": "...",            // exactly what was inserted
    "removed_text": null,           // exactly what was deleted, if anything
    "insert_position": 2,           // where, in official passage terms
    "source_of_added_text": "...",  // provenance of inserted material
    "target_claim": "...",          // for contradictions: the claim being negated
    "seed": 42
  },
  "base_pair_sha256": "<pair_sha256 copied from the base record>",
  "evidence_sha256": "<recomputed over YOUR evidence>"
}
```

Three things that will save rework:

- **Never modify the answer.** The whole design rests on the answer being byte-identical
  across conditions. Copy `answer_sha256` from the base record and assert it still matches.
- **Use `official_passage_offsets`** to insert at real document boundaries instead of
  re-parsing the passages string.
- **Keep `pair_sha256` from the base record** as `base_pair_sha256` so every variant can be
  traced to its original, and recompute `evidence_sha256` over your own evidence using the
  helpers in `src/common.py` (`sha256_json`) so hashing stays consistent across members.

**The contract above is enforced, not advisory.** Run
`./.venv/bin/python src/validate_variants.py` before pushing a condition file: it checks
coverage, that the answer is byte-identical to the base record, that original passages
survive intact, that the recorded perturbation metadata matches what was actually done,
and more. It exits nonzero and names the offending `answer_id`s. Every rule it enforces is
listed in [docs/variant_contract.md](../docs/variant_contract.md).

`data/review/original_annotation.csv` is the blank annotation sheet for the original
condition, with official hallucination labels withheld so annotators judge independently.
The labelling guideline itself (what counts as `supported` / `contradicted` /
`insufficient` / `conflict`, with a worked example each) is **not yet written** — it is a
Week-2 item and a prerequisite for annotation starting.

---

## 10. Commands

```bash
# 0. one-time environment (project-local, nothing installed system-wide)
python3 -m venv .venv && ./.venv/bin/python -m pip install -r requirements.txt

# 1. fetch the official dataset, pinned to the recorded commit, with checksum verification
bash scripts/download_ragtruth.sh

# 2. prepare the dataset
./.venv/bin/python src/prepare_base_data.py --config configs/data_prep.yaml

# 3. validate it (exits nonzero and names the offending IDs on any failure)
./.venv/bin/python src/validate_base_data.py --config configs/data_prep.yaml

# 4. validate any evidence-condition files (A's original, B's irrelevant, C's contradictory)
./.venv/bin/python src/validate_variants.py --config configs/variants.yaml

# 5. tests
./.venv/bin/python -m unittest discover -s tests -v

# check pool feasibility without writing any dataset files
./.venv/bin/python src/prepare_base_data.py --config configs/data_prep.yaml --inspect-only
```

**Reproducing the selection.** Steps 1–2 with an unmodified `configs/data_prep.yaml`
regenerate byte-identical files; this was verified by re-running and comparing SHA-256
digests. To reproduce a different draw, change `sampling.seed` or pass `--seed N`.

Expected output digests (seed 42):

| File | SHA-256 |
|---|---|
| `base_dev.jsonl` | `2d85746b2de8d268fc0a3eaab8df395a18ef3d170d6e384f74cbaae0a4ece749` |
| `base_test.jsonl` | `4a7feb6b4f1d15b2063946789a85a02badf55c03b994da040a40622e5aafda99` |
| `original_dev.jsonl` | `e25d9fb4f293fcad2a458760c73e821c14381c68c564ffb2dbf6de07e48de76f` |
| `original_test.jsonl` | `e92f5048e7bf014c989c392ae4f23fb64244e8ed99fca2675bb8eb68c2aadffc` |
| `original_annotation.csv` | `2ca09fb6225c85d2962ad2241169b418d8b5aad83052a4d616371d554c568c02` |

---

## 11. Validation status

`src/validate_base_data.py` re-reads every written file and re-reads the official raw
corpus to confirm stored text is byte-identical to the original fields. **All 49 checks
pass.**

Covered: exact counts (200/300, one original record per base record); `answer_id`
uniqueness; no official response selected twice; no `source_group_id`, `source_id`,
evidence string, or answer–evidence pair shared across splits; required fields present and
correctly typed; answers and evidence nonempty; split policy respected in both directions;
answer, evidence, question, model and official annotations byte-identical to the raw files;
all three hashes and both character counts recompute; passage offsets align with the stored
text; the answer is never its own evidence; original-condition content identical to base
content with evidence unshuffled, `human_label` null and `annotation_status` pending; the
review CSV has one row per record, the exact specified columns, empty annotation fields, no
leaked official labels, and a deterministic evidence rendering; the manifest's recorded
selection matches the written files.

The validator was itself tested against four deliberately corrupted copies (edited answer
text, injected cross-split leakage, a pre-filled annotation cell, a dropped record) made in
a scratch directory. Each was caught, named by ID, and exited nonzero. The real dataset was
not touched during those tests.

Repeated answer text is reported as information rather than treated as a failure, per §5.
