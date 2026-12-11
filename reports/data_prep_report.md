# Base dataset preparation report

**Project:** Evaluating Hallucination Detectors under Controlled Changes to Retrieved Evidence
**Stage:** 1 — shared base dataset (member A)
**Prepared:** 2026-11-19 · seed 42 · **revised 2026-11-21** (balanced classes, pure
refusals excluded — see §0) · all 52 validation checks passed

This report covers only the shared base dataset. No evidence perturbations were generated,
no detectors were run, no thresholds were tuned, and no human grounding labels were
assigned.

---

## 0. Revision of 2026-11-21 — balanced classes, pure refusals excluded

Proposed by member B (Shiqi) on branch `b/irrelevant-condition`; needs team sign-off
before merging, because it changes the shared dataset every condition is built from.
Two rules were added to `configs/data_prep.yaml`; everything else is unchanged.

1. **Pure refusals excluded.** An answer that is nothing but a refusal ("Unable to answer
   based on given passages.") makes no claim, so no evidence perturbation can change
   whether it is supported; such items only dilute the measured effect (former §8.1).
   236 QA responses are excluded this way. Answers that refuse *and explain* stay — they
   make checkable claims about the evidence, and some are officially hallucinated.
2. **Stratified sampling on the official hallucination indicator.** dev 100 hallucinated
   + 100 clean, test 150 + 150. Under uniform sampling only 58 test records were
   hallucinated, too few to measure detector miss rates under perturbation with useful
   precision.

Consequences, all of which are reflected in the sections below:

- **All 500 records were re-drawn.** Every file digest changed (§10). Any condition file
  built on the previous version must be rebuilt.
- **Prevalence is now 50%, not the natural ~20–30%.** AUROC, balanced accuracy and
  per-class flip rates are unaffected. Precision, F1 and plain accuracy are not
  comparable to real-world rates unless reweighted; report them with that caveat.
- **The test hallucinated stratum is nearly exhausted:** 150 of the 160 eligible
  hallucinated test responses are used. This is the hard ceiling on test-set balance.
- **Generating models are no longer near-even**, because hallucination rates differ by
  model (llama-2-7b-chat hallucinates most and is now the largest group). See §4.

---

## 1. Summary

| | dev | test |
|---|---|---|
| Responses selected | **200** | **300** |
| Unique sources | 180 | 133 |
| Unique source content groups | 180 | 133 |
| Official split of origin | `train` | `test` |
| Officially annotated as hallucinated | **100 (50%)** | **150 (50%)** |
| Officially annotated as clean | **100 (50%)** | **150 (50%)** |
| Pure refusals | 0 (excluded) | 0 (excluded) |

The full requested sample size and the exact per-class targets were achieved. No source, no source content group, no evidence string, and no answer–evidence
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
8. **not a pure refusal** (added 2026-11-21): the whole answer, after lowercasing,
   collapsing whitespace and dropping a trailing "." or "!", is not one of
   `eligibility.pure_refusal_texts` — RAGTruth's instructed refusal
   `"Unable to answer based on given passages."` and its one reworded variant in the QA
   corpus, `"I am unable to answer the question based on the given passages."`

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
| Excluded: pure refusal | 236 (dev pool 210, test pool 26) |
| **Eligible — dev pool (official train)** | **4,824** (1,564 hallucinated / 3,260 clean) |
| **Eligible — test pool (official test)** | **874** (160 hallucinated / 714 clean) |

Every stratum meets its target (dev 100/100, test 150/150), so no feasibility shortfall
arose and no target was reduced. The binding constraint is the test hallucinated stratum:
160 eligible for 150 required. `prepare_base_data.py` checks each stratum separately and
exits with a feasibility report rather than shrinking a target.

**What counts as a pure refusal, and why the line is drawn there.** In the QA corpus 235
responses are exactly the instructed refusal string and one is the reworded variant above.
Many other responses contain refusal language but also explain ("The passages do not
mention X. Unable to answer based on given passages.") or answer partially before
refusing. Those are **kept**: they assert something about the evidence that a detector can
check, and RAGTruth labels some of them hallucinated. In the selected data, 63 records
(28 dev, 35 test) contain the refusal string inside a longer answer; 37 of them are
officially hallucinated.

### Rules deliberately NOT applied

- **No answer-length cutoff.** Lengths are recorded for feasibility analysis instead.
  Flag thresholds were set at 2,000 characters (answer) and 2,600 (evidence); **zero
  selected records exceeded either**, so nothing needed flagging. Note this differs from
  the earlier build-guide draft, which proposed a "≤ 100 NLI tokens" filter — no such
  agreed rule exists in the repository, so none was applied. Tokenizer limits are a
  detector-stage concern, and §7 below records the one number that matters there.
- **No filtering on response `quality`.** RAGTruth marks some responses
  `incorrect_refusal` or `truncated`. Pure refusals are removed by their *text* (rule 8),
  which removes most `incorrect_refusal` items; the remaining non-pure ones, and
  `truncated` ones, are retained and reported (§7.1).
- **No filtering on hallucination status.** It is used for stratification (§4), not for
  exclusion.
- **No filtering on ease of perturbation**, and no detector was consulted.

---

## 4. Sampling and split rules

- **Split policy.** Official `train` → project `dev`; official `test` → project `test`.
  No official test example is used for development and no training example is reassigned
  to test (both checked explicitly in validation). The original official split is retained
  in every record as `official_split`.
- **Seed.** 42, configurable via `sampling.seed` or `--seed`.
- **Method.** Stratified on `official_has_hallucination` (revised 2026-11-21). Within each
  split, the eligible pool is divided into hallucinated and clean strata, each stratum is
  sorted by the stable key below, and one `random.Random(seed)` draws the hallucinated
  stratum first, then the clean stratum, uniformly without replacement, to the per-class
  targets in `targets.per_class`.
- **Stable ordering.** Candidates are sorted by `(source_id, official_response_id)` with
  numeric identifiers compared numerically before sampling, so the result never depends on
  the order records appear in the raw files. A test shuffles the input and asserts the
  selection is unchanged.
- **Class quota only.** The hallucinated/clean split is fixed by design; there is no
  per-model or per-source quota. Because hallucination rates differ by generating model,
  the model mix is no longer near-even: dev 23–47 per model, test 28–75 per model, with
  llama-2-7b-chat the largest group in both. Report per-model results with that in mind.
- **No resampling.** The selection was run once per seed and never re-drawn in search of a
  preferred outcome.

Because sampling is uniform over responses and each source has up to 6 responses, a source
can contribute more than one response:

| Responses from one source | dev sources | test sources |
|---|---|---|
| 1 | 161 | 39 |
| 2 | 18 | 43 |
| 3 | 1 | 32 |
| 4 | 0 | 16 |
| 5 | 0 | 3 |

This is expected and is not leakage — all responses of a source stay inside one split. It
does mean observations are **clustered by source**, which is exactly why the analysis plan
calls for bootstrap resampling grouped by `source_id`. The test split concentrates 300
responses into 133 sources because only 150 QA sources exist in the official test split,
and the near-exhausted hallucinated stratum concentrates further.

### Official annotation distribution, before and after sampling

| Pool | Before sampling | After sampling |
|---|---|---|
| dev (official train, refusals excluded) | 1,564 / 4,824 hallucinated = 32.4% | 100 / 200 = 50% |
| test (official test, refusals excluded) | 160 / 874 hallucinated = 18.3% | 150 / 300 = 50% |

The selected rates are 50% by construction (stratified sampling), well above the natural
pool rates. That is intended; see §0 for what it means for metrics.

Official span types across the 500 selected records: Evident Baseless Info 246, Subtle
Baseless Info 100, Evident Conflict 48, Subtle Conflict 6.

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

### Repeated answer text

**None.** In the previous version, the only repeated answer text was a group of 17
identical pure refusals; with pure refusals excluded, every answer in the dataset is
distinct. The validator still reports repeated answer text as information if it occurs.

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
| dev | answer | 55 | 765 | 1,191 | 1,622 | 1,748 | 779.9 |
| dev | evidence | 527 | 1,279 | 1,873 | 2,395 | 2,492 | 1,335.1 |
| test | answer | 118 | 699 | 1,200 | 1,879 | 1,920 | 753.0 |
| test | evidence | 739 | 1,321 | 1,935 | 2,405 | 2,405 | 1,374.7 |

For the whole QA subset the extremes are slightly wider (answer max 2,338; evidence max
2,804), so nothing pathological was excluded by chance.

**Feasibility note for the detector stage.** Using a ~4-characters-per-token proxy, a
512-token pair budget corresponds to roughly 2,048 characters. Measured over the selected
records:

| Pairing | over ~512 tokens |
|---|---|
| whole answer + **whole** evidence | dev 104/200 (52%), test 162/300 (54%) |
| whole answer + **one** official passage | dev 11/600 (2%), test 32/900 (4%) |

So feeding the whole evidence string to DeBERTa-v3 as a single premise would hit the
512-token pair limit on **roughly half of all records**, whereas chunking by the official
passage boundaries brings it down to 2–4%. Longest selected pair: 3,977 characters.
(Excluding the very short pure refusals raised the median answer length slightly.)

This is a detector-stage decision, not a data filter, and nothing was excluded on account
of it — but it should not be discovered in Week 2. It also has a direct bearing on the
proposal's framing: whatever "passage-level" means operationally, it cannot mean "the
entire evidence string in one forward pass" without truncation on half the data, and the
proposal commits to no silent truncation. The character proxy is approximate; confirm with
the real tokenizer before fixing the detector design.

### 7.1 Response quality composition

| Split | good | incorrect_refusal | truncated |
|---|---|---|---|
| dev | 199 | 0 | 1 |
| test | 299 | 1 | 0 |

Most `incorrect_refusal` items were pure refusals and are now excluded (§3, rule 8). The
one remaining is a refusal with an explanation, retained on purpose.

---

## 8. Limitations and open decisions

### 8.1 Refusal answers — resolved 2026-11-21 (pending team sign-off)

Originally an open decision: pure refusals assert nothing, so "support removed" is close
to a no-op for them and "contradictory evidence" has no claim to contradict, diluting the
measured effect in both H1 and H2. Option 2 above — pre-registered exclusion as an
explicit eligibility rule — was taken (§3, rule 8). The decision was made before any
detector was run or any score seen.

Refusals *with explanation* remain: 63 selected records (28 dev, 35 test) contain the
refusal string inside a longer answer. Reporting them as a subgroup remains an option for
the analysis.

### 8.2 `implicit_true` spans

42 selected records (19 dev, 23 test) carry official labels where *every* span is marked `implicit_true` —
meaning the span is factually correct but not stated in the retrieved context. RAGTruth
counts these as hallucination responses, and `official_has_hallucination` follows that
convention. Under our own grounding policy they are also "not fully supported by the
evidence", so the two notions agree here — but annotators should be told this explicitly
when the labelling guideline is written, since "true but unsupported" is the single most
likely source of annotator disagreement.

### 8.3 Source clustering in the test split

300 test responses come from only 133 sources (the official QA test split has just 150
sources), with up to 5 responses per source. Balancing makes this somewhat stronger: 150
of the 160 eligible hallucinated test responses are used, so they cluster in the sources
that have them. Effective sample size is below 300 for any
source-level inference. The planned source-grouped bootstrap handles this correctly, but
per-item confidence intervals computed as if observations were independent would be too
narrow.

### 8.4 Version control

Resolved: the project is at `github.com/xrpax/rag-hallucination`. `code_revision` in the
manifest records the commit checked out when preparation ran — for this revision, the
parent of the commit that introduces it, since files are written before they can be
committed.

### 8.4a Balanced prevalence is not natural prevalence

Both splits are 50% hallucinated by design. Threshold selection on dev should use a
prevalence-insensitive criterion (balanced accuracy / Youden's J), and any precision, F1
or accuracy reported on test must state the 50% prevalence or be reweighted to a natural
rate. AUROC and per-class flip rates need no adjustment.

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
python3 -m venv .venv && ./.venv/bin/python -m pip install -r requirements/requirements.txt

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
| `base_dev.jsonl` | `8c4be27eb124ed0572161ca42e0b019e5de8fca726ae872032c1918f1b59c36f` |
| `base_test.jsonl` | `0294a298b63e60b308c7a8fbaf86ad7f27d479b6f5e3e73deb071fc8d90b4586` |
| `original_dev.jsonl` | `ad339da0152846ab2c5fd4914762968303f0ffb46c770e69b35e67e42591149b` |
| `original_test.jsonl` | `09b057a46c88672cdcc1bd912fcfb3e8d8829036dbcbe749a1f80526c01e095d` |
| `original_annotation.csv` | `67e5251f065f1b97d543d6a317cf382719fae17319d0822861a65769cb10ae31` |

(Digests of the 2026-11-21 revision. The previous, unbalanced version's digests are in
git history.)

---

## 11. Validation status

`src/validate_base_data.py` re-reads every written file and re-reads the official raw
corpus to confirm stored text is byte-identical to the original fields. **All 52 checks
pass** (44 without the raw corpus present).

Covered: exact counts (200/300, one original record per base record); exact class
balance (dev 100/100, test 150/150) and no pure refusals (both added 2026-11-21); `answer_id`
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

The two checks added on 2026-11-21 were tested the same way: a scratch copy with one
answer replaced by the refusal string and one record's class flipped failed both, by name,
alongside the hash and text checks that also catch the edit.

Repeated answer text is reported as information rather than treated as a failure, per §5.
