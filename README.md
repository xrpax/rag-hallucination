# Evaluating Hallucination Detectors under Controlled Changes to Retrieved Evidence

CMSC 35200 team project — Pax Pan (coordinator), Shiqi Hu, Yiwen Chen.

The generated answer is held fixed and only the retrieved evidence is changed. We measure
how much each hallucination detector's accuracy degrades when evidence is perturbed.

**Current stage: 1 — shared base dataset. Complete and validated.**

---

## Quick start

```bash
# one-time: project-local environment (nothing is installed system-wide)
python3 -m venv .venv
./.venv/bin/python -m pip install -r requirements.txt

# fetch the official RAGTruth corpus, pinned to a recorded commit + checksum-verified
bash scripts/download_ragtruth.sh

# build and check the shared base dataset
./.venv/bin/python src/prepare_base_data.py  --config configs/data_prep.yaml
./.venv/bin/python src/validate_base_data.py --config configs/data_prep.yaml
./.venv/bin/python -m unittest discover -s tests -v
```

`prepare` is deterministic: same config and seed produce byte-identical files.
`validate` exits nonzero and names the offending `answer_id`s if anything is wrong.

## What exists so far

```
configs/data_prep.yaml        every rule that determines the selection
scripts/download_ragtruth.sh  pinned, checksum-verified download of the official corpus
src/common.py                 hashing, deterministic serialization, record construction
src/prepare_base_data.py      stage 1: build the shared base dataset
src/validate_base_data.py     stage 1: 49 independent checks over the written files
tests/test_base_data.py       37 tests: source isolation, determinism, text preservation
data/raw/ragtruth/            official corpus (not tracked in git)
data/processed/               base_{dev,test}.jsonl, original_{dev,test}.jsonl, manifest
data/review/                  blank human annotation sheet
reports/data_prep_report.md   full report: schema mapping, counts, decisions, handoff
```

## The shared dataset

| | dev | test |
|---|---|---|
| Responses | 200 | 300 |
| Unique sources | 170 | 140 |
| From official split | `train` | `test` |
| Officially hallucinated | 57 | 58 |

RAGTruth QA only (MARCO passages), commit `c103204b`. No source is shared between dev and
test. Answers and evidence are stored byte-identical to the official fields, with SHA-256
hashes over both.

## Working from the base dataset

Everyone starts from `data/processed/base_{dev,test}.jsonl` and writes their condition to a
separate file. Do not edit the base files and never modify the answer text — the design
depends on the answer being identical across conditions.

| Member | Condition | Output |
|---|---|---|
| A (Pax) | original evidence | `data/processed/original_{dev,test}.jsonl` ✅ done |
| B (Shiqi) | + irrelevant passages | `data/processed/irrelevant_{dev,test}.jsonl` |
| C (Yiwen) | + contradictory passages | `data/processed/contradictory_{dev,test}.jsonl` |

Section 9 of [reports/data_prep_report.md](reports/data_prep_report.md) gives the exact
record shape to emit, the fields to preserve, and the perturbation metadata to record.

Shareable version of that handoff (no repo access needed): <https://claude.ai/code/artifact/b8fc839a-2fbd-4b2f-bccf-726398af4196>
(source: `reports/handoff_page.html`)

## Open decisions

Two things need a team call before the main sweep — both are in
[reports/data_prep_report.md](reports/data_prep_report.md) §8:

1. **Refusal answers.** 68 of 500 records (13.6%) involve the "Unable to answer based on
   given passages" refusal. Perturbation conditions arguably do not mean the same thing for
   a refusal. Keep them as a reported subgroup, or pre-register their exclusion?
2. **Evidence chunking.** Whole answer + whole evidence exceeds DeBERTa's 512-token pair
   limit on roughly half the records; chunking by official passage boundaries drops that to
   ~2%. Needs deciding before thresholds are frozen.

The project is not yet a git repository — `git init` and the remote are the coordinator's
call. A `.gitignore` is ready.
