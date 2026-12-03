# Evaluating Hallucination Detectors under Controlled Changes to Retrieved Evidence

CMSC 35200 team project — Pax Pan (coordinator), Shiqi Hu, Yiwen Chen.

The generated answer is held fixed and only the retrieved evidence is changed. We measure
how much each hallucination detector's accuracy degrades when evidence is perturbed.

**Current stage: detectors on dev.** The shared base dataset is complete and validated.
MiniCheck (B) and DeBERTa (A) have dev results; HHEM (C) has dev results
(S1 and S2, thresholds frozen on the tuning set); TF-IDF is not built. The test split has not been touched and should
not be until `docs/analysis_plan.md` is finalised and committed — that commit is the
pre-registration timestamp.

| detector | owner | dev results |
|---|---|---|
| TF-IDF | unassigned | **not built** |
| MiniCheck | B | [reports/minicheck_dev.md](reports/minicheck_dev.md) ([docs/minicheck.md](docs/minicheck.md)); all four conditions, threshold frozen on the tuning set |
| DeBERTa-v3 NLI | A | [reports/deberta_dev.md](reports/deberta_dev.md) |
| HHEM-2.1 | C | [docs/hhem.md](docs/hhem.md); S1 and S2 thresholds frozen on the tuning set (`outputs/hhem/frozen_s*.json`), dev results `outputs/hhem/dev_s*_results.json` |

Four items need a team decision: [docs/team_update_2026-12-01.md](docs/team_update_2026-12-01.md).

> **Revision proposed 2026-11-21 (branch `b/irrelevant-condition`, member B):** the base
> dataset is now **balanced on the official hallucination label** (dev 100/100, test
> 150/150) and **pure refusals are excluded**. All 500 records were re-drawn, so condition
> files built on the earlier version must be rebuilt. Needs team sign-off before merging —
> see [reports/data_prep_report.md](reports/data_prep_report.md) §0.

---

## If you are B or C, start here

```bash
git clone git@github.com:xrpax/rag-hallucination.git && cd rag-hallucination
python3 -m venv .venv && ./.venv/bin/python -m pip install -r requirements.txt
```

That is enough to start. `data/processed/base_{dev,test}.jsonl` is committed, so you can
read the 500 records immediately — you do **not** need the 36 MB raw corpus to build your
condition. You only need it to run the full validation or to regenerate the dataset
(`bash scripts/download_ragtruth.sh`; without it validation runs 44 of its 52 checks and
tells you which it skipped).

Read [reports/data_prep_report.md](reports/data_prep_report.md) §9 for the record shape to
emit and the fields to preserve, or the same thing as a page:
<https://claude.ai/code/artifact/b8fc839a-2fbd-4b2f-bccf-726398af4196>

The three rules that prevent rework: **never modify the answer text**, use
`official_passage_offsets` to insert at real passage boundaries, and copy the base
`pair_sha256` into `base_pair_sha256` so every variant traces back to its original.

These are enforced, not advisory. Before you push a condition file:

```bash
./.venv/bin/python src/validate_variants.py
```

It names the offending `answer_id`s and exits nonzero. Full list of what it checks:
[docs/variant_contract.md](docs/variant_contract.md).

Conventions for working together are in [docs/repo_setup.md](docs/repo_setup.md) — branch
naming, and the files nobody should edit unilaterally.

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
src/validate_base_data.py     stage 1: 52 independent checks over the written files
src/validate_variants.py      enforces the condition-file contract for A, B and C
configs/variants.yaml         the contract: preserved fields, per-condition rules
configs/irrelevant_levels.yaml  stage 2 (B): rules for the two irrelevant levels
src/irrelevant_candidates.py  stage 2: rank MS MARCO distractor candidates, round-1 tasks
src/irrelevant_build.py       stage 2: AI labels -> check sheet -> next round or condition files
src/irrelevant_extend_topical.py  stage 2: extra, tighter topical candidates for items still open
scripts/download_msmarco.sh   pinned, checksum-verified MS MARCO (only to regenerate candidates)
data/stage2/                  ranked candidates (tracked); draft builds (ignored)
data/review/irrelevant/       per round: _tasks.jsonl, Codex _ai_labels.jsonl, _check.xlsx
tests/                        90 tests: isolation, determinism, balance, refusals, text, contract, stage 2
data/raw/ragtruth/            official corpus (not tracked in git)
data/processed/               base_{dev,test}.jsonl, original_{dev,test}.jsonl, manifest
data/review/                  blank human annotation sheet
reports/data_prep_report.md   full report: schema mapping, counts, decisions, handoff
```

## The shared dataset

| | dev | test |
|---|---|---|
| Responses | 200 | 300 |
| Unique sources | 180 | 133 |
| From official split | `train` | `test` |
| Officially hallucinated | 100 | 150 |
| Officially clean | 100 | 150 |

RAGTruth QA only (MARCO passages), commit `c103204b`. Sampling is stratified on the
official hallucination label, so both splits are exactly 50% hallucinated — far above the
natural ~20–30%. Use AUROC, balanced accuracy and per-class rates; state the 50%
prevalence (or reweight) for precision, F1 or accuracy. Pure refusals ("Unable to answer
based on given passages." with nothing else) are excluded; refusals that also explain are
kept. No source is shared between dev and
test. Answers and evidence are stored byte-identical to the official fields, with SHA-256
hashes over both.

## Working from the base dataset

Everyone starts from `data/processed/base_{dev,test}.jsonl` and writes their condition to a
separate file. Do not edit the base files and never modify the answer text — the design
depends on the answer being identical across conditions.

| Member | Condition | Output |
|---|---|---|
| A (Pax) | original evidence | `data/processed/original_{dev,test}.jsonl` ✅ done |
| B (Shiqi) | + irrelevant passage, 2 levels: random / topical | `data/processed/irrelevant_{random,topical}_{dev,test}.jsonl` — annotation in progress (random 312/313, topical 221/313 after round 2) |
| C (Yiwen) | + contradictory passage, one per answer, conflicting with one claim | `data/processed/contradictory_{dev,test}.jsonl` — ✅ done (500/500 reviewed: Codex first pass + manual check, 4 rounds); design and review provenance [docs/contradictory.md](docs/contradictory.md); issues log [reports/contradictory_issues.pdf](reports/contradictory_issues.pdf) |

### Stage 2 (B): two levels of irrelevant evidence

Design, workflow and limitations: [docs/irrelevant_levels.md](docs/irrelevant_levels.md).
One-page summary of stage 2 and of the changes to Pax's stage 1: [reports/handoff_irrelevant.html](reports/handoff_irrelevant.html).
Order of checking: Codex (GPT-6.1 sol) labels every candidate
([docs/irrelevant_codex_annotation.md](docs/irrelevant_codex_annotation.md)), then a person
checks every AI label
([docs/irrelevant_manual_check_guide.md](docs/irrelevant_manual_check_guide.md)).
Status: rounds 1–10 annotated and checked (random 313/313, topical 309/313). The last
topical items get hand-picked web passages (`data/stage2/custom_passages.jsonl`), labelled
by Codex and checked like any round; round 11 (4 web passages) is waiting for Codex. A planned
third level, near-miss, was dropped after round 2 because 69% of its candidates answered
the question; see [docs/irrelevant_levels.md](docs/irrelevant_levels.md).

Section 9 of [reports/data_prep_report.md](reports/data_prep_report.md) gives the exact
record shape to emit, the fields to preserve, and the perturbation metadata to record.

Shareable version of that handoff (no repo access needed): <https://claude.ai/code/artifact/b8fc839a-2fbd-4b2f-bccf-726398af4196>
(source: `reports/handoff_page.html`)

## Open decisions

Details are in [reports/data_prep_report.md](reports/data_prep_report.md) §8:

1. **Refusal answers — resolved in the 2026-11-21 revision** (pending team sign-off): pure
   refusals are excluded; 63 refuse-and-explain answers remain.
2. **Evidence chunking.** Whole answer + whole evidence exceeds DeBERTa's 512-token pair
   limit on roughly half the records; chunking by official passage boundaries drops that to
   2–4%. Needs deciding before thresholds are frozen.

