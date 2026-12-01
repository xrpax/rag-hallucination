# HHEM-2.1-Open detector (member C)

Status 2026-11-28: runs end to end on CPU; full dev scored in both settings. Test split
**not** run (waits for the pre-registration in `docs/analysis_plan.md`).

## Run it

```bash
./.venv/bin/pip install -r requirements-detectors.txt          # torch, transformers (pinned)
./.venv/bin/python src/run_hhem.py --run smoke --splits dev --limit 10       # ~1 min
./.venv/bin/python src/run_hhem.py --run dev_s1 --splits dev --premise chunk # S1, ~22 min
./.venv/bin/python src/run_hhem.py --run dev_s2 --splits dev --premise full  # S2, ~23 min
./.venv/bin/python scripts/hhem_dev_summary.py                               # provisional table
```

Outputs go to `outputs/hhem/<run>/` (git-ignored): `pairs.jsonl` (one raw score per
sentence × premise), `answers.jsonl` (sentence risks, answer risk), `meta.json` (model
revision, versions, settings, timing, git commit). Thresholds are **not** applied in the
runner; they are chosen afterwards from the saved scores, so changing the threshold rule
needs no rerun.

## Parameters

### HHEM-specific (fixed; no team decision needed)

| Parameter | Value | Why |
|---|---|---|
| Model | `vectara/hallucination_evaluation_model` (HHEM-2.1-Open, flan-t5-base, Apache-2.0) | Only open-weight HHEM; 2.3 is commercial-only |
| Revision | `de9a5e6ba9ba49531a022dba17e35ffeb2a6fad8` | Loading runs the repo's code (`trust_remote_code`), so it is pinned |
| Tokenizer | `google/flan-t5-base`, loaded unpinned by the model code (sha at setup `7bcac57…`) | Reproducibility risk to note; not controllable without patching the remote code |
| Input order | premise = evidence, hypothesis = answer sentence | HHEM is asymmetric; checked against the model card examples (exact match) |
| Prompt | built-in template | The model was trained with it |
| Output | P(consistent), 1 = supported | Checked against the model card |
| Truncation | none | No length cap in HHEM-2.1; proposal: "no input is silently truncated" |
| Precision / device | float32 / CPU | MPS crashes on macOS 14.3 + torch 2.15 |
| Batch size | 16 | Speed only: batch 1 vs 16 max abs diff 1.2e-6, 0 label changes; reruns identical |
| Seed | none needed | Inference is deterministic |

### Pipeline (must be the same for all four detectors; team decision)

Set in `configs/detectors.yaml`, implemented in the shared `src/detector_inputs.py`.

| Parameter | Current (provisional) | Options |
|---|---|---|
| Sentence split | `rule-v1`, nothing filtered (preambles such as "Sure!" are scored) | filter non-claim sentences |
| Chunking / premise | S1: one premise per passage; S2: all passages in one premise | S1 only, S2 only, both (proposed) |
| Aggregation | sentence risk = 1 − max over premises; answer risk = max over sentences | conflict-aware variant (optional, offline) |
| Threshold | not applied; chosen on dev `original`, frozen | criterion F1 (proposal) or balanced accuracy |
| Labels | official RAGTruth label used provisionally | annotation per the proposal |

## Provisional dev results (200 answers × 4 conditions)

Official labels, in-sample max-F1 threshold, no CIs; `contradictory` is all label 1, so its
F1 is not a robustness measure. G = officially clean answers predicted 0 on `original`;
U = hallucinated answers predicted 1 on `original`.

**S1 (per passage)**: AUROC on original 0.856, threshold 0.802, F1 0.798.

| Condition | Risk ↑ | Risk ↓ | Same | G 0→1 | U 1→0 |
|---|---|---|---|---|---|
| irrelevant_random | 0 | 4 | 196 | 0/78 | 0/81 |
| irrelevant_topical | 0 | 13 | 187 | 0/78 | 0/81 |
| contradictory | 0 | 37 | 163 | 0/78 | 2/81 |

**S2 (joint evidence)**: AUROC on original 0.885, threshold 0.725, F1 0.826.

| Condition | Risk ↑ | Risk ↓ | G 0→1 | U 1→0 |
|---|---|---|---|---|
| irrelevant_random | 81 | 119 | 3/82 | 4/83 |
| irrelevant_topical | 83 | 117 | 4/82 | 8/83 |
| contradictory | 67 | 133 | 1/82 | 9/83 |

Reading:
- S1: risk never rose in any of the 600 perturbed records, as the max-support aggregation
  implies. No conflict was caught (0/78).
- S2: with all passages in view, HHEM's scores move, but mostly down. It catches fewer
  conflicts than topical irrelevant passages trigger false alarms (1/82 vs 4/82, so Δflip
  is about −0.04), and the largest sentence-risk increase per contradictory answer has
  median 0.016. So the flat response is a detector limitation, not only an aggregation
  one.
- Open question: 37 contradictory records got *lower* risk in S1. The inserted passage
  probably reuses answer wording and is read as support for other sentences; worth
  inspecting examples.

Speed on an Apple M3 Pro CPU: S1 18 pairs/s (23,670 pairs), S2 4.5 pairs/s (6,312 pairs).
Test (300 answers) should take about 1.5× the dev time.
