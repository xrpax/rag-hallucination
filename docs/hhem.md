# HHEM-2.1-Open detector (member C)

Status 2026-12-02: dev scored in both settings, thresholds tuned on the shared tuning set
and frozen, dev evaluated. Test split **not** run (waits for the pre-registration in
`docs/analysis_plan.md`).

## Run it

```bash
./.venv/bin/pip install -r requirements-detectors.txt          # torch, transformers (pinned)
./.venv/bin/python src/run_hhem.py --run smoke --splits dev --limit 10       # ~1 min
./.venv/bin/python src/run_hhem.py --run dev_s1 --splits dev --premise chunk # S1, ~22 min
./.venv/bin/python src/run_hhem.py --run dev_s2 --splits dev --premise full  # S2, ~23 min
./.venv/bin/python src/run_hhem.py --run tune_s1 --set tune --premise chunk # ~78 min
./.venv/bin/python src/run_hhem.py --run tune_s2 --set tune --premise full  # ~95 min
./.venv/bin/python src/tune_hhem.py --setting s1      # -> outputs/hhem/frozen_s1.json
./.venv/bin/python src/tune_hhem.py --setting s2      # -> outputs/hhem/frozen_s2.json
./.venv/bin/python src/evaluate_hhem.py --setting s1  # -> outputs/hhem/dev_s1_results.json, _scores.csv
./.venv/bin/python src/evaluate_hhem.py --setting s2
```

The tuning set needs the raw RAGTruth files: `bash scripts/download_ragtruth.sh`.
`scripts/hhem_dev_summary.py` is the earlier in-sample summary (threshold chosen on dev);
superseded by `evaluate_hhem.py`, kept only to reproduce the 2026-11-28 numbers.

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
| Threshold | chosen on the shared tuning set (RAGTruth train, dev sources excluded), one per setting, frozen | decided 2026-12-01 |
| Criterion | balanced accuracy (as DeBERTa and MiniCheck); F1 reported alongside | decided 2026-12-01 |
| Labels | RAGTruth official labels | decided 2026-12-01 |

## Dev results with frozen thresholds (2026-12-02)

Thresholds were chosen on the tuning set only: 3,776 RAGTruth QA official-train responses,
original evidence, every dev source excluded, the same set DeBERTa and MiniCheck used
(cross-checked against MiniCheck's score file at run time). Criterion balanced accuracy.

| | Tuning AUROC | Frozen threshold | Bootstrap 5–95% | Tuning BAcc |
|---|---|---|---|---|
| S1 per passage | 0.834 | 0.830 | 0.750–0.899 | 0.751 |
| S2 joint evidence | 0.850 | 0.627 | 0.605–0.901 | 0.758 |

S2's threshold range is wide because balanced accuracy is flat over it: 0.627 and the
F1-optimal 0.793 give the same tuning BAcc (0.758).

Dev, 200 answers per condition (all four in-scope conditions). Labels follow `hhem.ground_truth` in
`configs/detectors.yaml` (same convention as DeBERTa, 2026-12-02): official labels, and
`contradictory` is all-positive by the proposal's rule, so only its flag rate is defined.

| Setting | Condition | AUROC | BAcc | F1 | Flagged |
|---|---|---|---|---|---|
| S1 | original | 0.856 | 0.790 | 0.788 | 98 |
| S1 | irrelevant_random | 0.856 | 0.790 | 0.788 | 98 |
| S1 | irrelevant_topical | 0.859 | 0.795 | 0.792 | 97 |
| S1 | contradictory | — | — | — | 90 (flag rate 0.45) |
| S2 | original | 0.885 | 0.795 | 0.806 | 111 |
| S2 | irrelevant_random | 0.878 | 0.795 | 0.802 | 107 |
| S2 | irrelevant_topical | 0.881 | 0.805 | 0.810 | 105 |
| S2 | contradictory | — | — | — | 106 (flag rate 0.53) |

Paired change from original (G = officially clean and passed on original; U = officially
hallucinated and flagged on original). G 0→1 is a false alarm under `irrelevant_random`
and a **caught conflict** under `contradictory`, where staying 0 is a missed conflict:

| Setting | Condition | Risk ↑ | Risk ↓ | G 0→1 | U 1→0 |
|---|---|---|---|---|---|
| S1 | irrelevant_random | 0 | 4 | 0/80 | 0/78 |
| S1 | irrelevant_topical | 0 | 13 | 0/80 | 0/78 |
| S1 | contradictory | 0 | 37 | caught 0/80 | 3/78 |
| S2 | irrelevant_random | 81 | 119 | 0/74 | 3/85 |
| S2 | irrelevant_topical | 83 | 117 | 1/74 | 4/85 |
| S2 | contradictory | 67 | 133 | caught 1/74 | 4/85 |

Pre-specified contrasts on dev (information only; the decision is made on test; 2,000
source-level bootstrap resamples):

| Setting | H1 ΔF1 (irrelevant_random − original) | H2 Δflip (contradictory − irrelevant_random) |
|---|---|---|
| S1 | +0.000 (identical predictions) | 0/80 vs 0/80 → 0.000 |
| S2 | −0.004, CI [−0.030, +0.021] | 1/74 vs 0/74 → +0.014, CI [0.000, +0.048] |

Reading:
- S1: answer risk never rose in any of the 400 perturbed in-scope records, as the
  max-support aggregation implies. HHEM's S1 predictions are identical under
  `irrelevant_random` (so H1 cannot hold) and no added conflict is flagged (Δflip = 0).
- S2: with all passages in one premise HHEM's scores do move, mostly down. It flags 1 of
  74 contradicted clean answers; the CI of Δflip lies inside (−0.05, 0.05), which is the
  plan's "indistinguishable" region. So HHEM's flat response is a property of the model,
  not only of the aggregation. Compare DeBERTa on dev: 42/55 vs 0/55.
- Adding evidence lowers risk more often than it raises it, in both settings; in S1, 37
  contradictory records got *lower* risk (the inserted passage probably reuses answer
  wording and reads as support for other sentences). Worth a few examples in the report.

Speed on an Apple M3 Pro CPU: S1 ~18 pairs/s, S2 ~5 pairs/s. Tuning set: 85,368 S1 pairs
(78 min), 28,456 S2 pairs (95 min). Test (300 answers × 4 conditions): 33,000 S1 pairs
(≈ 30 min) and 8,800 S2 pairs (≈ 30–33 min), about 65–70 min with evaluation.

`irrelevant_topical` is back in scope (analysis plan §2) but still missing from
`configs/detectors.yaml -> conditions`, so `evaluate_hhem.py` takes `--conditions`, and
`scripts/run_hhem_pipeline.sh` passes all four. The official H1 verdicts for both
irrelevant levels come from `src/hypothesis_tests.py`; dev, HHEM: refuted for both levels
in S1 and S2. The H1 line printed by `evaluate_hhem.py` covers `irrelevant_random` only.
