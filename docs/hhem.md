# HHEM-2.1-Open detector (member C)

Status 2026-12-04: done. Dev scored in both settings, thresholds tuned on the shared tuning
set and frozen (2026-12-02), test run once with those thresholds after the analysis plan
was signed (2026-12-03, see [Test run](#test-run-2026-12-03)). Nothing here is re-run or
re-tuned from now on (analysis plan §7).

## Run it

```bash
./.venv/bin/pip install -r requirements/requirements-detectors.txt          # torch, transformers (pinned)
./.venv/bin/python src/run_hhem.py --run smoke --splits dev --limit 10       # ~1 min
./.venv/bin/python src/run_hhem.py --run dev_s1 --splits dev --premise chunk # S1, ~22 min
./.venv/bin/python src/run_hhem.py --run dev_s2 --splits dev --premise full  # S2, ~23 min
./.venv/bin/python src/run_hhem.py --run tune_s1 --set tune --premise chunk # ~78 min
./.venv/bin/python src/run_hhem.py --run tune_s2 --set tune --premise full  # ~95 min
./.venv/bin/python src/tune_hhem.py --setting s1      # -> outputs/hhem/frozen_s1.json
./.venv/bin/python src/tune_hhem.py --setting s2      # -> outputs/hhem/frozen_s2.json
./.venv/bin/python src/evaluate_hhem.py --setting s1  # -> outputs/hhem/dev_s1_results.json, _scores.csv
./.venv/bin/python src/evaluate_hhem.py --setting s2
bash scripts/run_hhem_pipeline.sh --split test   # the test run: score, evaluate, hypothesis tests
```

The test command is listed for the record only: the plan allows one test run per detector,
and it has been made.

The tuning set needs the raw RAGTruth files: `bash scripts/download_ragtruth.sh`.
`scripts/hhem_dev_summary.py` is the earlier in-sample summary (threshold chosen on dev);
superseded by `evaluate_hhem.py`, kept only to reproduce the 2026-11-28 numbers.

Outputs go to `outputs/hhem/<run>/` (committed, except `smoke_*` runs): `pairs.jsonl` (one raw score per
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

### Pipeline (shared by the three detectors; all decided)

Set in `configs/detectors.yaml`, implemented in the shared `src/detector_inputs.py`.

| Parameter | Value | Decided |
|---|---|---|
| Sentence split | `rule-v1`, nothing filtered (preambles such as "Sure!" are scored) | 2026-12-02 (analysis plan §8, item 4) |
| Chunking / premise | S1: one premise per passage; S2: all passages in one premise. HHEM runs both, as the control for DeBERTa (S1 only) vs MiniCheck (S2 only) | 2026-12-02 (analysis plan §6) |
| Aggregation | sentence risk = 1 − max over premises; answer risk = max over sentences. A conflict-aware variant is future work | 2026-12-02 (analysis plan §8) |
| Threshold | chosen on the shared tuning set (RAGTruth train, dev sources excluded), one per setting, frozen | 2026-12-01 |
| Criterion | balanced accuracy (as DeBERTa and MiniCheck); F1 reported alongside | 2026-12-01 |
| Labels | RAGTruth official labels; `contradictory` all-positive by the proposal's rule | 2026-12-02 (analysis plan §3) |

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
  contradictory records got *lower* risk. The 2026-12-02 guess was that the inserted
  passage reuses answer wording; the later analysis (`reports/hhem_s1_vs_s2.md`) points
  elsewhere: HHEM scores a passage about the *same fact* as fairly consistent even when it
  changes that fact, and word overlap correlates only weakly (Spearman ρ = 0.18 on test).

Speed on an Apple M3 Pro CPU: S1 ~18–24 pairs/s, S2 ~5–7 pairs/s. Tuning set: 85,368 S1
pairs (78 min), 28,456 S2 pairs (95 min). Test: see below.

`irrelevant_topical` is back in scope (analysis plan §2) but still missing from
`configs/detectors.yaml -> conditions`, so `evaluate_hhem.py` takes `--conditions`, and
`scripts/run_hhem_pipeline.sh` passes all four. The official H1 verdicts for both
irrelevant levels come from `src/hypothesis_tests.py`; dev, HHEM: refuted for both levels
in S1 and S2. The H1 line printed by `evaluate_hhem.py` covers `irrelevant_random` only.

## Test run (2026-12-03)

**One run, frozen thresholds, no re-tuning** (analysis plan §7). Started 01:25 (S1) and
01:48 (S2) on 2026-12-03, after the plan was signed (`cec9d25`, 00:14), and committed as
`289f902` (02:13), before any test result was read. Command:
`bash scripts/run_hhem_pipeline.sh --split test` at code revision `c428d57`. Full console
output: `outputs/hhem/test_run.log`. No failure, no rerun.

| | S1 per passage | S2 joint evidence |
|---|---|---|
| Frozen threshold (from `frozen_<s>.json`, 2026-12-02) | 0.8301 | 0.6272 |
| Records | 1,200 (300 answers × 4 conditions) | 1,200 |
| Pairs scored | 33,000 sentence × passage | 8,800 sentence × joint evidence |
| Scoring time (M3 Pro CPU) | 1,363 s (24.2 pairs/s) | 1,285 s (6.8 pairs/s) |
| Checks | 7/7 ok, incl. "risk never rises when a passage is added" (0 rises) | 6/6 ok |

Two harmless console messages, recorded so nobody has to wonder: (1) the check lines read
"every dev answer scored" although the split is test; the counts (300/300) are the test
counts, the wording is a fixed string in `evaluate_hhem.py`. (2) In S2 the flan-t5
tokenizer warns that some inputs exceed 512 tokens. That is the tokenizer's nominal
length; HHEM-2.1 has no length cap and nothing is truncated (see the Truncation row above).

### Results

Test, 300 answers per condition (150 hallucinated / 150 clean). Same label convention as dev.

| Setting | Condition | AUROC | BAcc | F1 | Flagged |
|---|---|---|---|---|---|
| S1 | original | 0.850 | 0.777 | 0.774 | 147 |
| S1 | irrelevant_random | 0.852 | 0.777 | 0.774 | 147 |
| S1 | irrelevant_topical | 0.852 | 0.777 | 0.774 | 147 |
| S1 | contradictory | — | — | — | 135 (flag rate 0.45) |
| S2 | original | 0.883 | 0.807 | 0.814 | 162 |
| S2 | irrelevant_random | 0.888 | 0.807 | 0.813 | 160 |
| S2 | irrelevant_topical | 0.887 | 0.807 | 0.814 | 162 |
| S2 | contradictory | — | — | — | 155 (flag rate 0.52) |

Paired change from original (G and U as in the dev table):

| Setting | Condition | Risk ↑ | Risk ↓ | G 0→1 | U 1→0 |
|---|---|---|---|---|---|
| S1 | irrelevant_random | 0 | 7 | 0/118 | 0/115 |
| S1 | irrelevant_topical | 0 | 13 | 0/118 | 0/115 |
| S1 | contradictory | 0 | 64 | caught 0/118 | 5/115 |
| S2 | irrelevant_random | 121 | 179 | 6/115 | 2/127 |
| S2 | irrelevant_topical | 126 | 174 | 5/115 | 1/127 |
| S2 | contradictory | 131 | 169 | caught 3/115 | 7/127 |

Verdicts, from the shared `src/hypothesis_tests.py` (`outputs/hhem/hypotheses_s{1,2}_test.json`;
10,000 source-level bootstrap resamples, Holm across the two H1 levels):

| Setting | H1 ΔF1, irrelevant_random | H1 ΔF1, irrelevant_topical | H2 Δflip (contradictory − irrelevant_random) |
|---|---|---|---|
| S1 | 0.000 [0.000, 0.000] **refuted** | 0.000 [0.000, 0.000] **refuted** | 0/118 vs 0/118 → 0.000, **refuted** (0 by construction) |
| S2 | −0.001 [−0.024, +0.022] **refuted** | 0.000 [−0.020, +0.020] **refuted** | 3/115 vs 6/115 → −0.026 [−0.072, +0.018], **inconclusive** |

The strict H1 reading agrees with the primary one in every cell.

Reading:
- Same pattern as dev, in both settings. Irrelevant evidence leaves HHEM's F1 unchanged,
  and the contradicting passage *lowers* the flag rate instead of raising it.
- S1's H2 is zero for any data, not a finding. Under max-support aggregation an added
  passage can only lower risk, so an answer passed on original evidence can never become
  flagged. S2 has no such constraint, and still does not separate conflict from the control.
- Why: `reports/hhem_s1_vs_s2.md` (the S1 vs S2 control, analysis plan §6, with an
  exploratory pair-level analysis). Before any aggregation, HHEM rates the contradicting
  passage as *more* consistent with the sentence it contradicts than an irrelevant passage
  in the same slot (median P(consistent) 0.344 vs 0.006). The blindness is in the model,
  not the aggregation, so the S1/S2 difference between DeBERTa and MiniCheck cannot
  explain why only DeBERTa catches conflicts.
- All three detectors side by side: `reports/test_summary.md`.
