# Evaluating Hallucination Detectors under Controlled Changes to Retrieved Evidence

CMSC 35200 team project — Pax Pan (coordinator), Shiqi Hu, Yiwen Chen.

The generated answer is held fixed and only the retrieved evidence changes. We measure
whether each hallucination detector degrades when an **irrelevant** passage is inserted
(H1), and whether it reacts differently to a **contradicting** passage than to an
irrelevant one (H2).

**Current stage: test complete for all three detectors.** The analysis plan was signed on
2026-12-03 (`cec9d259`) before any test-split result existed; every test run came after it.
What remains is the final report and poster.

## Results

Start here: **[reports/test_summary.md](reports/test_summary.md)** — all numbers, every
detector, with figures in [reports/figures/](reports/figures/).

| detector | setting | H1 random | H1 topical | H2 (caught vs false alarm) |
|---|---|---|---|---|
| DeBERTa-v3 NLI | S1 | inconclusive (ΔF1 −0.021) | refuted (+0.004) | **supported** — 56/87 vs 3/87, Δflip +0.609 |
| HHEM-2.1-Open | S1 | refuted (0.000) | refuted (0.000) | refuted — 0/118 vs 0/118 (0 by construction) |
| HHEM-2.1-Open | S2 | refuted (−0.001) | refuted (0.000) | inconclusive — 3/115 vs 6/115 |
| MiniCheck | S2 | refuted (−0.011) | refuted (−0.009) | inconclusive — 7/119 vs 3/119 |

**H1 is not supported for any detector.** Inserting an irrelevant passage — even a
topically related one — does not measurably hurt detection.

**H2 holds only for DeBERTa**, the one detector with an explicit *contradiction* output. The
other two answer only "supported or not", so they ignore any passage that fails to support
the claim, whether it is off-topic or says the opposite. Robustness to irrelevant evidence
and blindness to contradicting evidence turn out to be the same property.

This is not an artefact of the input format: HHEM was run in **both** settings and detects
conflict in neither. See [reports/hhem_s1_vs_s2.md](reports/hhem_s1_vs_s2.md).

## Documents

| | |
|---|---|
| [docs/analysis_plan.md](docs/analysis_plan.md) | pre-registered plan — hypotheses, decision rules, protocol, erratum |
| [reports/test_summary.md](reports/test_summary.md) | cross-detector test results |
| [reports/hhem_s1_vs_s2.md](reports/hhem_s1_vs_s2.md) | HHEM S1-vs-S2 control analysis |
| [reports/data_prep_report.md](reports/data_prep_report.md) | dataset construction, schema, decisions |
| [docs/variant_contract.md](docs/variant_contract.md) | the enforced contract for condition files |
| [docs/repo_setup.md](docs/repo_setup.md) | repository conventions |

Per-detector: [reports/deberta_dev.md](reports/deberta_dev.md) ·
[reports/minicheck_dev.md](reports/minicheck_dev.md) ·
[reports/minicheck_test.md](reports/minicheck_test.md) · [docs/hhem.md](docs/hhem.md) ·
[docs/minicheck.md](docs/minicheck.md) · [docs/contradictory.md](docs/contradictory.md) ·
[docs/irrelevant_levels.md](docs/irrelevant_levels.md)

## The dataset

| | dev | test |
|---|---|---|
| Responses | 200 | 300 |
| Unique questions | 180 | 133 |
| From official split | `train` | `test` |
| Hallucinated / clean | 100 / 100 | 150 / 150 |

RAGTruth QA only (MS MARCO passages), commit `c103204b`. Sampling is stratified on the
official hallucination label, so both splits are exactly 50% hallucinated — far above the
natural 20–30%. Use AUROC, balanced accuracy and per-class rates; state the 50% prevalence
when reporting precision, F1 or accuracy. Pure refusals are excluded; refusals that also
explain are kept. No question is shared between dev and test. Answers and evidence are
stored byte-identical to the official fields, with SHA-256 hashes over both.

**Four evidence conditions**, 300 × 4 = 1,200 test records. The answer never changes.

| condition | evidence | label |
|---|---|---|
| `original` | the 3 retrieved passages | official |
| `irrelevant_random` | + 1 unrelated passage | same as original |
| `irrelevant_topical` | + 1 same-topic passage that does not answer the question | same as original |
| `contradictory` | + 1 passage conflicting with one claim | 1 by policy |

All three perturbations use the **same insertion slot and length band** for a given
question, so the only difference between them is what the passage says.

## Detectors

| detector | owner | setting | aggregation | frozen threshold |
|---|---|---|---|---|
| DeBERTa-v3 NLI | A | S1 | sentence risk = max(1 − maxE, maxC); answer = max over sentences | risk ≥ 0.976 |
| HHEM-2.1-Open | C | S1 and S2 | 1 − max P(consistent); answer = max over sentences | S1 ≥ 0.830, S2 ≥ 0.627 |
| MiniCheck | B | S2 | answer support = min over sentences | support < 0.062 |

S1 scores each passage separately and takes the best; S2 joins all passages into one
document. DeBERTa is S1 only (512-token limit), MiniCheck is S2 only (by design), HHEM runs
both as the control.

Thresholds were chosen on a separate tuning set — 3,776 RAGTruth train responses from 659
questions, excluding every question in dev — and frozen before dev or test were evaluated.

**TF-IDF was removed from the study** (2026-12-01). It was never built, so there are three
detectors rather than the proposal's four, and no non-neural reference point.

## Running it

```bash
python3 -m venv .venv && ./.venv/bin/python -m pip install -r requirements/requirements.txt
bash scripts/download_ragtruth.sh          # pinned, checksum-verified

./.venv/bin/python src/prepare_base_data.py  --config configs/data_prep.yaml
./.venv/bin/python src/validate_base_data.py --config configs/data_prep.yaml
./.venv/bin/python src/validate_variants.py
./.venv/bin/python -m unittest discover -s tests
```

Per detector (`--split dev` or `--split test`; detector dependencies are in
`requirements/requirements-<detector>.txt`):

```bash
bash scripts/run_deberta_pipeline.sh   --split test
bash scripts/run_minicheck_pipeline.sh --split test
bash scripts/run_hhem_pipeline.sh      --split test
```

Each ends by writing a verdicts file. A test run never re-tunes: it reuses the frozen
threshold and fails if one is missing.

Cross-detector summary, once every detector's predictions are committed:

```bash
./.venv/bin/python src/make_predictions.py --all --split test
./.venv/bin/python scripts/summarize_test.py
```

`prepare_base_data.py` is deterministic — same config and seed give byte-identical files.
The validators exit nonzero and name the offending `answer_id`s.

## Layout

```
configs/      data_prep.yaml (selection rules) · detectors.yaml (shared detector settings)
              variants.yaml (condition contract) · irrelevant_levels.yaml · contradictory.yaml
src/          common.py, detector_inputs.py      shared: hashing, sentence/passage splitting
              prepare_base_data.py, validate_*   dataset build and checks
              run_/tune_/evaluate_<detector>.py  one set per detector
              make_predictions.py                detector outputs -> shared prediction format
              hypothesis_tests.py                the ONLY place H1 and H2 are decided
scripts/      download_*.sh · run_<detector>_pipeline.sh · summarize_test.py
data/processed/   base_, original_, irrelevant_random_, irrelevant_topical_, contradictory_
data/review/      per-round annotation tasks, AI labels and human check sheets
outputs/      <detector>/ scores, frozen thresholds, results, predictions, verdicts
reports/      test_summary.md and the per-detector reports; figures/
tests/        141 tests: isolation, determinism, text preservation, contract, decision rules
```

`data/raw/` (36 MB corpus) is not tracked — it is reproducible from a pinned commit.

## Two things to know before reading the numbers

**Sentence splitting and passage chunking are shared.** All three detectors call
`src/detector_inputs.py`, so a difference between them is never a difference in how the
answer was cut up. This is enforced and checked per condition.

**H1 and H2 are decided in one place.** `src/hypothesis_tests.py` takes each detector's
binary predictions and the original labels and applies the pre-registered rules —
source-level bootstrap, Holm correction across the two irrelevant levels, δ = 0.05, with
the strict reading reported alongside the primary one. No detector computes its own
verdict.
