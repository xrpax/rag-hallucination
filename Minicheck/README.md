# MiniCheck detector

[MiniCheck](https://github.com/Liyan06/MiniCheck) (Tang et al., 2024) checks whether a
document supports a claim. Here it serves as one hallucination detector for the project.

- **Input:** the evidence passages (the document; the question is never added) and one
  answer sentence (the claim). Sentences come from `split_sentences` in
  `src/detector_inputs.py`, the splitter every detector in the study shares; every
  sentence counts, refusals and preambles included.
- **Output:** P(supported) for each sentence. The response support score is the weakest
  sentence (`min`) or the average (`mean`), whichever ranks the tuning set better. A
  response is flagged as hallucinated when its score is below a threshold τ.
- **Dev conditions:** `original`, `irrelevant_random`, `irrelevant_topical`, `contradictory`
  (`irrelevant_topical` was dropped on 2026-12-01 and restored on 2026-12-02; see
  `docs/analysis_plan.md` section 2).

Results so far: [report.md](report.md) (threshold frozen on the tuning set, the held-out
result) and [report_devtuned.md](report_devtuned.md) (comparison version, below).

## Pipeline

```bash
./.venv/bin/python -m pip install -r Minicheck/requirements.txt

./.venv/bin/python Minicheck/score.py --readme-check   # reproduces the README example (0.9806 / 0.0071)
./Minicheck/run_all_scoring.sh                         # all model scoring, resumable (~4.5 h on an M5, fp32)
./.venv/bin/python Minicheck/tune.py                   # pick min/mean + τ on the tuning set -> outputs/frozen.json
./.venv/bin/python Minicheck/evaluate.py               # apply frozen setup to dev -> report.md
./.venv/bin/python Minicheck/evaluate.py --threshold dev-maxf1   # comparison version -> report_devtuned.md
```

## Two threshold versions

| version | threshold | chosen on | outputs | use |
|---|---|---|---|---|
| frozen (main) | support < 0.062 | tuning set, max balanced accuracy | `report.md`, `outputs/dev_results.json`, `outputs/dev_scores.csv` | **the reported result for every condition (H1 and H2)**, as DeBERTa and HHEM do with their frozen thresholds |
| dev-tuned | support < 0.120 | dev `original` itself, max F1 (in-sample) | `report_devtuned.md`, `outputs/devtuned/` | comparison only, matching HHEM's first dev summary (`scripts/hhem_dev_summary.py`); never the reported result |

Only the threshold differs: same scores, same `min` aggregation. The dev-tuned threshold has
seen the dev labels, so its numbers are not held out and must be reported as such.

| file | role |
|---|---|
| `config.yaml` | every setting: model, fixed choices, the min/mean choice, dev condition files |
| `mc_common.py` | claims (via `src/detector_inputs.py`), document building, aggregation, metrics |
| `score.py` | the only step that runs the model; writes per-sentence probabilities to `outputs/scores/` |
| `tune.py` | min vs mean + threshold on the tuning set; writes `outputs/frozen.json` |
| `evaluate.py` | applies `frozen.json` unchanged to each dev condition; writes `outputs/dev_results.json`, `outputs/dev_scores.csv`, `report.md` |
| `run_all_scoring.sh` | runs every `score.py` call the evaluation needs |

## Design decisions

1. **Tuning set = RAGTruth QA official train, original evidence**, with the base dataset's
   own eligibility rules (pure refusals and cross-split content groups removed). **All
   responses to our 180 dev questions are left out** (`tuning_set.exclude_dev_sources`),
   so the dev check is a real held-out check: 4,824 eligible → 3,776 tuning responses
   (1,206 hallucinated). Set the flag to `false` to tune on literally all of train.
2. **What is tuned, and nothing else:** the response aggregation (`min`/`mean`, by
   tuning-set AUROC; ties go to `min`) and τ (maximises tuning-set balanced accuracy).
   Dev never feeds back.
3. **Fixed, not tuned:** the document is the evidence only (how MiniCheck was trained;
   DeBERTa and HHEM do not see the question either). Every sentence is scored, refusals
   included (the shared segmentation rule filters nothing). Sentences come from
   `src/detector_inputs.split_sentences`; its version (`rule-v1`) is written into every
   score row, file name and `frozen.json`, and `tune.py`/`evaluate.py` refuse files from
   another splitter. Scores from the earlier nltk splitter and 8-setting grid are kept in
   `outputs/scores/legacy_nltk/` and read by nothing. Chunk size 1,000 words, so every record in every condition is
   scored as one chunk (`score.py` fails if one is not). The library default (500) would
   split some perturbed records but no original ones, so chunking would differ between
   conditions. A sensitivity run at 500 is in the report.
4. **Batched inference.** The library scores one (document, claim) pair per call.
   `score.py` reuses the library's own chunking and tokenisation and its exact forward
   pass, but sends 8 pairs per forward. On 509 pairs it matched the library to 1.7e-6
   with no label changes (`outputs/verification/`). `--engine library` uses the library's
   own `score()`.
5. **fp32.** bf16 was 2× faster (differences ≤ 0.013, no label changes on 96 pairs); fp16
   breaks T5 (23/96 labels flipped). fp32 keeps the scores identical to the published model.

## Design document

`docs/prd_minicheck_v2.html` describes the v2 change (shared splitter, min/mean + τ only,
three conditions) and the roadmap it followed. `irrelevant_topical` was added back after
v2; nothing tuned changed, since the frozen setup never sees a dev condition.
