# MiniCheck detector

[MiniCheck](https://github.com/Liyan06/MiniCheck) (Tang et al., 2024) checks whether a
document supports a claim. Here it serves as one hallucination detector for the project.

- **Input:** the evidence passages (the document) and one answer sentence (the claim). The
  question is not part of the input by default (`question_evidence` adds it to the
  document; tuning decides between the two).
- **Output:** P(supported) for each sentence. The response support score is the weakest
  sentence (`min`) or the average (`mean`). A response is flagged as hallucinated when its
  score is below a threshold τ.

Results so far: [report.md](report.md).

## Pipeline

```bash
./.venv/bin/python -m pip install -r Minicheck/requirements.txt

./.venv/bin/python Minicheck/score.py --readme-check   # reproduces the README example (0.9806 / 0.0071)
./Minicheck/run_all_scoring.sh                         # all model scoring, resumable (~5 h on an M5, fp32)
./.venv/bin/python Minicheck/tune.py                   # pick settings + τ on the tuning set -> outputs/frozen.json
./.venv/bin/python Minicheck/evaluate.py               # apply frozen setup to dev -> report.md
```

| file | role |
|---|---|
| `config.yaml` | every setting: model, fixed choices, tuning grid, dev condition files |
| `mc_common.py` | claim splitting, document building, aggregation, metrics |
| `score.py` | the only step that runs the model; writes per-sentence probabilities to `outputs/scores/` |
| `tune.py` | grid search + threshold on the tuning set; writes `outputs/frozen.json` |
| `evaluate.py` | applies `frozen.json` unchanged to each dev condition; writes `outputs/dev_results.json`, `outputs/dev_scores.csv`, `report.md` |
| `run_all_scoring.sh` | runs every `score.py` call the evaluation needs |

## Design decisions

1. **Tuning set = RAGTruth QA official train, original evidence**, with the base dataset's
   own eligibility rules (pure refusals and cross-split content groups removed). **All
   responses to our 180 dev questions are left out** (`tuning_set.exclude_dev_sources`),
   so the dev check is a real held-out check: 4,824 eligible → 3,776 tuning responses
   (1,206 hallucinated). Set the flag to `false` to tune on literally all of train.
2. **What is tuned:** document format (with or without the question), response
   aggregation (`min`/`mean`), whether refusal sentences count, and τ. Settings are chosen
   by tuning-set AUROC; τ maximises tuning-set balanced accuracy. Dev never feeds back.
3. **Fixed, not tuned:** chunk size 1,000 words, so every record in every condition is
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

## Adding the contradictory condition

Add `contradictory: data/processed/contradictory_dev.jsonl` under
`evaluate.conditions` in `config.yaml`, then rerun `score.py --set dev` (it only scores
what is missing) and `evaluate.py`. No re-tuning.
