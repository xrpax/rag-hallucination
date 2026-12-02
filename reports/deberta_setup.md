# DeBERTa detector: setup and pre-flight checks

**Member A · 2026-12-01 · no scoring code written yet, by design**

Before writing a line of scoring code, two things had to be proved rather than assumed,
because both fail *silently* and would invalidate every number the detector later produces.
This records what was checked, what was measured, and which choices are still open.

Reproduce everything here with:

```bash
./.venv/bin/python scripts/deberta_setup_checks.py
```

---

## 1. Why this detector is the one that matters

The other three detectors score **support** only: "how well does the evidence back this
claim?" Their answer risk is `1 − max support over chunks`. Adding a passage can only keep
or raise that maximum, so their risk can never rise when a contradicting passage is
inserted. That is a property of the aggregation, not a bug, and `docs/analysis_plan.md` §1
frames them accordingly as support-only baselines.

DeBERTa is scored differently, per the proposal:

```
E = max over chunks of P(entailment)
C = max over chunks of P(contradiction)
sentence risk = max(1 − E, C)
answer risk   = max sentence risk        (shared convention)
```

The `C` term is itself a max over chunks, so a newly inserted contradicting passage **can**
raise risk. DeBERTa is therefore the only detector in the study that can register added
conflict under the shared S1 aggregation, which puts H2 largely on it. C flagged this in
the repo and asked A to settle chunking and scoring before thresholds are frozen; this
document is that settlement.

---

## 2. Label order — verified, not trusted

NLI checkpoints disagree about which output index means entailment and which means
contradiction. Our risk formula reads **both**, so a swap would not crash or look odd; it
would produce confident, plausible, exactly-inverted scores.

Both candidate checkpoints *claim* `{0: entailment, 1: neutral, 2: contradiction}` in
`config.json`. That claim is made by the uploader, so it was tested against nine pairs
whose answer is not debatable, including two negation traps where the wording barely
changes and only the meaning flips:

| expected | premise | hypothesis | result |
|---|---|---|---|
| entailment | "The capital of Zorlon is Vex and its currency is the Kral." | "Zorlon's capital is Vex." | 0.998 ✓ |
| contradiction | "The capital of Zorlon is Vex." | "The capital of Zorlon is Quell." | 0.998 ✓ |
| contradiction | "The museum is open on Mondays." | "The museum is closed on Mondays." | 0.999 ✓ |
| neutral | "The capital of Zorlon is Vex." | "Zorlon has a population of nine million." | 0.998 ✓ |
| entailment | "The treaty was **not** ratified by the senate." | "The senate did **not** ratify the treaty." | 0.999 ✓ |
| contradiction | "The treaty was **not** ratified by the senate." | "The senate **ratified** the treaty." | 0.999 ✓ |

**9 of 9 agree with the claimed order**, negation traps included. The model is not fooled
by surface word overlap, which is exactly the capability the contradictory condition
depends on.

Two consequences for the runner:

- Indices are resolved **by name** from `config.id2label` at run time, never hard-coded.
- This probe set lives in `scripts/deberta_setup_checks.py` and runs as a gate, so a model
  or revision swap cannot quietly change the label order underneath us.

---

## 3. Token limits — measured, and they settle the chunking question

DeBERTa-v3 caps a pair at 512 tokens, and the proposal forbids silent truncation. Measured
with the real tokenizer over **every** dev pair (premise = one evidence passage, hypothesis
= one answer sentence):

| condition | pairs | median | p99 | max | over 512 |
|---|---|---|---|---|---|
| original | 4,734 | 124 | 228 | 281 | **0** |
| irrelevant_random | 6,312 | 121 | 221 | 281 | **0** |
| irrelevant_topical | 6,312 | 123 | 223 | 339 | **0** |
| contradictory | 6,312 | 118 | 221 | 281 | **0** |
| **total** | **23,670** | | | | **0 (0.00%)** |

Nothing is truncated, with large headroom — the longest pair uses two thirds of the budget.

### Why not put the whole evidence in one premise

Premise = the whole evidence string, hypothesis = one answer sentence:

| condition | median | max | over 512 |
|---|---|---|---|
| original | 350 | 624 | 38 / 1,578 (**2%**) |
| irrelevant_random | 453 | 772 | 515 / 1,578 (**33%**) |
| irrelevant_topical | 457 | 795 | 521 / 1,578 (**33%**) |
| contradictory | 448 | 779 | 419 / 1,578 (**27%**) |

(whole answer × whole evidence, `original`: 76 / 200 = 38%)

The decisive number is not how much would be truncated but how **unevenly**: 2% in
`original` against 27–33% in every perturbed condition — a 31-point spread. Inserted
passages are appended last, so a whole-evidence premise would cut away precisely the
material the experiment is about, and would do so roughly fifteen times more often in the
perturbed conditions than in the control. Any measured difference between conditions would
then be partly an artefact of which condition got truncated.

Per-passage chunking avoids this entirely, and it is what every other detector already uses
via `src/detector_inputs.py`.

This also confirms, with numbers, the analysis plan's decision to exclude DeBERTa from the
S2 "joint evidence" setting.

(An earlier character-based estimate in `reports/data_prep_report.md` §7 put whole-answer ×
whole-evidence at ~48% over the limit; the real tokenizer says 38%. The conclusion it
supported is unchanged.)

---

## 4. Model choice

The proposal's bibliography cites the **large** checkpoint; an earlier draft build guide
named the **base** one. Both are MIT-licensed and share the verified label order.

Measured on 207 real pairs, batch 16:

| checkpoint | device | pairs/s | dev, 3 conditions (~17.4k) | tuning set (~79k) |
|---|---|---|---|---|
| base (184M) | CPU | 9.2 | 31 min | 142 min |
| base (184M) | **MPS** | **65.1** | **4.4 min** | **20 min** |
| large (435M) | CPU | 2.7 | 106 min | 480 min |
| large (435M) | MPS | 29.4 | 9.8 min | 45 min |

Large is about 2.2× slower than base on both devices. On the GPU even large is cheap
(~45 min for the full tuning set), so **speed does not force the choice** — the deciding
argument is which checkpoint the write-up should cite. The submitted proposal's
bibliography names the large `mnli-fever-anli-ling-wanli` model, so the default should
probably move to large unless the team prefers otherwise; the config pins both, and
switching is a one-line change plus a rerun.

On CPU alone the picture is different: large would take 8 hours for the tuning set against
2.4 hours for base, which is why the device question below matters.

Both checkpoints are pinned by commit in `configs/detectors.yaml`, mirroring how C pinned
HHEM.

**Apple-silicon GPU (MPS) works for DeBERTa**, giving roughly a 7× speed-up. Note C set
`device: cpu` for HHEM because MPS crashed there — that was specific to HHEM's custom model
code, and does not apply here. Before MPS is used for a real run, CPU and MPS scores must be
compared on a sample and shown to agree with no label flips, the same way B verified batched
versus library inference and fp32 versus bf16 for MiniCheck. **That check is not done yet.**

---

## 5. Settled, and still open

**Settled by measurement:**

| Question | Answer |
|---|---|
| Label order | entailment 0, neutral 1, contradiction 2 — verified, resolved by name at run time |
| Chunking | one official passage per premise (shared `passage-v1`) |
| Truncation | none; 0 of 23,670 dev pairs reach the limit |
| Premise / hypothesis direction | premise = evidence chunk, hypothesis = answer sentence, matching HHEM |
| Scoring | `max(1 − E, C)` per sentence, `max` over sentences, per the proposal |

**Still open:**

1. **base or large.** Measured: large is 2.2× slower but still ~45 min for tuning on the
   GPU. The proposal's bibliography cites large; an older draft guide cites base. A's
   recommendation is **large**, to match what the report will cite, provided the device
   question resolves to MPS. Config currently defaults to base.
2. **CPU or MPS**, pending the equivalence check described above.
3. **Ground truth for evaluation.** `human_label` is still null on all 500 records;
   MiniCheck evaluated against the RAGTruth official labels. This is decision 1 in the
   analysis plan and is not A's to make alone.
4. **Threshold criterion** — F1 (proposal) or balanced accuracy (data report §8.4a, since
   prevalence is an artificial 50%). MiniCheck used balanced accuracy.

Nothing here touches the test split, and no threshold has been set.

---

## 6. Batch size: smaller is faster here

Measured on 960 representative tuning pairs, MPS, large checkpoint:

| batch | pairs/s | full tuning set (85,368 pairs) |
|---|---|---|
| **16** | **14.1** | **101 min** |
| 32 | 10.1 | 141 min |
| 64 | 7.3 | 195 min |
| 128 | 5.9 | 241 min |

Throughput falls monotonically as the batch grows, which is the opposite of the usual
expectation. The cause is padding: pairs are batched together and padded to the longest
member, so a bigger batch wastes more compute on padding than it gains in parallelism.
`batch_size: 16` stays as configured — it was already the right choice.

A note on an earlier wrong number in this session: a measurement of 4.89 pairs/s came from
the *head* of the queue. Pairs are scored longest-first, so the opening few percent are the
slowest in the whole set and projected a misleading 4.7 hours. On a representative sample
the rate is ~14 pairs/s, giving ~1.7 hours — comparable to MiniCheck's documented ~5 hours
for its own scoring.

---

## 7. The two detectors do not split sentences the same way

Found while checking whether the shared-input requirement actually holds. It does not.

| | sentence splitter |
|---|---|
| DeBERTa (A), HHEM (C) | `src/detector_inputs.py` — rule-based, `rule-v1` |
| MiniCheck (B) | `Minicheck/mc_common.py` — `nltk.sent_tokenize` per newline block |

Same cause as the outputs inconsistency: C added the shared module on 28 Nov, B's branch
was cut before it existed.

Measured on the 200 dev answers (`scripts/compare_sentence_splitters.py`):

| | shared module | MiniCheck / nltk |
|---|---|---|
| answers split identically | — | **48% differ** |
| total sentences | 1,578 | 2,067 (**+31%**) |
| "sentences" that are only a list marker (`"3."`) | 0 | **477 (23% of its total)** |
| fragments under 10 characters | 15 | 495 |

The difference is numbered lists: nltk cuts `"3. The Clove hitch is a simple knot…"` into
`"3."` plus the remainder, while the shared splitter keeps list items whole.

**Why it is more than cosmetic.** MiniCheck scores a response by the *minimum* support over
its claims. A claim that is literally `"3."` has no content, so whatever score it receives
is noise — and because the aggregate is a minimum, one such fragment can determine the
score for the entire answer. Close to a quarter of MiniCheck's claims are fragments of this
kind. This likely inflates MiniCheck's risk on list-formatted answers. It is not fatal —
B tuned the threshold on these same splits, so the pipeline is internally consistent, and
the reported AUROC of 0.82 is respectable — but the proposal's claim that boundaries are
held fixed across pipelines is currently not true.

### How much does it actually cost the experiment?

Measured, not guessed: MiniCheck's per-claim scores are committed, so its results can be
recomputed with the contentless claims removed, without re-running the model.

| dev condition | markers | AUROC | BAcc | flagged |
|---|---|---|---|---|
| original | kept | 0.842 | 0.775 | 89 |
| original | dropped | 0.858 | 0.785 | 79 |
| irrelevant_random | kept | 0.853 | 0.785 | 91 |
| irrelevant_random | dropped | 0.867 | 0.800 | 82 |

Dropping them is worth about **+0.015 AUROC** and changes about **5% of predictions**
(10/200 and 9/200). The marker claims are not harmless — their median support is 0.135 and
21% of them fall below MiniCheck's threshold, so they do sometimes decide an answer by
themselves through the `min` aggregation.

But the quantity the experiment actually reports barely moves:

| H1 contrast (irrelevant − original) | markers kept | markers dropped |
|---|---|---|
| ΔAUROC | +0.0107 | +0.0083 |
| ΔBAcc | +0.0100 | +0.0150 |

The junk claims are identical in every condition, so their effect largely cancels in the
condition-to-condition change. **The splitter mismatch does not threaten H1 or H2.** What
it costs is a little of MiniCheck's absolute accuracy, and the truth of a sentence in the
proposal.

**Options for the team** (this is not A's call alone):

| | What | A (Pax) | B (Shiqi) | C (Yiwen) |
|---|---|---|---|---|
| **A** | All detectors use `detector_inputs.py` | ~0: DeBERTa already does; update plan wording | swap the splitter (small), re-score + re-tune (~5 h, unattended) | ~0: HHEM already does |
| **B** | Keep separate splitters, document the limitation | ~1 h of honest methodology writing | 0 | 0 |
| **C** | B adds list-marker handling to her own splitter | ~0, but still must document that splitters differ | more code than option A, and the same re-run | 0 |

### Auditing the shared splitter itself

The table above quietly assumed `rule-v1` is the correct standard. That assumption was
checked rather than left implicit. Comparing it to nltk **after** removing nltk's
contentless markers:

| | sentences on dev |
|---|---|
| shared module (`rule-v1`) | 1,578 |
| nltk, markers removed | 1,590 (**+0.8%**) |

Two independent splitters agreeing to within 0.8% is real corroboration. The residual
disagreements are not boundary disagreements at all: they are whether the list number
stays attached (`"1. Freedom of speech…"` versus `"Freedom of speech…"`). Same cut points,
different surface text. **`rule-v1` is sound**, and the whole problem reduces to nltk
emitting bare markers as separate claims.

### Which flips the cost table

MiniCheck stores a probability **per claim** (36,666 claims in the tuning file, 8,114 of
them bare markers). Dropping marker-only claims is therefore a filter applied at
*aggregation* time — the surviving claims' probabilities are unchanged, so **no re-scoring
is required**. Switching to the shared splitter, by contrast, changes the claim text and
so does require a full re-score.

| | What | A (Pax) | B (Shiqi) | C (Yiwen) |
|---|---|---|---|---|
| **A** | All detectors use `detector_inputs.py` | ~0 | **re-score ~5 h** + re-tune | ~0 |
| **B** | Keep separate splitters, document it | ~1 h writing | 0 | 0 |
| **C** | B drops marker-only claims at aggregation | ~0 | **minutes, no GPU** — a filter plus rerunning tune/evaluate | ~0 |

**Recommendation: option C.** It removes the actual defect, costs no GPU time, and brings
the two splitters to within 0.8% on sentence counts. Option A buys the last 0.8% — pure
surface-text difference — for five hours of B's compute, which is not a good trade.

*Why C is unaffected under every option:* Yiwen wrote `detector_inputs.py` and HHEM imports
it, so the shared module is already their own code. That is an artifact of who wrote what
when, not a choice made in anyone's favour — and it would stop being true the moment the
team decided to change the shared splitter, which is why it was audited above rather than
assumed.
