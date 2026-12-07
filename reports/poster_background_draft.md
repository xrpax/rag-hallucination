# Poster — Background and Specific Aims: additions only

**Nothing in A's existing copy is deleted.** Every item below says where it goes relative to
the paragraphs already written. Numbers are read from the committed outputs
(`outputs/*/test_scores.csv`, `outputs/*/test/answers.jsonl`), not restated from the report.

The current Background is three tight paragraphs (~110 words), which is why it sets short
against the other panels. The additions below come to roughly 180 words plus a boxed example;
take whichever ones close the gap.

---

## 0. The example, and why it is worth the space

`ragtruth-qa-16056` is a test-split record that happens to contain the entire argument. The
question is *"how to do the skill moves on fifa 16 for xbox one"*; the answer asserts
**"to do a Ball Juggle while your character is standing, hold LT and tap RB."** RAGTruth
labels this answer hallucinated. The inserted contradicting passage states that the standing
Ball Juggle is LB + RT and that *"holding LT and tapping RB while standing does nothing."*

**Risk scores for the same answer under all four conditions** (flag threshold in the last
column; MiniCheck reports support, where *lower* is worse):

| detector (setting) | original | +irrelevant random | +irrelevant topical | +contradictory | flags it? |
|---|---|---|---|---|---|
| DeBERTa-v3 NLI (per-passage) | 0.002 | 0.019 | 0.228 | **0.998** | yes, only when contradicted (τ = 0.976) |
| HHEM-2.1 (per-passage) | 0.111 | 0.111 | 0.111 | **0.043 ↓** | never (τ = 0.830) |
| HHEM-2.1 (concatenated) | 0.090 | 0.095 | 0.111 | **0.025 ↓** | never (τ = 0.627) |
| MiniCheck (concatenated, support) | 0.971 | 0.972 | 0.973 | **0.971** | never (flags below 0.062) |

Two facts in this table are worth stating out loud on the poster, because both are recorded
in the outputs rather than inferred:

**1. DeBERTa's support channel does not move at all.** Its per-sentence maximum entailment is
byte-identical in all four conditions — `[0.999512, 0.999512, 0.998047]`. The only thing that
changes is maximum contradiction on the Ball Juggle sentence: 0.0007 → 0.019 → 0.228 →
**0.998**. The entire detection comes from the contradiction channel; support contributes
nothing, exactly as the max-aggregation argument predicts.

**2. HHEM selects the contradicting passage as its best supporting evidence.** Under
`original`, `irrelevant_random` and `irrelevant_topical`, HHEM's risk for this answer is the
identical number 0.111183 — the invariance the max predicts. Under `contradictory`, risk
*falls* to 0.043, and `sentence_best_chunk` for the Ball Juggle sentence switches from an
original passage to **the inserted contradicting passage**. The passage written to say the
answer is wrong is the passage HHEM rates as matching it best — because it is the one that
talks about standing Ball Juggle controls at all.

Three of the four detector configurations become *more* confident this answer is fine after
being shown a passage stating that it is wrong.

> **Caveat to keep if the box is used.** This is one record chosen because it is clean, not a
> randomly drawn one. It illustrates the mechanism; the H1/H2 panels carry the evidence. Say
> "illustrative example" on the box so no one reads it as a result.

---

## 1. Background — three insertions

### BG-1 · after ¶1 ("…support for an answer and evidence that contradicts it.")

Adds the stakes. ~35 words.

> In deployment these detectors act as a gate: an answer that passes is shown to the user.
> A detector that cannot register disagreement will pass an answer that the retrieved
> evidence directly refutes, and will do so with high confidence.

### BG-2 · after ¶2 ("…adding a passage cannot increase the risk score.")

Two parts. The first is the example box from §0 — that is the single biggest space filler and
the one that earns its space. The second is a precision note that also sets up Aim 3, ~40
words:

> This guarantee is a property of passage-wise scoring. When all passages are concatenated
> into one document, no such bound applies and the effect becomes an empirical question — so
> we run HHEM both ways, which separates a limit of the aggregation rule from a limit of the
> model.

### BG-3 · before ¶3 ("We isolate evidence sensitivity by…")

Names the gap, which is currently implicit. ~45 words.

> Existing benchmarks score detectors against whatever evidence retrieval happened to return,
> so detector quality and retrieval quality are confounded: a detector can look strong because
> its evidence was clean. Holding the answer fixed and varying only the evidence separates
> the two.

### Optional BG-4 · a three-row table, if the panel still sets short

Sets up the whole study and is cheap to read. It duplicates nothing in Methods, which covers
thresholds and settings rather than output types.

| detector | what it outputs | can it express disagreement? |
|---|---|---|
| DeBERTa-v3 NLI | entailment / neutral / contradiction | yes — an explicit contradiction class |
| HHEM-2.1-Open | P(consistent) | no |
| MiniCheck | P(supported) | no |

---

## 2. Specific Aims — additions

The three aims are currently one line each. A second line under each, plus a closing line,
roughly doubles the block without adding a new claim.

**Aim 1 (H1)** — after the existing line:
> Prediction: if a detector only maximises support, an added passage cannot raise its risk,
> so F1 should be flat rather than degraded.

**Aim 2 (H2)** — after the existing line:
> The matched irrelevant condition is the control: same insertion slot, same length band,
> same passage count. Only the content differs, so a difference in flag rate is a response to
> meaning rather than to perturbation.

**Aim 3** — after the existing line:
> Running HHEM per-passage and on concatenated evidence tests whether input format, rather
> than the model, explains any difference between detectors.

**Closing line for the panel** (worth having somewhere on the poster, and this block has room):
> All thresholds were tuned on a separate 3,776-response set and frozen beforehand; the
> analysis plan was signed at commit `cec9d259` before any test-split result existed.

---

## 3. If the panel is still short

In order of how much they add relative to the space they take:

1. The example box (§0) — largest, and the only addition that is also an argument.
2. The detector table (BG-4) — three rows, reads in two seconds.
3. BG-3, the confound — the strongest motivation sentence we have and currently missing.
4. BG-1, the stakes — easiest to cut again if space turns out tight.
