# Team update — 2026-12-01 (Pax)

> Every number below can be reproduced; the commands are at the end. The recommendations
> are recommendations, not decisions — push back on any of them.

## Overview

The dataset and two detectors are in place, DeBERTa's setup work is finished, and its real
scoring run is about to start. Before anyone touches the test split, **four things need a
team decision.** The third one matters most.

### 1. Detector outputs in Git: the three of us are inconsistent

This is a timing accident, not anyone's oversight:

| | outputs committed? | why |
|---|---|---|
| B (MiniCheck) | ✅ 16 files | branch was cut before the ignore rule existed |
| C (HHEM) | ❌ none | writes to `outputs/hhem/`, caught by the rule |
| A (DeBERTa) | would also have been ignored | same |

Yiwen added `outputs/` to `.gitignore` on 28 Nov, noting "whether to commit final runs is
a team decision". Shiqi committed `Minicheck/outputs/` on 29 Nov from a branch cut before
that rule existed. Merging Yiwen's branch today brought the rule onto `main`, but Git
doesn't retroactively ignore files it already tracks — so B's stayed and the rest would be
dropped.

**Suggestion: commit all three detectors' outputs** (smoke runs excluded). Any number in
the report should be checkable without someone re-running a model. A's `.gitignore` is
already set up this way.

### 2. Four conditions down to three

The study runs **original / irrelevant_random / contradictory**. `irrelevant_topical` is
out of the frozen scope. B's topical data and documentation stay in the repo; they just
won't appear in any detector's results. `configs/detectors.yaml` is updated.

### 3. The detectors don't split sentences the same way (most important)

The proposal states that answer sentence boundaries are held fixed across pipelines.
**That is currently not true:**

| detector | sentence splitter |
|---|---|
| DeBERTa (A), HHEM (C) | `src/detector_inputs.py` (rule-based) |
| MiniCheck (B) | `nltk.sent_tokenize` |

Same timing accident: C wrote the shared module on 28 Nov, B's branch predates it.

Measured on the 200 dev answers:

| | shared module | MiniCheck / nltk |
|---|---|---|
| answers split identically | — | **48% differ** |
| total sentences | 1,578 | 2,067 (**+31%**) |
| "sentences" that are only a list marker (`"3."`) | 0 | **477 (23% of its total)** |

The cause is numbered lists: nltk cuts `"3. The Clove hitch is a simple knot…"` into
`"3."` plus the remainder; the shared splitter keeps the item whole.

**Why this is more than cosmetic.** MiniCheck scores a response by the **minimum** support
across its claims. A claim that is literally `"3."` has no content, so its score is noise —
and because the aggregate is a minimum, one such fragment can decide the score for the
whole answer. Nearly a quarter of MiniCheck's claims are fragments of this kind.

**But the size of the effect was measured too**, by recomputing from B's committed
per-claim scores — no model re-run needed:

| | markers kept | markers dropped |
|---|---|---|
| dev `original` AUROC | 0.842 | 0.858 |
| predictions changed | — | 10 / 200 |
| **H1 contrast (irrelevant − original), ΔAUROC** | **+0.0107** | **+0.0083** |

So dropping them is worth roughly **+0.015 AUROC** on MiniCheck's absolute numbers, but the
**H1 result barely moves** — the junk is identical in every condition, so it cancels out of
the condition-to-condition comparison.

**Conclusion: this does not threaten H1 or H2.** What it costs is some of MiniCheck's
absolute accuracy, and the truth of one sentence in the proposal.

The shared splitter was also audited rather than assumed to be correct: with nltk's
contentless fragments removed, the two agree to within **0.8%** on sentence count (1,578 vs
1,590), and the residual differences are only whether the list number stays attached — the
**cut points agree**. The shared module is sound.

**Suggestion: standardise on `src/detector_inputs.py`.** It is the only option that makes
the proposal's claim true. The cost is mostly machine time (B re-scores, ~5 h, unattended
and resumable) plus about an hour of hands-on work.

> Worth noting: even after unifying sentence splitting, **evidence chunking still differs,
> and should not be forced to match.** MiniCheck joins all passages into one document;
> DeBERTa and HHEM score one passage at a time. That is not an oversight — DeBERTa has a
> 512-token limit, and feeding it the whole evidence truncates 27–38% of pairs, with a
> 31-point spread between conditions, which would contaminate exactly the comparison we
> care about. The methods section should therefore say: **sentence boundaries fully shared;
> evidence granularity differs by model, with the reason stated.**

### 4. MiniCheck's results are missing the contradictory condition

B's `report.md` covers `original` and the two irrelevant levels only, because the
contradictory files did not exist when it ran. Per B's own README, adding the condition
needs no re-tuning.

---

## For Shiqi (B)

The asks are best bundled into a single re-run. **Switch the splitter to
`split_sentences` from `src/detector_inputs.py`** — the reasoning is in section 3: the
proposal promises shared sentence boundaries, and nltk currently turns 23% of your claims
into contentless fragments like `"3."`, which under `min` aggregation can decide an entire
answer's score. While you're there, **drop `irrelevant_topical` from `Minicheck/config.yaml`**
and **add `contradictory_dev.jsonl`**. One re-run covers all three; the threshold needs
re-tuning afterwards because the claim text changes. If five hours of re-scoring isn't
worth it, there is a near-zero-cost alternative: keep nltk and simply filter out
marker-only claims at aggregation time — **no re-scoring required**, since the per-claim
probabilities are already committed. That fixes the quality problem but leaves two
different splitters, so the proposal sentence would still need rewording. You know your own
time best; your call. Also, committing `Minicheck/outputs/` was the right instinct — we'd
like all three detectors stored that way.

## For Yiwen (C)

Two small things and one decision. Small: **commit `outputs/hhem/`** so HHEM's results are
checkable like MiniCheck's (right now they only exist on your machine), and **fix line 14
of `docs/analysis_plan.md`** — it says thresholds are chosen on dev `original`, but B
actually tuned on a separate held-out set (RAGTruth official train, excluding every source
that appears in our dev split), and DeBERTa now matches B. That's what keeps dev a genuine
held-out check, so the plan should say so. The decision: **the analysis plan needs to be
finalised.** It still has five open items, and by your own rule it must be committed
*before* anyone runs the test split — that commit is our pre-registration timestamp. Last
thing: `src/detector_inputs.py` is yours, both DeBERTa and HHEM now depend on it, and it
held up under audit (within 0.8% of nltk once noise is removed). It's a good module.

## For Pax (A)

Mine to do: **run DeBERTa's tuning set and all three dev conditions, and write the report**
(85,368 tuning pairs, ~1 h 40 m; setup is done — label order verified 9/9, zero of 23,670
pairs exceed 512 tokens, batch size 16 measured fastest). **Bring
`docs/analysis_plan.md` and the proposal wording in line with what we actually do**
(threshold source, three conditions, chunking difference). **Merge `a/deberta-detector`
into `main`.** Assemble the final methods section. The `.gitignore` change in item 1 is
already done.

---

## Reproducing the numbers above

```bash
# the two splitters compared (section 3)
./.venv/bin/python -m pip install nltk
./.venv/bin/python scripts/compare_sentence_splitters.py

# DeBERTa pre-flight: label order and token lengths
./.venv/bin/python scripts/deberta_setup_checks.py

# every condition file against the shared contract
./.venv/bin/python src/validate_variants.py
```

Full detail in `reports/deberta_setup.md`, sections 6 and 7.
