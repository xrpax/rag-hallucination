# Session log — stage 1 base dataset

**Date:** 2026-11-19 (overnight session) · **Scope:** dataset preparation only
**Result:** complete. 200 dev + 300 test selected, 49/49 validation checks pass, 37/37
tests pass, clean rebuild reproduces byte-identical files.

This log records what I decided, what I assumed, and what I could not decide for you. The
substantive findings are in [data_prep_report.md](data_prep_report.md); this is the
"what happened and why" companion.

---

## What I did, in order

1. Inspected the folder. No repository, README, config, or code existed — only the four
   planning documents. Nothing to reuse, so I established the structure fresh.
2. Located the official RAGTruth repository, pinned commit
   `c103204b9ce28d6bbad859304bf30de72b8ed8fe`, downloaded `response.jsonl` and
   `source_info.jsonl`, verified byte sizes against the GitHub tree API and recorded
   SHA-256 digests.
3. Inspected the real data before writing the loader — field names, types, link structure,
   split placement, annotation semantics, duplicates, lengths. Every schema claim in the
   report was confirmed against the data, not taken from the README.
4. Wrote config, loader, validator, download script, tests.
5. Ran feasibility inspection first (`--inspect-only`), then the real preparation.
6. Validated, then attacked my own validator with four corrupted copies to confirm it
   actually fails when it should.
7. Verified determinism, then wiped the outputs and rebuilt from scratch to confirm the
   documented commands reproduce the documented digests.

## Decisions I made on your behalf

Each of these was a genuine fork. I picked the conservative branch and left it cheap to
reverse.

| Decision | What I chose | Why, and how to undo |
|---|---|---|
| **Evidence granularity** | Store the `passages` string as **one** evidence item, plus `official_passage_offsets` as derived metadata | Your brief said "if the dataset provides one evidence string, store it as one evidence item" and "do not create detector chunks at this stage". But the string has real, official `passage N:` boundaries that B and C need. Offsets give them the boundaries without anyone pre-committing to a chunking scheme. To switch to pre-split evidence later, the offsets are already there — no re-derivation needed. |
| **`official_has_hallucination`** | `len(labels) > 0` | Not assumed: the count of QA responses with nonempty labels (1,724) and the total span count (2,927) both reproduce the official README statistics exactly. An empty list means annotated-and-clean. Documented in report §2.2. |
| **Response `quality`** | Retained `incorrect_refusal` (16) and `truncated` (1) | Excluding them is a selection rule you have not agreed to. Flagged instead — see the refusal question below, which is the one thing I most want your input on. |
| **Answer-length cutoff** | None applied | The old build guide drafted a "≤ 100 NLI tokens" filter, but that document describes a *different* experiment design than the submitted proposal, and no agreed rule exists in the repo. Lengths are recorded instead; zero selected records even hit my flag thresholds. |
| **Where dev comes from** | Official `train` only | Your brief, and it keeps the official test split untouched for the held-out sweep. |
| **`source_group_id`** | Content hash of `{question, passages}`, not the raw `source_id` | Catches identical content republished under a different ID. In this corpus there are zero such duplicates so it maps 1:1, but the check exists and is unit-tested with a synthetic duplicate. |
| **Official labels in `original_*.jsonl`** | Kept | Your brief scoped the hiding requirement specifically to the review CSV ("preserve them in the base JSONL files"). The CSV that humans actually read has them withheld. |
| **Report refusal duplicates, don't remove** | Reported | 17 records share the exact refusal string across both splits. Their evidence and questions differ, so every `pair_sha256` is unique. Your brief explicitly says repeated answer text alone is not leakage. |

## Assumptions worth knowing

- **Character-to-token proxy.** The 512-token-limit analysis in report §7 uses ~4
  characters/token, not a real tokenizer (installing `transformers` was outside this
  stage's scope). The conclusion — whole-evidence pairing blows the limit on roughly half
  the records, per-passage pairing on ~2% — is robust to a fairly wide error in that ratio,
  but confirm with the real tokenizer before fixing the detector design.
- **`answer_id` format** is `ragtruth-qa-<official response id>`. If you later add a second
  corpus, the prefix keeps namespaces separate.
- **Seed 42** as specified. The whole selection changes if anyone edits
  `configs/data_prep.yaml`, so treat that file as frozen from now on.

## What I deliberately did not do

- No evidence perturbations, no detectors, no thresholds, no human labels — out of scope
  for stage 1, and your brief was explicit.
- **No `git init`.** The project is not under version control, which is why
  `code_revision` is `null` in the manifest. Creating the repo under the right account and
  remote is yours to do — I did not want to stamp authorship or a remote on your behalf.
  A `.gitignore` is ready. Once initialised, re-running preparation fills in the revision
  automatically.
- No modification of your four original planning documents.
- No synthetic examples, no target reduction, no resampling for a nicer class balance.

## Environment changes I made

All inside `/Users/paxpan/Desktop/project`, nothing system-wide:

- Created `.venv/` (project-local virtualenv, Python 3.14.8) with **PyYAML 6.0.3** as the
  only installed package. Delete the folder to remove it entirely.
- Created `configs/`, `scripts/`, `src/`, `tests/`, `data/`, `reports/`, `docs/` (`docs/`
  is currently empty — I left it for the annotation guideline).
- Downloaded 36 MB of official corpus into `data/raw/ragtruth/` (gitignored).

Scratch work (tamper tests, backups) went to the session scratchpad outside your project
and does not need cleaning up.

## Shareable handoff page

Because the project is not yet on a remote, B and C cannot open anything in this folder. I
published the handoff as a private web page so you can send them a link:

https://claude.ai/code/artifact/b8fc839a-2fbd-4b2f-bccf-726398af4196

It is private until you share it from the page's share menu. Source lives in
`reports/handoff_page.html`; re-publishing that file updates the same link.

## Repository created (follow-up, same session)

Pushed to `git@github.com:xrpax/rag-hallucination` (private, created empty by Pax).
First commit `06949e3`, branch `main`, authored as Pax Pan <paxinranpan@gmail.com> with no
agent co-author trailer, at Pax's request. Identity was set locally in the repo only; the
global git config is untouched. Auth uses the existing SSH key, already recognised as
`xrpax` — no token or `gh` CLI involved.

The five pre-existing planning documents (both proposal PDFs, the course handout, the two
HTML guides) are gitignored at Pax's request and remain on local disk.
`reports/handoff_page.html` is tracked, being written for this repo rather than a prior doc.

Full detail, including how to reconstruct the state from nothing, is in
[../docs/repo_setup.md](../docs/repo_setup.md).

One bug found and fixed while testing the teammate experience: `validate_base_data.py`
crashed with a raw traceback on a fresh clone that lacked the raw corpus. It now skips the
eight raw-comparison checks with an explanation, runs the other 41, and states plainly that
the run is not a complete verification.

## Variant validator added (follow-up)

`src/validate_variants.py` + `configs/variants.yaml` + `docs/variant_contract.md` now
enforce the contract between the three condition files, so "don't modify the answer" is
checked rather than merely written down. 27 new tests, 64 total.

Verified against eight deliberately broken condition files (edited answer, chopped
original passage, unperturbed no-op, blank required metadata, filler drawn from the item's
own source, broken base link, label set while pending, dropped record). Each was caught
and named by ID; exit code 1.

One asymmetry fixed along the way: A's `original_*.jsonl` lacked `base_pair_sha256`, which
the contract requires of B and C. Rather than special-case A's own condition, the field
was added so all condition files share one shape. This changed only the two `original_*`
digests — the base dataset itself is byte-identical, and the report's digest table was
updated.

## Things I want your decision on

1. **Refusal answers — the one that actually affects results.** 68 of 500 records (13.6%)
   involve "Unable to answer based on given passages". For a refusal, "support removed" is
   nearly a no-op and "contradictory evidence" has no claim to contradict, so these records
   may dilute both H1 and H2. I kept them because excluding them would mean filtering on
   anticipated experimental behaviour. Decide before the sweep: keep as a reported
   subgroup (my recommendation), or pre-register exclusion and re-run.
2. **Evidence chunking**, per the token measurement above. Affects what "passage-level"
   even means operationally.
3. **Whether to `git init`** and where the remote lives.
4. **The annotation guideline** is not written. It is a prerequisite for B and C starting
   annotation, and `implicit_true` spans (26 records where the only official flags are
   "true but not in the context") are the most likely source of annotator disagreement.
   Worth one worked example each for `supported` / `contradicted` / `insufficient` /
   `conflict`.

## One thing outside this task that you should see

The two HTML guides in the project root describe a **different experiment** from the
submitted proposal: three detectors built on one shared DeBERTa model with sentence-level
vs passage-level granularity as the thesis, four conditions, and 50 hand-written synthetic
"Zorlon" worlds. The submitted `proposal_paxpan.pdf` has four detectors, three conditions,
RAGTruth only, and no granularity thesis. I built stage 1 against the **submitted
proposal**, since that is what was graded and what the TA feedback addresses. The HTML
documents' repository layout and verification checklist are still useful; their experiment
design is stale and will mislead B and C if they read it as current.

## Revision: balanced classes and pure refusals excluded (2026-11-21, member B)

Made on branch `b/irrelevant-condition` by Shiqi (member B), with Claude Code assisting.
It changes the frozen selection config, so it is a **proposal for team sign-off**, not
yet the shared dataset. Nothing reaches `main` until the team agrees.

**What changed, and why**

| Change | Detail | Why |
|---|---|---|
| Pure refusals excluded | New eligibility rule `exclude_pure_refusals` with an explicit list of refusal texts. 236 QA responses excluded (210 from the dev pool, 26 from the test pool). | Resolves open decision 1 above: an answer that is only a refusal makes no claim, so no evidence perturbation can change whether it is supported. Decided before any detector was run. |
| Refuse-and-explain answers kept | Only whole-answer matches count as pure. 63 selected records contain the refusal string inside a longer answer; 37 of them are officially hallucinated. | They make checkable claims about the evidence. |
| Stratified sampling | `targets.per_class`: dev 100 hallucinated + 100 clean, test 150 + 150. New `sample_stratified()`; one `random.Random(42)` per split, hallucinated stratum drawn first. | Uniform sampling gave only 58 hallucinated test records, too few to measure miss rates under perturbation. |
| Validator | 3 new checks: exact class balance per split, no pure refusals. 52 checks total (44 without the raw corpus). | So the new rules are enforced, not just documented. |
| Tests | 11 new tests (refusal matching and exclusion, stratified counts, determinism, order independence, shortfall raises, balance in the real outputs). 75 total. | |

**Verified:** inspect-only feasibility first (test hallucinated stratum: 160 eligible for
150 needed — the binding constraint); full prepare; a second prepare reproduced all five
output files byte-identically; 52/52 base checks; 28/28 variant checks on the original
condition; 75/75 tests. The two new checks were tested against a scratch copy with one
answer replaced by the refusal string and one class flipped: both failed by name, exit 1.

**Consequences the team should know**

- All 500 records were re-drawn; every digest changed. Any condition file built on the
  previous version must be rebuilt. (None had been committed.)
- Prevalence is 50% by design. Use AUROC, balanced accuracy and per-class rates; state
  the prevalence or reweight for precision, F1 and accuracy. Pick thresholds on dev with
  a prevalence-insensitive criterion.
- The generating-model mix is no longer near-even (llama-2-7b-chat largest), because
  hallucination rates differ by model.
- Test now has 133 sources (was 140); the hallucinated stratum is 150 of 160 available.

**Updated documents:** `configs/data_prep.yaml`, `reports/data_prep_report.md` (new §0
and every affected count), `README.md`, `docs/repo_setup.md`, `reports/handoff_page.html`.
The published handoff page link still shows the old version until someone re-publishes it.

## Stage 2: three levels of irrelevant evidence (2026-11-21, member B)

Built on branch `b/irrelevant-condition` by Shiqi (member B), with Claude Code assisting,
on top of the balanced base dataset above. Design and workflow:
[../docs/irrelevant_levels.md](../docs/irrelevant_levels.md).

**What exists now**

- Three conditions replacing the single `irrelevant` one in the contract:
  `irrelevant_random`, `irrelevant_topical`, `irrelevant_nearmiss`. Each requires a
  review label the level accepts (new `accept_relations` rule in `configs/variants.yaml`,
  enforced by a new check in `src/validate_variants.py`).
- Distractor source: MS MARCO v2.1 train, pinned to Hugging Face revision `a47ee7a`
  (`scripts/download_msmarco.sh`, checksums verified). All 313 base questions match an MS
  MARCO query.
- `src/irrelevant_candidates.py`: up to 5 ranked candidates per (source, level), all 939
  items filled; `data/stage2/irrelevant_candidates.jsonl` (tracked) and the round-1
  review workbook `data/review/irrelevant/round_01.xlsx`. Reruns are byte-identical.
- `src/irrelevant_build.py`: resolves labels into accepted / pending / next round /
  exhausted; issues follow-up rounds; writes the condition files only when every item is
  accepted.
- `src/irrelevant_llm_judge.py`: local Ollama model proofreads accepted labels; results
  stored with model digest, prompt hash and raw output; disagreements go to an
  adjudication workbook. The judge never overrides a human.
- `docs/irrelevant_review_guide.md` for reviewers, with real worked examples.
- 15 new tests (90 total), including a simulated full cycle: label, reject, next round,
  judge with a fake backend, adjudicate, final files passing the contract validator.

**Decisions made, and why**

| Decision | Choice | Why |
|---|---|---|
| Source of distractors | MS MARCO's own retrieved passages | Real retrieval output; near-miss = what Bing returned for the same question but RAGTruth did not use. |
| Review unit | (source, level), 939 items | All responses to a source share the evidence, so they share the distractor. |
| Blind review | Reviewers see no level, rank or donor query | Label what is there, not what it is meant to be. |
| Labels | 5 relations; the level's accept rule maps label to accept/reject | One label set for humans and judge makes agreement directly comparable. |
| Tie-break guidance | Torn between related_no_answer and helps_answer → helps_answer | A distractor that secretly helps changes the correct verdict; a rejection only costs a review row. |
| Shared insert slot | Drawn once per source, used at all three levels | Levels then differ only in relatedness. |
| Near-miss fallback | Most similar other queries when no same-question passage qualifies (6 of 313 at rank 1) | Every unused passage answered the question for those 6. Recorded per record as `nearmiss_tier`. |
| Judge model | qwen2.5:7b-instruct via Ollama, temperature 0, seed 42 | Local and reproducible, no API key. Must not double as an evaluated checker. |

**Not done yet:** manual review of round 1 (and follow-up rounds), the LLM judge run (Ollama
is not installed on this machine), adjudication, and therefore the final condition files.
`irrelevant_build.py` refuses to produce them before review is complete.

## Stage 2 revised: Codex annotation first, then manual check (2026-11-21, member B)

Supersedes the review workflow in the entry above. Shiqi decided to use Codex with
GPT-6.1 sol for the first-pass annotation and to check its labels by hand, instead of
human labelling followed by an LLM-judge proofread.

**Removed:** `src/irrelevant_llm_judge.py`, its prompt (`configs/prompts/`), the
`llm_judge` config block, adjudication workbooks, and the blind round-1 labelling
workbook. Ollama is no longer needed.

**New order of checking, per round:**
1. `irrelevant_candidates.py` / `irrelevant_build.py` write blind tasks,
   `data/review/irrelevant/round_NN_tasks.jsonl`.
2. Codex (GPT-6.1 sol) writes `round_NN_ai_labels.jsonl` using the prompt in
   `docs/irrelevant_codex_annotation.md`: one label plus a one-sentence rationale per
   task, no keyword heuristics.
3. `irrelevant_build.py` validates the AI labels (every task once, known labels, valid
   JSON) and writes `round_NN_check.xlsx`.
4. A person marks every AI label `ok`, or `wrong` plus `corrected_relation`
   (`docs/irrelevant_manual_check_guide.md`). The human decision is final.
5. `irrelevant_build.py` issues replacement tasks for rejected items, or writes the
   condition files once every item is accepted.

Records now carry `ai_relation`, `ai_rationale`, `ai_annotator`, `human_check`,
`corrected_relation`, `checker`, and `review_status` (`ai_label_confirmed` /
`ai_label_corrected`), so the AI's correction rate can be reported. The contract rule is
unchanged: `review_relation` (the final label) must be one the level accepts.

**Unchanged:** candidates (same file, byte-identical), insert slots (random, shared across
levels), level accept rules, record shape.

**Verified:** 89 tests (6 new for the annotation cycle: waiting for complete AI labels,
bad AI labels rejected by line, wrong-without-correction rejected, human override and
level-specific acceptance, full cycle to validated files, exhaustion). A rehearsal on the
real data in a scratch copy, with a stand-in for Codex and the checker (30 corrections):
939 tasks → check sheet → 30 replacement tasks in round 2 → six condition files, 500
records per level, zero validator failures. The rehearsal files were deleted; nothing in
the repo came from it.

**Next:** run Codex on `round_01_tasks.jsonl` (939 tasks), then the manual check.

## Stage 2: near-miss dropped, two levels kept (2026-11-22, member B)

Shiqi ran Codex (GPT-6.1 sol) on rounds 1 and 2 and checked every AI label by hand:
939 + 403 = 1,342 labels, all marked ok (no corrections). Ten-row spot checks of the
accepted passages from each round agreed with the labels.

**Decision: drop the near-miss level; keep random and topical.**

| | |
|---|---|
| Evidence | 545 near-miss candidates judged over two rounds; 375 (69%) helped answer the question, 119 were acceptable. Only 119 of 313 sources had an acceptable near-miss passage, and most open sources had few or no same-question passages left. |
| Why not top up or merge | Topping up from similar questions would make near-miss mostly a copy of topical. A merged "related" level would give a same-question passage only where one happened to be acceptable, confounding relatedness with question type. |
| What remains | Two uniform levels, random and topical, differing only in relatedness. |
| Kept as a finding | For most questions, the passages a real retriever returned but RAGTruth did not use do answer the question. Reported in docs/irrelevant_levels.md; the near-miss annotations stay in round_01_* and round_02_*. |

**Changes:** near-miss removed from `configs/irrelevant_levels.yaml`,
`configs/variants.yaml`, the candidate script and the build; four condition files instead
of six. `n_candidates` raised from 5 to 10 so open topical items do not run out; verified
that ranks 1–5 and insert slots of all 626 random/topical items are byte-identical to
before, so no check was invalidated. Round 3 regenerated before any labelling: 93 tasks
(92 topical, 1 random) instead of 287. Tests updated (90 pass), including one asserting
near-miss is not a condition.

**Also in this commit:** round 1–2 AI labels and check sheets (Numbers export, read by
header row since Numbers can rename sheets); `.numbers` working copies gitignored; the
stale LLM-judge comment removed from `requirements.txt`.

**Status after round 2:** random 312/313, topical 221/313. Next: Codex on round 3.

## Stage 2: rounds 3–5, topical extension (2026-11-22, member B)

Rounds 3–5 annotated by Codex and checked by Shiqi (218 more labels, all ok). After round 5:
random 313/313, topical 260/313. Topical acceptance fell 27% → 13% → 9% per round, with
rejections split between unrelated and helps_answer, so the 53 open items would likely
have exhausted their 10 candidates.

`src/irrelevant_extend_topical.py` added 509 candidates to those 53 items only (wider pool
of 2,000 similar queries; ≥2 shared topic words; ≤12% answer coverage; relaxed tier for
niche questions with <3 strict hits). New candidates are ranked right after the annotated
ones; annotated ranks and insert slots are unchanged (asserted by the script and verified
against a backup: the other 573 items are byte-identical). Round 6 was first issued from
the old rank 6 and immediately regenerated, before any labelling, so it uses the new
candidates: 53 tasks. Tests added (94 pass).

## Stage 2: manual round to finish topical (2026-11-23, member B)

After round 9, random was complete (313/313) and topical at 281/313, with 32 items open and
Codex rounds accepting only a few each. Shiqi chose to finish by labelling directly.

- New `irrelevant_build.py --manual-round`: one workbook (`round_NN_manual.xlsx`) with every
  remaining candidate of every open item, in rank order, for a person to label directly;
  labelled until the first acceptable passage per question. Not blind (rank and needed
  label shown), unlike the Codex rounds.
- The round-9 candidates (AI-labelled, check sheet unfilled) are each question's first row;
  a manual label there counts as the check. Conflicts with a filled check sheet stop the
  build.
- New record status `human_labelled`; reader finds sheets by `relation` as well as
  `human_check` columns.
- Round 10 written: 32 items, 363 rows (331 never labelled). Rehearsed on a scratch copy:
  all 313 topical resolved, four condition files, zero validator failures. 96 tests pass
  (2 new: manual-round flow, check/manual conflict).

## Stage 2: web passages for the last 30 topical items (2026-11-23, member B)

Shiqi asked to fill the remaining topical items with real web passages under the
topical rule instead of more MS MARCO rounds.

- Four search agents found one verbatim web excerpt per open item (32 questions; 2 were
  accepted from round 9 meanwhile, so 30 used). First pass: 13 passed the automatic rules;
  16 lacked an exact topic word and 1 was too long, so 17 were replaced.
- All 32 passages verified verbatim against the live pages.
- New `src/irrelevant_add_custom.py` validates and inserts them (`data/stage2/custom_passages.jsonl`);
  annotated candidates unchanged (verified). The unfilled round-10 manual sheet from
  earlier the same day was removed and regenerated so the web passage is each question's
  first row (30 questions, 339 rows).
- Flagged for the labeller as borderline: PSA (says PSA is in prostate tissue), Magellan
  (behavioral health managed care), raffle (raffles dispose of high-value items), hickey
  (medical complications), rust (Photoshop rust-effects marketing — check against the
  row's original passages), urine (opens mid-paragraph; sunlight can change colour),
  passive voice (meets the word rule only via "for example").
- Tests: 2 new (custom insertion/build, refuse while a manual round is open); all pass.

## Stage 2: round 10 checked; round 11 replaced with web passages (2026-11-23, member B)

- Round 10 (30 web passages, Codex labels + manual check): 26 accepted. Rejected: passive
  voice and comma (`unrelated`, too far), climate write-up and tobiano (`helps_answer`, too
  close). Topical 309/313.
- Round 11 had been issued with the next MS MARCO candidates and labelled by Codex, but not
  checked. At Shiqi's request it was replaced: its two files were moved, not deleted, to
  `data/review/irrelevant/superseded/` (the build ignores that folder), and a search agent
  found new web passages for the 4, told why each previous one was rejected. All 4 verbatim
  on their pages and pass the rules; appended to `data/stage2/custom_passages.jsonl` (34
  entries) and inserted. New `round_11_tasks.jsonl`: 4 tasks, all web passages.
- Test fix: the "no passage at two levels" test now identifies web passages by URL + text,
  since one page (Comma) supplied two different excerpts for the same question.

## Stage 2 handoff page (2026-11-25, member B)

`reports/handoff_irrelevant.html`: one-page summary of the two irrelevant conditions, how passages were sourced and checked (all 11 rounds), the decisions (near-miss dropped, Codex-then-human order, extension and web passages), verification, open items, and a table of what was changed in Pax's stage-1 setup. Same styling as Pax's `handoff_page.html`, which is unchanged by this. All figures were computed from the committed round files and condition files.
