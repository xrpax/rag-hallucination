# Repository setup — what was done, and how to get back to it

A record of how this repo was created, so the state is reconstructible and nothing here
has to be remembered.

## The repo

| | |
|---|---|
| Remote | `git@github.com:xrpax/rag-hallucination` (private) |
| Created | 2026-11-19, empty, by Pax |
| First commit | `06949e3` — "Stage 1: shared base dataset from RAGTruth QA" |
| Branch | `main` |
| Authored as | `Pax Pan <paxinranpan@gmail.com>` (author and committer) |

The identity was set **locally in this repo only**:

```bash
git config user.name  "Pax Pan"
git config user.email "paxinranpan@gmail.com"
```

Your global git config is still empty — nothing was changed outside this folder. If you
clone this repo elsewhere you will need to set the identity again, or set it globally.

Authentication is via your existing SSH key (`~/.ssh/id_ed25519`), which GitHub already
recognises as `xrpax`. No token, no `gh` CLI, no credential helper is involved. The remote
is therefore an SSH URL, not HTTPS.

## What is tracked, and what is not

Tracked (266 files, ~121 MB): `src/`, `tests/`, `scripts/`, `configs/`, `reports/`,
`data/processed/`, `data/review/`, `requirements/`, `poster/`, `finalreport/`, `README.md`,
`.gitignore`.

Most of that size is `outputs/*/`**`pairs.jsonl`** — the per-pair detector scores, kept by
the 2026-12-01 team decision so every number in the report can be rechecked without
re-running a model. They compress well; the packed history is about 28 MB.

| Directory | Holds |
|---|---|
| `requirements/` | pinned dependency sets — base, plus one per detector |
| `poster/` | the course E-Poster template and the submitted 24×36 poster |
| `finalreport/` | the ACM submission template for the final report |

Deliberately **not** tracked:

| Ignored | Why |
|---|---|
| `project_proposal.pdf`, `proposal_paxpan.pdf`, `proposal_overview.html`, `proposal_build_guide.html`, `group-7_feedback.html` | The planning documents that predate the repo. Still on Pax's disk; kept out of the published repo by request. |
| `data/raw/` | 36 MB, and exactly reproducible from a pinned commit via `scripts/download_ragtruth.sh`. |
| `.venv/` | Local environment; rebuild from `requirements/requirements.txt`. |
| `.DS_Store` | macOS noise. |

`reports/handoff_page.html` **is** tracked — it was written for this repo as the
teammate-facing handoff, not one of the pre-existing documents.

## Reconstructing the state from nothing

```bash
git clone git@github.com:xrpax/rag-hallucination.git
cd rag-hallucination
python3 -m venv .venv && ./.venv/bin/python -m pip install -r requirements/requirements.txt
bash scripts/download_ragtruth.sh          # only needed for full validation / re-prep
./.venv/bin/python src/validate_base_data.py --config configs/data_prep.yaml
```

Expected: **52/52 checks pass** with the raw corpus present, **44/44** without it (the
eight checks that compare stored text against the original fields are skipped, and the run
says so).

To regenerate the dataset itself and confirm it is byte-identical:

```bash
./.venv/bin/python src/prepare_base_data.py --config configs/data_prep.yaml
shasum -a 256 data/processed/base_dev.jsonl
# expect 8c4be27eb124ed0572161ca42e0b019e5de8fca726ae872032c1918f1b59c36f  (2026-11-21 balanced revision)
```

The five expected digests are in `reports/data_prep_report.md` §10.

## Note on the manifest

`selection_manifest.json` records `code_revision`. It was `null` in the first commit
because the repo did not exist yet when the dataset was built. Re-running preparation now
stamps the current commit SHA into it. That is a one-line diff in the manifest and does
**not** change the dataset — the five output digests are unaffected.

## Working agreement (proposed, not yet agreed)

Three people on one repo with no convention will collide. Suggested, for the team to
confirm or replace:

- Work on a branch named `b/<topic>` or `c/<topic>`; open a PR rather than pushing to
  `main`.
- Never edit `configs/data_prep.yaml` or anything in `data/processed/` — those define the
  shared dataset. If a change is genuinely needed, raise it so all three of us re-run and
  re-validate together.
- Run `./.venv/bin/python -m unittest discover -s tests` before pushing.
- Condition files go in `data/processed/` under their own names
  (`irrelevant_*.jsonl`, `contradictory_*.jsonl`); do not overwrite `base_*` or
  `original_*`.

## Related records

- `reports/data_prep_report.md` — the dataset itself: schema mapping, counts, decisions.
- `reports/session_log.md` — what was decided during preparation and why.
- `reports/handoff_page.html` — shareable version for teammates, also published at
  https://claude.ai/code/artifact/b8fc839a-2fbd-4b2f-bccf-726398af4196
