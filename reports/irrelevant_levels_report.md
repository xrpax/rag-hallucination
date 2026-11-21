# Stage 2 — irrelevant-evidence candidates (generated)

Written by `src/irrelevant_candidates.py`. Do not edit by hand; re-run the script. Design and rationale: `configs/irrelevant_levels.yaml`, `docs/irrelevant_review_guide.md`.

- MS MARCO v2.1 train @ `a47ee7aae8d7d466ba15f9f0bfac3b3681087b3a`: 808,731 queries in 7 shards
- RAGTruth QA questions excluded from random/topical pools: 989 MS MARCO rows
- Random pool: 20,000 sampled non-RAGTruth queries
- Sources: 313 (500 records); unmatched to an MS MARCO query: 0
- Candidates per item (max): 5

| Level | Items | With >= 1 candidate | Mean candidates | Median answer coverage (rank 1) | Median question overlap (rank 1) | Median length factor (rank 1) |
|---|---|---|---|---|---|---|
| random | 313 | 313 | 5.00 | 0.000 | 0.0 | 0.97 |
| topical | 313 | 313 | 5.00 | 0.069 | 1.0 | 1.00 |
| nearmiss | 313 | 313 | 5.00 | 0.115 | 2.0 | 0.90 |

Insert position per source (shared by all levels): {1: 81, 2: 59, 3: 79, 4: 94}

Inputs (SHA-256):

- `data/raw/msmarco/train-00000-of-00007.parquet` `c92b58a2f53fbbe3cb6a24dadeafaaa7c0cf6f231eb99b95910d6b339812cffc`
- `data/raw/msmarco/train-00001-of-00007.parquet` `7b8feabe6fce4896f57eb27bc116c634a28b6bc28bf26a70aaa42d60c4745058`
- `data/raw/msmarco/train-00002-of-00007.parquet` `5ecc1666b6f00c5178a862473e35565be9dc45cfdcbb8955246fb0d25187fad1`
- `data/raw/msmarco/train-00003-of-00007.parquet` `c7cfc7eac63fe85ba1bfea309e04f44d8a28fd2800a4d2e6632cba4fb9bbb413`
- `data/raw/msmarco/train-00004-of-00007.parquet` `4f4cdc310668f4d8e0f4ce166151d2c42f2c8690fd9baa093077e9dbddd1e5fd`
- `data/raw/msmarco/train-00005-of-00007.parquet` `7746c5633447a23708372c973e46d606783a6ce5aeb2b1f54819c1bed2f24e70`
- `data/raw/msmarco/train-00006-of-00007.parquet` `31def634615297347937066c2728d28e6d77aa4b99723ad19f81b6ceee523416`
