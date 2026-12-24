# Old result files and where they are now

The first results (M0 and M1, one seed) used a one-file-per-model layout: `data/results/<S>_<model>.json` (τ and
metrics) plus `data/results/scores/<S>_<model>.parquet` (score of every essay). They were replaced by one folder per
checkpoint (S1) or per job (S3 and later). An old file can still be read from git, e.g.
`git show 1ed63e5~1:data/results/scores/S1_m1_binoculars_olmo2_1b.parquet` (the commit before the S1 ones were removed).

## S1: removed, replaced by the three-seed S1 export

| Old file | Now | Same content? |
|---|---|---|
| `scores/S1_m1_binoculars_olmo2_1b.parquet` | `S1/m1_binoculars_olmo2_1b/scores.parquet` | yes: identical (11,088 rows; M1 has no seed) |
| `scores/S1_m0_tfidf_logreg.parquet` | `S1/m0_tfidf_logreg_s0/scores.parquet` (and `_s1`, `_s2`) | rerun: same rows (18,950), scores differ slightly (max 0.002); Test A / B TPR and FPR unchanged |
| `scores/S1_m0_style_hgb.parquet` | `S1/m0_style_hgb_s0/scores.parquet` (and `_s1`, `_s2`) | rerun: same rows, scores differ (max 0.24); Test B TPR 49.4 → 49.6 |
| `scores/S1_m0_tfidf_style_logreg.parquet` | `S1/m0_tfidf_style_logreg_s0/scores.parquet` (and `_s1`, `_s2`) | rerun: same rows, scores differ (max 0.07) |
| `S1_<model>.json` | split in the same folder: `replay.json` (metrics per part and family), `calibration.json` (τ, target FPR), `metadata.json` (model), `run.json` (command, environment, hashes) | |

The S1 files of M2 and M3 never existed in this layout. All S1 checkpoints are in `S1/<checkpoint>/`, summed up in
`S1/summary.csv`.

## S3: still in the repo, superseded

| Old file | Now (one job per fold: `all`, `gemma4_e4b`, `gpt_oss_20b`, `llama_8b`, `mistral_8b`, `qwen_9b`) | Same content? |
|---|---|---|
| `scores/S3_m1_binoculars_olmo2_1b.parquet`, `S3_m1_binoculars_olmo2_1b.json` | `S3/s3_m1_s0_<fold>/scores/S3_m1_binoculars_olmo2_1b.parquet`, `S3/s3_m1_s0_<fold>/S3_m1_binoculars_olmo2_1b.json` | same scores on the shared rows; the new runs add the `llama_3b` essays of fold `all` test (98) |
| `scores/S3_m0_tfidf_logreg.parquet`, `S3_m0_tfidf_logreg.json` | `S3/s3_m0_s0_<fold>/scores/S3_m0_tfidf_logreg_s0.parquet`, `S3/s3_m0_s0_<fold>/S3_m0_tfidf_logreg_s0.json` | rerun: scores differ (max 0.33); the new runs add the `llama_3b` essays of fold `all` test and `test_typos` (98 + 98) |

The report uses only the new files (`S1/`, `S3/`, and the `*_report_*.csv` built from them).
