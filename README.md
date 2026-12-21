# Detecting AI-generated student essays under LLM drift

Research pipeline for a rebuilt version of the Kaggle competition *LLM – Detect AI Generated Text*. The AI side of the
data is regenerated with five new LLM families (Gemma 4 E4B, gpt-oss-20B, Llama-3.1-8B, Ministral-3-8B, Qwen3.5-9B),
plus DeepSeek V4 Flash (an unseen developer) and Llama-3.2-3B (a smaller model of a seen family) for testing only.
The human side is PERSUADE 2.0. Detectors are tested on two questions:

- **RQ1, drift (S1):** trained on DAIGT V2 (2023 generators), scored on held-out DAIGT AI (**Test A**) and on the new
  AI (**Test B**), against the same human test essays. **Test C:** an old and a new model of the same family write
  the same jobs (Llama-2-7B-chat → Llama-3.1-8B, Mistral-7B v0.1 → Ministral-3-8B).
- **RQ2, generalization:** **S3** leaves one family out (LOFO, 5 folds) and a model trained on all five scores the
  unseen generators; **S4** holds out prompts (5 folds of 3 prompts, with the in-prompt control **S4C**); **S5** holds
  out a family and prompts at the same time.

Detectors: **M0** TF-IDF / stylometry baselines, **M1** Binoculars (zero-shot), **M2** CNN on token log-probabilities,
**M3** DeBERTa-v3 text-only and fused with the log-prob branch (softmax and kNN read-outs), **M4** a small LLM with
LoRA as a classifier (SmolLM2-1.7B; Llama-3.2-1B to test a same-family backbone).

## Results at a glance

Metric: TPR (% of AI essays caught) at the threshold τ that flags 1% of the validation humans, with the false-positive
rate τ actually gives on the test humans next to it; 95% bootstrap CIs over essays; 3 seeds for M2–M4 unless noted.

| | Hypothesis | Result |
|---|---|---|
| H1a | Text-only models lose ≥ 20 points from Test A to Test B | **M0 yes** (loses 23–42), **M3-text no** (loses 1.2 [0.8, 1.6]) |
| H1b | On the same jobs, the newer model of a family is harder to catch | M0: yes on both pairs (except TF-IDF+style on Mistral); M1 / M2 / M3: yes on the Mistral pair (M3 100 → 97), not on the Llama pair |
| H1c | M1 and M3 fusion lose less than text-only models | **Yes**: fusion loses 0.6, 0.6 [0.4, 0.9] less than M3-text; M1 less than M0, more than M3-text |
| H1d | 50 new-family essays added to the kNN index (TFIA) recover ≥ 50% of the drop | **No** on DeepSeek (33% / 9%); 59–69% on the held-out Llama-3.1-8B fold of S3 |
| H2a | Fusion beats M3-text and M2 by ≥ 3 points (S3) | **Partly**: +4.1 [3.4, 4.8] over M2, +1.7 over M3-text |
| H2b | SupCon beats cross-entropy, kNN beats softmax | **No**: SupCon helps M3-text on DeepSeek (+3.8) only; kNN never beats softmax |
| H2c | TF-IDF drops the most under a prompt change (S4) | **No by the rule, but close**: TF-IDF −10.0, TF-IDF+style −10.7, M3 / M4 ≤ 0.3; TF-IDF's test FPR 1.0 → 5.4% |
| H2d | New prompts + new family (S5) is the hardest for every model | **Partly**: harder than both S3 and S4 for M0, M2 and M3-text kNN; M3 softmax still 98.6–99.2 in S5 |

Also measured: M4 reaches M3 fusion's level (S1 Test B 99.7, S3 LOFO 99.8) with the highest test FPR (1.3–1.5%); a
Llama backbone does not catch the held-out Llama family better (advantage −1.4 [−2.3, −0.7]); on a held-out prompt
the lexical M0 flags up to 25% of that prompt's human essays and M4 up to 12% (`report_thresholds`).

Numbers: `data/results/*_report_*.csv`. Figures: `data/results/figures/`. Notebooks with their outputs (readable on
GitHub): `notebooks/models/`.

## Repository layout

```text
deep-learning-project/
├── README.md, pyproject.toml, .gitattributes (data byte-identical, large files in LFS), .gitignore
├── src/                    the `src` package, one subpackage per stage (run from the repo root: python -m src.<stage>)
│   ├── preprocessing/      normalization and cleaning (same for every class), typo-injected copies
│   ├── splits/             human pools, DAIGT preparation, near-duplicates, scenario assignments S1–S5, loading
│   ├── eda/                style statistics
│   ├── models/             detectors M0–M4, log-prob extraction, shared training loop, checkpoints
│   └── evaluation/         metrics, scenario runners, Kaggle import, report tables, threshold checks
├── tests/                  one folder per package (tiny offline models, no download)
├── notebooks/              local CPU notebooks by stage; models/ = reports; kaggle/ = GPU notebook records
├── scripts/                GPU entry points (setup, log-prob, training)
├── reports/                EDA figure gallery
└── data/                   inputs and every result (versioned; files > 100 MB in Git LFS)
```

### `src/`

| Module | Does |
|---|---|
| `preprocessing/` `clean.py`, `normalize.py`, `typos.py` | normalize and filter essays; 1%-of-words typo copies of the test sets |
| `splits/` `pools.py`, `daigt.py`, `minhash.py` | PERSUADE pools (A val / test, C, D), DAIGT cleaning and overlap removal (exact + MinHash) |
| `splits/` `assign.py`, `load.py`, `tfia.py` | `assignments.parquet` for S1, S3, S4, S4C, S5 with leakage checks; split loading; TFIA support draws |
| `eda/compare.py` | style statistics by group |
| `models/` `tfidf.py`, `style.py` | M0: TF-IDF → logistic regression; 27 stylometric rates → gradient boosting; both together |
| `models/` `logprob.py`, `binoculars.py`, `logprob_cnn.py` | per-token log-prob store of an LM pair; M1 Binoculars; M2 CNN + Transformer |
| `models/` `deberta.py`, `span.py` | M3-text and M3 fusion (DeBERTa-v3 on a 128 + 382-token head + tail span), kNN read-out, SupCon option |
| `models/llm_lora.py` | M4: decoder LM + LoRA classification head |
| `models/` `train.py`, `checkpoint.py`, `assets.py` | shared training loop, checkpoint save / load with hashes, offline model lookup |
| `evaluation/` `drift.py`, `lofo.py`, `cli.py` | S1 runner; fold runner for S3 / S4 / S4C / S5; `python -m src.evaluation {s1,s3,s4,s4c,s5}` |
| `evaluation/` `score.py`, `reproduce.py`, `rescore.py`, `embed.py` | score a new part with a saved checkpoint, replay check, FP32 rescore, kNN embeddings |
| `evaluation/collect.py` | import a Kaggle export zip into `data/results/` (never overwrites) |
| `evaluation/` `metrics.py`, `report.py`, `s3_report.py`, `tfia.py`, `thresholds.py` | τ and bootstrap CIs; S1 / Test C tables; S3 / S4 / S5 tables (H2a, H2c, H2d, family overlap); TFIA; threshold checks |

### `data/`

| Path | Content |
|---|---|
| `external/` | DAIGT V2 train (`daigt.csv`, LFS), PERSUADE essays and prompts (`context.json`), generation fact sheets |
| `generated/<model>.jsonl` | raw outputs of each generator (main five, DeepSeek, `llama_3b`, Test C controls) |
| `interim/` | cleaned essays (`clean/`), cleaned DAIGT (`daigt/`, LFS) |
| `processed/` | `pools.jsonl`, `assignments.parquet` (every scenario and fold), `s1/` parquet files, TFIA draws; the log-prob store `logprob/` is not versioned (attached to Kaggle sessions) |
| `eda/` | EDA tables |
| `results/<scenario>/<job>/` | one run: metrics JSON with τ per fold, per-essay scores (`scores/*.parquet`), replay check. `S1/<checkpoint>/` also holds `test_C/`, `test_W/` |
| `results/S1_supcon/`, `tfia/`, `tfia_s3/` | SupCon runs; TFIA results (embeddings `*.npz` not versioned) |
| `results/kaggle/<export>/` | job table and logs of each Kaggle session, one folder per export zip |
| `results/*_report_*.csv`, `results/figures/` | report tables and figures (from `notebooks/models/`) |

### `notebooks/`

Local, CPU, in this order (each finds the repo root itself):

| Notebook | Does | Writes |
|---|---|---|
| `eda_s1` | shortcuts between DAIGT and the new AI, findings → decisions | `data/eda/` |
| `preprocess_s1` | clean → pools → DAIGT overlap removal → assignments | `data/processed/` |
| `features_s1` | stylometric, TF-IDF and log-prob features (train / val only) | `data/eda/` |
| `models/train_m0_s1` | the three M0 baselines on S1 | `data/results/` |
| `models/report_s1` | S1: TPR with CIs, H1a, H1c, Test C (H1b), SupCon (H2b), `llama_3b`, M4 family overlap on Test B | `S1_report_*.csv` |
| `models/report_s3` | S3: LOFO, unseen generators, H2a, M4 family overlap | `S3_report_*.csv` |
| `models/report_s4` | S4 / S4C: H2c, by task type | `S4_report_*.csv` |
| `models/report_s5` | S5: H2d against S3 / S4 on the same essays | `S5_report_*.csv` |
| `models/report_thresholds` | val-5% and oracle thresholds, test FPR per prompt and grade | `thresholds_report_*.csv` |
| `models/tfia_s1`, `models/tfia_s3` | TFIA (H1d) on S1 and on the S3 held-out family | `S1_report_tfia.csv`, `S3_report_tfia.csv` |
| `models/report_figures` | report figures | `data/results/figures/` |

`prepare_offline_assets` runs once on Kaggle (CPU, internet) and saves the Hugging Face models for offline GPU
sessions. `generation/generate_vllm_offline` is a record of the generation notebook (the generation code lives in a
separate project).

**`notebooks/kaggle/`** keeps one folder per Kaggle GPU notebook, holding the copy of every session that produced
results, downloaded with its outputs. Each is named like its export zip and its log folder
`data/results/kaggle/<export>/`: e.g. `dl-m4/` has `m4_smollm.ipynb`, `m4_smollm_s4.ipynb`, `m4_llama.ipynb` (one per
`PART`), `dl-run-all/` has `run_all.ipynb` and the resumed `run_all_v2.ipynb`. To run one again, upload it to Kaggle
with the inputs named in its first cell.

| Kaggle notebook | Produced | Imported into |
|---|---|---|
| `dl-logprob-features-s1` | log-prob store (OLMo-2-1B base / instruct) | Kaggle dataset |
| `dl-train-s1-m2-m3` | S1 checkpoints, every core model, 3 seeds | Kaggle dataset |
| `dl-infer-s1` | S1 exports: replay + FP32 rescore of the 19 checkpoints | `results/S1/` |
| `dl-run-all` (`run_all`, `run_all_v2`) | new essays' log-probs, S3 (3 seeds), Test C | `results/S3/`, `S1/*/test_C/` |
| `dl-supcon-s1` (`supcon_s1`, `supcon_s1_v2`) | SupCon × kNN on S1 | `results/S1_supcon/` |
| `dl-tfia-embed` | kNN embeddings of the S1 checkpoints | `results/tfia/` |
| `dl-stretch-score` | `llama_3b` on S1, TFIA embeddings for S3 | `results/S1/*/test_W/`, `tfia_s3/` |
| `dl-s4` | S4 and S4C, M0–M3 | `results/S4/`, `S4C/` |
| `dl-m4` (`m4_smollm`, `m4_smollm_s4`, `m4_llama`) | M4 on S1 / S3 / S4 / S4C; Llama-1B backbone on S1 / S3 | `results/S1/`, `S3/`, `S4/`, `S4C/` |
| `dl-s5` | S5, M0–M3, seed 0 | `results/S5/` |

### `scripts/`

`setup.sh` (offline install, lists the models found), `logprob.sh` (log-prob store), `train.sh` (one model, several
seeds), `train_reproducible.sh` (every core model + checkpoint replay), `run_all.sh` (every GPU model in order).

### `tests/`

`python -m pytest`; M1–M4 tests build tiny models offline.

## Installation

Python ≥ 3.10. Install Git LFS first (`git lfs install`), or run `git lfs pull` after cloning.

```bash
pip install -e ".[test]"        # CPU: preprocessing, splits, EDA, M0, evaluation, tests
pip install -e ".[gpu,test]"    # + torch, transformers, sentencepiece, peft for M1–M4
python -m pytest
```

## Running

### CPU (local)

```bash
python -m src.preprocessing clean        # data/interim/clean/
python -m src.splits pools               # data/processed/pools.jsonl
python -m src.splits make-splits         # data/processed/assignments.parquet (leakage-checked)
python -m src.evaluation s1 --model m0   # train + evaluate one model (s3 / s4 / s4c / s5 with --folds)
```

Then the report notebooks above.

### GPU (Kaggle, internet off)

1. Build the code + data archive and upload it as a private Kaggle dataset:
   ```bash
   zip -r ../dl-data.zip src scripts pyproject.toml data/interim data/processed/assignments.parquet -x '*__pycache__*'
   ```
2. Attach it, the offline model assets (`prepare_offline_assets`) and, for M1 / M2 / M3 fusion, the log-prob store.
3. Run a notebook from `notebooks/kaggle/`. It writes one export zip; `dl-run-all`, `dl-supcon-s1`,
   `dl-tfia-embed`, `dl-s4`, `dl-m4` and `dl-s5` run one job per GPU and resume from an earlier session's
   `jobs_done.json`.
4. Import the export: `python -m src.evaluation.collect <export>.zip`, then rerun the report notebooks.

Single runs from a shell: `bash scripts/setup.sh`, then e.g. `bash scripts/train.sh m3_text s1 "0 1 2" --knn`.
Models with options: `--supcon binary|source`, `--knn`, `--seed`, `--backbone`, `--pair`, `--epochs`, `--batch-size`
(`python -m src.evaluation s1 --help`).

## Evaluation protocol

- τ is set on the **validation humans** (at most 1% flagged) and kept fixed on every test set; the test FPR it actually
  gives is always reported. All scenarios use PERSUADE humans; S1 / S3 share the same 1,500 val and 1,500 test humans,
  so differences between their test sets come from the AI side.
- 95% CIs: 2,000 bootstrap resamples of the essays; comparisons on the same essays are paired. Seeds: an essay's hit is
  the share of seeds that flag it. Verdicts follow rules fixed before the results (supported / partially / not /
  contradicted).
- Test sets also have copies with typos in 1% of the words of every class, to check that detectors do not use
  "typos = human".

## Reproducibility

Every GPU run saves a checkpoint (`checkpoints/<run_id>/<scenario>/<model>/[<fold>/]`, not versioned: weights,
ordered training rows, validation calibration, captured `source.zip`, SHA-256 of every artifact) and is replayed in a
fresh process; a run whose replayed scores or metrics differ fails.

```bash
python -m src.evaluation.reproduce CHECKPOINT [--store data/processed/logprob/olmo2_1b]
python -m src.evaluation.score CHECKPOINT OUT --part test_C      # score a part added after training
```

```python
from src.models.checkpoint import load
model = load("checkpoints/<run_id>/S1/m3_text_deberta-v3-base_s0")
scores = model.score(["An essay to score."])   # score_knn for M3 with --knn; M1 / M2 / fusion need store_dir
```

Training is deterministic by default (deterministic torch algorithms, TF32 off, fixed thread counts and hash seed);
M4 uses `--non-deterministic` (no deterministic attention backward for a decoder), so its scoring is replayed instead.
M3 trains in FP32 weights with BF16 autocast and is rescored in FP32. Load joblib M0 artifacts only from trusted runs.

## Data and licenses

Keep the repository **private**: the generated essays include Llama outputs, which must not be published under the
Llama license, and PERSUADE / DAIGT keep their own licenses.
