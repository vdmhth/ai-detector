# Detecting AI-generated student essays under LLM drift

Research pipeline for a rebuilt version of the Kaggle competition *LLM – Detect AI Generated Text*. The AI side of the
data is regenerated with five new LLM families (Qwen3.5, Llama-3.1, gpt-oss, Ministral-3, Gemma 4, plus DeepSeek as
an unseen developer), and detectors are tested on two questions:

- **RQ1, drift (scenario S1):** a detector trained on DAIGT V2 (2023 generators) is scored on held-out DAIGT AI
  (**Test A**) and on the new AI (**Test B**), both against the same human test essays. How much does it lose?
- **RQ2, generalization (scenario S3):** leave-one-family-out over the five new families, plus a model trained on all
  five and scored on generators it never saw.

`architecture.md` is the detailed hand-off file (design decisions, data counts, current results, next steps).

## Repository layout

```text
deep-learning-project/
├── README.md, architecture.md, pyproject.toml
├── src/                 the `src` package (run everything from the repo root)
│   ├── preprocessing/   text normalization and cleaning (same for every class), typo-injected test copies
│   ├── splits/          human pools, DAIGT preparation, near-duplicates, scenario assignments, loading
│   ├── eda/             style statistics
│   ├── models/          detectors M0–M4, log-prob features, shared torch training loop, CLI
│   └── evaluation/      metrics, scenario runners (drift = S1, lofo = S3), reports, CLI
├── notebooks/           CPU analysis: eda_s1, preprocess_s1, features_s1, models/ (train_m0_s1, report_s1, report_s3,
│                        report_s4, tfia_s1, tfia_s3); prepare_offline_assets (Kaggle, downloads models for offline
│                        GPU sessions); kaggle/ (record copies of the GPU notebooks that produced the results)
├── scripts/             GPU runs: setup.sh, logprob.sh, train.sh, run_all.sh
├── tests/               one folder per package
└── data/                inputs and outputs (see below; large files via Git LFS)
```

## Data

`data/` is versioned in this repository. Files over 100 MB (`data/external/daigt.csv`,
`data/interim/daigt/daigt.jsonl`) are stored with Git LFS: install it (`git lfs install`) before cloning, or run
`git lfs pull` afterwards.

| Path | Content | Source |
|---|---|---|
| `data/external/daigt.csv` | DAIGT V2 train (`train_v2_drcat_02.csv`) | Kaggle dataset |
| `data/external/context.json`, `fact_sheets.json` | PERSUADE human essays, generation fact sheets | generation project |
| `data/generated/<model>.jsonl` | raw outputs of the new LLMs | generation project |
| `data/interim/`, `data/processed/` | cleaned essays, human pools, split assignments, S1 files | `notebooks/preprocess_s1` |
| `data/eda/`, `data/results/` | EDA tables, model metrics and scores | notebooks and `src.evaluation` |

Keep the repository **private**: the generated essays include Llama outputs, which must not be published under the
Llama license, and PERSUADE / DAIGT keep their own licenses.

## Installation

Python ≥ 3.10.

```bash
pip install -e ".[test]"        # CPU: preprocessing, splits, EDA, M0, evaluation, tests
pip install -e ".[gpu,test]"    # + torch, transformers, sentencepiece, peft for M1–M4
python -m pytest                # tests (M1–M4 use tiny models built offline; no download)
```

## Running the pipeline

### 1. CPU (local)

Run the notebooks in this order (each finds the repo root by itself):

| Notebook | Does | Writes |
|---|---|---|
| `notebooks/eda_s1` | EDA on the raw data: shortcuts between DAIGT and the new AI, findings → decisions | `data/eda/s1_*.csv` |
| `notebooks/preprocess_s1` | clean → human pools → DAIGT cleaning and overlap removal → S1 / S3 assignments | `data/processed/` (incl. `s1/{train,val,test_A,test_B}.parquet`) |
| `notebooks/features_s1` | stylometric, TF-IDF and log-prob features on train / val only | `data/eda/` |
| `notebooks/models/train_m0_s1` | the three M0 baselines on S1 | `data/results/` |
| `notebooks/models/report_s1` | 3-seed S1 report: TPR with bootstrap CIs, Test A → Test B drops (H1a), paired H1c | `data/results/S1_report_*.csv` |

The same steps are available as commands (run from the repo root; the `src` package is found there without installing):

```bash
python -m src.preprocessing clean               # data/interim/clean/
python -m src.splits pools                      # data/processed/pools.jsonl
python -m src.splits make-splits                # data/processed/assignments.parquet (leakage-checked)
python -m src.evaluation s1 --model m0          # train + evaluate one model on S1 (s3 for LOFO)
```

### 2. GPU (Kaggle RTX PRO 6000, internet off)

GPU sessions have no internet, so code, data and model weights are attached as Kaggle inputs:

1. Build the code + data archive from the repo root and upload it as a private dataset:
   ```bash
   zip -r ../dl-data.zip src scripts pyproject.toml data/interim data/processed/assignments.parquet -x '*__pycache__*'
   ```
2. Run `notebooks/prepare_offline_assets` once on a CPU session with internet; its output holds the Hugging Face models
   (DeBERTa-v3, scorer LM pairs, SmolLM2) and the `peft` wheel.
3. In a GPU notebook with both inputs attached, a single cell runs everything:
   ```bash
   %%bash
   set -euo pipefail
   SETUP=$(find /kaggle/input -path '*/scripts/setup.sh' -print -quit)
   [ -n "$SETUP" ] || { echo "No research repo with scripts/setup.sh found in Kaggle inputs" >&2; exit 1; }
   D=$(dirname "$(dirname "$SETUP")")
   mkdir -p /kaggle/working/dl
   cp -r "$D/." /kaggle/working/dl/
   cd /kaggle/working/dl
   bash scripts/setup.sh                            # offline setup, lists the models it found
   PAIR=olmo2_1b bash scripts/logprob.sh            # log-prob features of every essay
   bash scripts/train.sh m3_text s1 "0 1 2" --knn   # one model, three seeds
   ```
4. Download `data/results/` and `data/processed/logprob/` from `/kaggle/working/dl/`. Attach the log-prob store to
   later sessions so it is not recomputed.

`bash scripts/run_all.sh` runs every GPU model in order; split it over several sessions (S3 trains one model per fold).
On a server with internet the same scripts work after `pip install -e ".[gpu]"`; models are then downloaded by id.

M3 explicitly loads DeBERTa weights in FP32 for AdamW; BF16 is used for autocast only. Training stops on
non-finite loss or gradients and reports the epoch, step and row indices. Predictions, kNN
embeddings and metrics also reject NaN/Inf. To compare M3's default BF16 autocast with FP32 on the same seed,
run `bash scripts/train.sh m3_text s1 0 --m3-precision fp32`; FP32 results have `_fp32` in their names.
The precision option also applies to M3 fusion, including scoring and embeddings; its M2 pretraining is unchanged.

### 3. The pipeline as it was run for the report

Kaggle notebooks are edited in `PlanDL_upload` (outside the repo) and run there; `notebooks/kaggle/` keeps a record
copy of each (the version downloaded with its outputs where available). Every Kaggle export is brought into the repo
with `python -m src.evaluation.collect <zip>`, which never overwrites a file with other content.

| Step | Where | Notebook | Writes |
|---|---|---|---|
| Clean, pools, DAIGT, assignments (S1, S3, S4, S4C) | local | `preprocess_s1` (or the `src.splits` commands) | `data/processed/` |
| EDA, features (train / val only) | local | `eda_s1`, `features_s1` | `data/eda/` |
| Offline model copies | Kaggle CPU | `prepare_offline_assets` | Kaggle dataset |
| Log-prob store (OLMo-2-1B pair) | Kaggle GPU | `kaggle/dl-logprob-features-s1` | Kaggle dataset |
| S1: every core model, 3 seeds, checkpoints | Kaggle GPU | `kaggle/dl-train-s1-m2-m3` | checkpoints (Kaggle dataset) |
| S1 exports: replay + FP32 rescore of the 19 checkpoints | Kaggle GPU | `kaggle/dl-infer-s1` | `data/results/S1/` |
| Log-prob of new essays, S3 (6 folds, 3 seeds), Test C | Kaggle GPU | `kaggle/dl-run-all` | `run_all.zip` → `S3/`, `S1/*/test_C/` |
| SupCon × kNN on S1 | Kaggle GPU | `kaggle/dl-supcon-s1` | `supcon_s1.zip` → `S1_supcon/` |
| TFIA embeddings of the S1 checkpoints | Kaggle GPU | `kaggle/dl-tfia-embed` | `tfia_embed.zip` → `tfia/` |
| `llama_3b` on S1, TFIA embeddings of S3 | Kaggle GPU | `kaggle/dl-stretch-score` | `stretch_score.zip` → `S1/*/test_W/`, `tfia_s3/` |
| S4 cross-prompt and its control S4C | Kaggle GPU | `kaggle/dl-s4` | `s4.zip` → `S4/`, `S4C/` |
| Reports | local | `models/report_s1`, `report_s3`, `report_s4`, `tfia_s1`, `tfia_s3` | `data/results/*_report_*.csv`, `figures/` |

## Models

| Key | Module | Model |
|---|---|---|
| `m0`, `m0_style`, `m0_tfidf_style` | `models/tfidf.py` | TF-IDF word + char n-grams → logistic regression; 27 stylometric rates → gradient boosting; both together |
| `m1` | `models/binoculars.py` | Binoculars score of a base / instruct LM pair (zero-shot) |
| `m2` | `models/logprob_cnn.py` | 1D-CNN + Transformer over per-token log-prob, entropy and rank of the LM pair |
| `m3_text` | `models/deberta.py` | DeBERTa-v3 on a 512-token head + tail span |
| `m3_fusion` | `models/deberta.py` | DeBERTa-v3 + M2 log-prob encoder + Binoculars, late fusion |
| `m4` | `models/llm_lora.py` | small LLM (SmolLM2-1.7B) + LoRA classification head |

M3 options: `--supcon binary|source` adds a supervised contrastive loss; `--knn` also writes a kNN-inference variant of
the same training (K chosen on validation). Other options: `--seed`, `--backbone`, `--pair`, `--epochs`,
`--batch-size` (see `python -m src.evaluation s1 --help`).

## Evaluation

- Threshold τ is set on the **validation humans** so that at most 1% of them are flagged; it is then fixed for every
  test set. Reported: AUROC, TPR at τ (`TPR@val-1%`) and the false-positive rate τ actually gives on the test humans.
- Every scenario uses the same 1,500 validation and 1,500 test human essays (PERSUADE pool A), so differences between
  test sets come only from the AI side.
- Test sets also have copies with 1% typos injected into every class, to check that detectors do not rely on
  "typos = human".
- Results: `data/results/<S1|S3>_<model>.json` (metrics) and `data/results/scores/<...>.parquet` (one score per essay).

## Status

S1: M0 (3 variants), M1, M2, M3-text and M3 fusion (softmax + kNN) are trained with 3 seeds, checkpointed and
reported (`notebooks/models/report_s1`). S3: M0 and M1 only. M4 is implemented but not trained. Current numbers and open points are in `architecture.md` (§8 results, §10 next steps, §11 current state).


### Reproducible training and checkpoint evaluation

Use the upload `E:\2026.1\Projects\PlanDL_upload\dl-data.zip` (rebuilt after every change) for Kaggle. After the usual `scripts/setup.sh`, run:

```bash
# All core models: M0 variants, M1 once, M2, M3-text and M3-fusion (+ kNN).
bash scripts/train_reproducible.sh s1 "0 1 2"
# Later, repeat for S3; checkpoints are separate for every fold.
# bash scripts/train_reproducible.sh s3 "0 1 2"
# A subset of models: MODELS="m2 m3_text m3_fusion" bash scripts/train_reproducible.sh s3 "0"
# Score a part added after training (e.g. Test C) with a saved checkpoint and its frozen thresholds:
# python -m src.evaluation.score CHECKPOINT OUT --part test_C [--store data/processed/logprob/olmo2_1b]
```

Start with seed `"0"` to confirm the GPU environment. This script reloads every saved checkpoint in a separate Python process and fails if replayed scores/metrics do not match. M4 (optional) can be run separately with `scripts/train.sh m4 s1 0`; its full unmerged base/LoRA/classifier state is exported too, so allow disk space for the full model.

Individual runs still work:

```bash
bash scripts/train.sh m2 s1 0 --run-id s1_m2_seed0_v1
bash scripts/train.sh m3_text s1 0 --knn --run-id s1_text_seed0_v1
bash scripts/train.sh m3_fusion s1 0 --knn --run-id s1_fusion_seed0_v1
```

Every invocation creates a unique UTC run ID by default. Explicit run IDs must be new; existing run directories are rejected, not overwritten. Download **both** `checkpoints/` and `data/results/`, and retain the original offline model assets and the exact log-prob store used during training:

- `checkpoints/<run_id>/S1/<model_name>/` (S3 adds `<fold>/`): weights/tokenizers, metadata, exact ordered `train.parquet`, `evaluation.parquet` including actual typo inputs, validation `calibration.json`, `run.json`, captured `source.zip`, and artifact hashes in `sha256.json`.
- `data/results/<run_id>/`: metrics JSON, per-essay scores, run manifest with result hashes, and `replay_*.json` from the reproducible script.
- M0 stores the fitted vectorizers/scalers/classifier; M1 is zero-shot and records its store dependency; M2 stores the complete encoder/classifier and training normalization; M3 stores fine-tuned backbone/head, fusion normalization and optional train kNN embeddings/labels/K; M4 stores the full unmerged model and both tokenizers.

Replay the frozen evaluation, without fitting or selecting K again:

```bash
python -m src.evaluation.reproduce checkpoints/s1_m2_seed0_v1/S1/m2_logprob_cnn_olmo2_1b_s0 --store data/processed/logprob/olmo2_1b
python -m src.evaluation.reproduce checkpoints/s1_text_seed0_v1/S1/m3_text_deberta-v3-base_s0
```

The verifier checks artifact/source/store hashes, recomputes the threshold from saved validation humans, and requires score agreement (absolute tolerance 1e-6), identical threshold decisions and identical AUROC/TPR/FPR overall and by family. It fails on changes instead of silently accepting new numbers. Use the captured source and recorded Python/package versions for replay; an environment or GPU change may fail this check even with deterministic training.

Inference on new preprocessed texts:

```python
from src.models.checkpoint import load
model = load("checkpoints/s1_text_seed0_v1/S1/m3_text_deberta-v3-base_s0")
scores = model.score(["An essay to score."])
# model.score_knn(texts) is available for M3 checkpoints trained with --knn.
# For M1/M2/fusion, pass store_dir=... containing features for the new texts.
```

For fresh training reproduction, use the run manifest's CLI arguments, ordered data snapshots, captured source, matching initial assets (SHA-256 recorded for local assets), and matching feature store. Keep the original dataset/assignments matching the recorded hash, or reconstruct scenario inputs from the saved rows. Training defaults to strict deterministic torch algorithms, cuDNN benchmarking off and TF32 off. Unsupported deterministic GPU operations raise; `--non-deterministic` is an explicit recorded opt-out, not a guarantee of identical training. The wrapper also fixes `PYTHONHASHSEED`, OMP/MKL thread counts and cuBLAS workspace. Seeds are passed to M0 too, and M0 result names now include their seed.

These are final inference checkpoints, not optimizer/scheduler snapshots for interrupted-training resume. Same seed across different libraries/hardware is not a promise of bitwise-identical results. Previous runs without checkpoints must be rerun; this deterministic run may differ from the older nondeterministic numbers. Only report the newly exported and verified run's metrics. Load joblib M0 artifacts only from trusted runs.

### Kaggle notebook: three seeds and competition inference

Import `notebooks/kaggle/dl-train-s1-m2-m3.ipynb` into Kaggle (the record copy holds the outputs of the run that made the S1 checkpoints; its first cell names that run's input paths). Attach the latest reproducible source dataset, DeBERTa assets, **both OLMo-2-1B base/instruct assets**, training feature store and competition data. Run All with GPU and internet off. Defaults train S1 seeds 0/1/2, verify checkpoints, then infer the attached `test_essays.csv`. Set `SOURCE_ROOT`/`TEST_CSV` in the first cell if discovery is ambiguous. The notebook exports per-seed scores and per-model means; final `submission.csv` is the predeclared M3-text softmax mean. Download checkpoints and results as described in its last cell. Public dummy test rows verify inference only, not accuracy. End-to-end Kaggle execution remains to be verified.
