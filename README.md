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
├── notebooks/           CPU analysis: eda_s1, preprocess_s1, features_s1, models/train_m0_s1, models/report_s1;
│                        prepare_offline_assets (Kaggle, downloads models for offline GPU sessions)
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
| `notebooks/models/report_s1` | TPR with bootstrap CIs, Test A → Test B drops | `data/results/S1_report_*.csv` |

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
   D=$(dirname "$(dirname "$(find /kaggle/input -path '*/scripts/setup.sh' | head -1)")")
   cp -r "$D" /kaggle/working/dl && cd /kaggle/working/dl
   bash scripts/setup.sh                            # offline setup, lists the models it found
   PAIR=olmo2_1b bash scripts/logprob.sh            # log-prob features of every essay
   bash scripts/train.sh m3_text s1 "0 1 2" --knn   # one model, three seeds
   ```
4. Download `data/results/` and `data/processed/logprob/` from `/kaggle/working/dl/`. Attach the log-prob store to
   later sessions so it is not recomputed.

`bash scripts/run_all.sh` runs every GPU model in order; split it over several sessions (S3 trains one model per fold).
On a server with internet the same scripts work after `pip install -e ".[gpu]"`; models are then downloaded by id.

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

M0 is trained and evaluated on S1 and S3; M1 (Binoculars, OLMo-2-1B pair) is evaluated on S1 and S3 from the log-prob
store; M2–M4 are implemented and tested on small synthetic models but not trained yet. Current numbers and open points are in `architecture.md` (§8 results, §10 next steps).
