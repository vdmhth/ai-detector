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
the lexical M0 flags up to 25% of that prompt's human essays and M4 up to 12% (`report_thresholds`). Backward drift
(S2: trained on the new LLMs, tested on DAIGT AI): M2 / M3 / M4 still catch 98.5–99.4% and M0 TF-IDF 86.5% (vs 57.3
forward), so drift is mostly one-way except for the stylometric M0 (≈ 43 points both ways) (`report_s2`).

Numbers: `data/results/*_report_*.csv`. Figures: `data/results/figures/`. Notebooks with their outputs (readable on
GitHub): `notebooks/models/`.

## Repository layout

Every command runs from the repo root (`python -m src.<stage> ...`); notebooks find the root themselves.

```text
deep-learning-project/
├── README.md                     this file
├── pyproject.toml                package `src`; extras `gpu` (torch, transformers, sentencepiece, peft) and `test`
├── .gitattributes                data byte-identical on every OS; daigt.csv / daigt.jsonl in Git LFS; .sh with LF
├── .gitignore                    caches, checkpoints, log-prob store, TFIA embeddings, internal notes, report drafts
│
├── src/                          the research package, one subpackage per pipeline stage
│   ├── io.py                     JSONL / JSON read-write, deterministic ids and hashes, PERSUADE context loader
│   ├── preprocessing/            text cleaning (same steps for every class) ─ `python -m src.preprocessing clean`
│   │   ├── normalize.py          encoding repair, punctuation, whitespace and paragraph normalization
│   │   ├── clean.py              strips letter frames, titles, chatter, reasoning; drop reasons (refusal, cut off,
│   │   │                         too short, non-Latin…); writes data/interim/clean/{human,ai}.jsonl + summary
│   │   ├── typos.py              typo injection (1% of words, seeded by essay id) for the diagnostic test copies
│   │   └── cli.py, __main__.py   command line
│   ├── splits/                   pools, DAIGT, assignments ─ `python -m src.splits {pools,prepare-daigt,make-splits}`
│   │   ├── pools.py              PERSUADE pools: A (fixed val / test humans), C (training humans), D (reserve)
│   │   ├── minhash.py            word 5-shingle MinHash + LSH near-duplicate search, verified by exact Jaccard
│   │   ├── daigt.py              cleans DAIGT V2, removes rows overlapping pool A, deals train / val / test
│   │   ├── assign.py             assignments of S1 (Test A/B/C/W), S3 LOFO, S4 / S4C prompt folds, S5; leakage checks
│   │   ├── load.py               loads one scenario part with texts and labels
│   │   ├── tfia.py               TFIA support draws for S1 and the S3 held-out family ─ `python -m src.splits.tfia`
│   │   └── cli.py, __main__.py   command line
│   ├── eda/
│   │   ├── compare.py            style statistics per group (old vs new AI, humans)
│   │   └── __main__.py           writes data/eda/old_vs_new.csv
│   ├── models/                   detectors: fit(train) and score(texts) → P(AI)
│   │   ├── tfidf.py              M0: TF-IDF → logistic regression; stylometry → gradient boosting; both together
│   │   ├── style.py              27 stylometric rates (per word / sentence; length itself is not a feature)
│   │   ├── span.py               head + tail span (128 + 382 tokens) shared by every token-reading model
│   │   ├── logprob.py            per-token log-prob features of a base / instruct LM pair, cached in a store
│   │   ├── binoculars.py         M1: Binoculars score from the store (zero-shot)
│   │   ├── logprob_cnn.py        M2: 1D-CNN + Transformer over the log-prob sequence (SeqXGPT-lite)
│   │   ├── deberta.py            M3-text and M3 fusion (DeBERTa-v3 + M2 encoder + Binoculars), kNN read-out, SupCon
│   │   ├── llm_lora.py           M4: decoder LM (SmolLM2-1.7B, Llama-3.2-1B) + LoRA classification head
│   │   ├── train.py              shared torch loop: class-weighted CE, AdamW, warm-up, bf16, P×K batches, SupCon loss
│   │   ├── checkpoint.py         save / load every detector with its calibration and SHA-256 hashes
│   │   ├── assets.py             offline copy of a Hugging Face model (Kaggle input), else its id
│   │   └── cli.py, __main__.py   `python -m src.models {pairs,extract}`: scorer pairs, log-prob store
│   └── evaluation/               runs, imports and report tables ─ `python -m src.evaluation {s1,s3,s4,s4c,s5}`
│       ├── metrics.py            τ at a val FPR, TPR / FPR / AUROC, bootstrap CIs (paired), verdict rule
│       ├── drift.py              S1 runner: fit on DAIGT, τ on val humans, score Test A / B and their typo copies
│       ├── lofo.py               fold runner for S3 / S4 / S4C / S5: one fit and one τ per fold
│       ├── cli.py, __main__.py   command line of the runners (model, seed, folds, backbone, SupCon, kNN, …)
│       ├── score.py              scores a part added later (Test C, `test_W`) with a saved checkpoint and its τ
│       ├── reproduce.py          replays a checkpoint in a fresh process; fails if scores or metrics differ
│       ├── rescore.py            rescoring of an M3 checkpoint in FP32
│       ├── embed.py              exports M3 embeddings and the kNN index for TFIA
│       ├── tfia.py               TFIA: adds n new-family essays to the kNN index, no retraining (CPU)
│       ├── collect.py            imports a Kaggle export zip into data/results/ (all or nothing, never overwrites)
│       ├── report.py             S1 tables: TPR with CIs, Test A → B drops (H1a, H1c), Test C pairs (H1b)
│       ├── s3_report.py          S3 / S4 / S5 tables: LOFO, unseen generators, H2a, H2c, H2d, M4 family overlap
│       └── thresholds.py         val-5% and oracle thresholds, test FPR per human subgroup
│
├── tests/                        `python -m pytest`; M2–M4 use tiny models built offline (no download)
│   ├── preprocessing/            test_clean.py (cleaning rules), test_typos.py (typo rate, seeding)
│   ├── splits/                   test_splits.py (pools, DAIGT overlap, S1–S5 assignments, leakage check),
│   │                             test_tfia_support.py (support draws)
│   ├── models/                   test_style.py (M0), test_logprob.py (features vs reference Binoculars, store),
│   │                             test_deep.py (M2 / M3 / M4 learn and replay, SupCon, kNN), test_assets.py
│   └── evaluation/               test_drift.py (S1 runner, τ rule), test_lofo.py (fold runners), test_report.py (S1
│                                 tables, H1b), test_s3_report.py (S3–S5 tables, H2a/c/d, family overlap),
│                                 test_tfia.py, test_collect.py (imports), test_thresholds.py
│
├── scripts/                      GPU entry points (offline on Kaggle)
│   ├── setup.sh                  prepares a copy of the repo, lists the offline models found
│   ├── logprob.sh                compares scorer pairs and builds the log-prob store
│   ├── train.sh                  one model over several seeds (`bash scripts/train.sh m3_text s1 "0 1 2" --knn`)
│   ├── train_reproducible.sh     every core model with checkpoints, each reloaded and replayed
│   └── run_all.sh                every GPU run in order
│
├── notebooks/
│   ├── eda_s1.ipynb              EDA: shortcuts between DAIGT and the new AI, findings → decisions; report figures
│   ├── preprocess_s1.ipynb       clean → pools → DAIGT overlap removal → assignments
│   ├── features_s1.ipynb         stylometric, TF-IDF and log-prob features on train / val only
│   ├── prepare_offline_assets.ipynb   Kaggle CPU with internet: saves the Hugging Face models for offline sessions
│   ├── models/                   analysis on the saved results (CPU), run in this order:
│   │   ├── train_m0_s1.ipynb     the three M0 baselines on S1
│   │   ├── report_s1.ipynb       S1: H1a, H1c, Test C (H1b), SupCon (H2b), llama_3b, M4 → S1_report_*.csv
│   │   ├── report_s3.ipynb       S3: LOFO, unseen generators, H2a, M4 family overlap → S3_report_*.csv
│   │   ├── report_s4.ipynb       S4 / S4C: H2c, by task type → S4_report_*.csv
│   │   ├── report_s5.ipynb       S5: H2d against S3 / S4 on the same essays → S5_report_*.csv
│   │   ├── report_s2.ipynb       S2: backward drift (S3 fold `all` models on S1 Test A) → S2_report.csv
│   │   │                         (working figure s2_backward; report figures s2_backward_drift / s2_forward_backward
│   │   │                         are drawn by report_figures)
│   │   ├── report_thresholds.ipynb   val-5% / oracle thresholds, FPR per prompt and grade → thresholds_report_*.csv
│   │   ├── tfia_s1.ipynb         TFIA on DeepSeek (H1d) → S1_report_tfia.csv
│   │   ├── tfia_s3.ipynb         TFIA on the S3 held-out family, nearest neighbours → S3_report_tfia.csv, S3_report_knn_neighbours.csv
│   │   └── report_figures.ipynb  report figures → data/results/figures/
│   ├── kaggle/<notebook>/        GPU notebooks as run on Kaggle, with outputs (table below)
│   └── generation/generate_vllm_offline.ipynb   record of the generation notebook (code in a separate project)
│
├── reports/eda_figures.md        gallery of the EDA report figures with captions and sources
│
└── data/                         every input and result (versioned; > 100 MB in Git LFS)
    ├── external/
    │   ├── daigt.csv             DAIGT V2 train set (Kaggle), LFS
    │   ├── context.json          PERSUADE 2.0 human essays and the 15 prompts
    │   └── fact_sheets.json      fact sheets given to the generators for source-based prompts
    ├── generated/<model>.jsonl   raw outputs: 5 main families, deepseek_flash, llama_3b, Test C controls
    │                             (llama2_7b, mistral_7b_v01), with job metadata (prompt, persona, target length)
    ├── interim/
    │   ├── clean/                human.jsonl, ai.jsonl (cleaned, with drop reasons), summary.json, clean.log
    │   └── daigt/                daigt.jsonl (cleaned DAIGT, LFS), removed_overlap.csv, summary.json
    ├── processed/
    │   ├── pools.jsonl           pool and part of every PERSUADE essay (with prompt and grade)
    │   ├── assignments.parquet   scenario, fold, part of every essay for S1, S3, S4, S4C, S5
    │   ├── s1/                   train / val / test_A / test_B parquet with texts
    │   ├── s1_tfia.parquet, s3_tfia.parquet   TFIA support draws
    │   └── logprob/              log-prob store (not versioned; a Kaggle dataset)
    ├── eda/                      EDA tables (*.csv) and report_figures/ (PNG + figure_manifest.json)
    └── results/
        ├── S1/<checkpoint>/      one S1 model and seed: calibration.json (τ per read-out), run.json (arguments,
        │                         hashes), scores.parquet (score of every essay), replay.json / .log, rescore*.json
        │                         (M3 FP32), test_C/ and test_W/ (score.json + scores.parquet)
        ├── S1_supcon/<checkpoint>/   SupCon runs, same layout
        ├── S3|S4|S4C|S5/<job>/   one model, seed and fold: <S>_<model>.json (metrics, τ per fold),
        │                         scores/<S>_<model>.parquet, run.json, replay_<fold>.json
        ├── S2/<job>/             S1 Test A scored by an S3 fold `all` model: test_A/ (score.json + scores.parquet)
        │                         and source.json (kept checkpoint) or the retrained S3 run with its replay
        ├── tfia/, tfia_s3/       TFIA: K and kNN index per checkpoint (*.json); embeddings *.npz not versioned
        ├── kaggle/<export>/      one Kaggle session: jobs.csv (status per job), jobs_done.json, logs/<job>.log
        ├── S1_report_*.csv, S2_report.csv, S3_report_*.csv, S4_report_*.csv, S5_report_*.csv, thresholds_report_*.csv
        │                         report tables (the source of every number in the report)
        ├── S1_tfia_*rows.csv, S3_tfia_rows.csv   TFIA per draw
        ├── figures/              report figures (PNG, 300 dpi)
        ├── S3_m0_tfidf_logreg.json, S3_m1_binoculars_olmo2_1b.json, scores/
        │                         first S3 runs of M0 / M1 in the old one-file layout; superseded by S3/<job>/
        └── old_paths.md          where each file of the old layout is now
```

### Kaggle GPU notebooks (`notebooks/kaggle/`)

One folder per Kaggle notebook, holding the copy of every session that produced results, downloaded with its outputs.
Each is named like its export zip and its log folder `data/results/kaggle/<export>/`. To run one again, upload it to
Kaggle with the inputs named in its first cell.

| Folder: sessions | Produced | Imported into `data/results/` |
|---|---|---|
| `dl-logprob-features-s1/`: `dl-logprob-features-s1` | log-prob store (OLMo-2-1B base / instruct) | Kaggle dataset |
| `dl-train-s1-m2-m3/`: `dl-train-s1-m2-m3` | S1 checkpoints, every core model, 3 seeds | Kaggle dataset |
| `dl-infer-s1/`: `s1_infer` | S1 exports: replay + FP32 rescore of the 19 checkpoints | `S1/` |
| `dl-run-all/`: `run_all`, `run_all_v2` (resume) | new essays' log-probs, S3 (3 seeds), Test C | `S3/`, `S1/*/test_C/` |
| `dl-supcon-s1/`: `supcon_s1`, `supcon_s1_v2` (resume) | SupCon × kNN on S1 | `S1_supcon/` |
| `dl-tfia-embed/`: `tfia_embed` | kNN embeddings of the S1 checkpoints | `tfia/` |
| `dl-stretch-score/`: `stretch_score` | `llama_3b` on S1, TFIA embeddings for S3 | `S1/*/test_W/`, `tfia_s3/` |
| `dl-s4/`: `s4` | S4 and S4C, M0–M3 | `S4/`, `S4C/` |
| `dl-m4/`: `m4_smollm`, `m4_smollm_s4`, `m4_llama` | M4 on S1 / S3 / S4 / S4C; Llama-1B backbone on S1 / S3 | `S1/`, `S3/`, `S4/`, `S4C/` |
| `dl-s5/`: `s5` | S5, M0–M3, seed 0 | `S5/` |
| `dl-s2/`: `s2` | S2: S3 fold `all` models (9 kept, 10 retrained) on S1 Test A | `S2/` |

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
