# Can Time Series Foundation Models Predict Limit Order Book Mid-Price Movements?

*A Comparative Study Against Deep Learning Baselines.*

Bachelor's thesis benchmarking 7 pre-trained time series foundation models against the deep LOB family on tick-level NASDAQ TotalView-ITCH data, in zero-shot, per-stock LoRA, and per-stock full fine-tuning regimes, with the Model Confidence Set as the primary inferential procedure.

|  |  |
|---|---|
| **Author** | Yanik Almer |
| **University** | University of St. Gallen (HSG) |
| **Programme** | Bachelor in Computer Science (BCS) |
| **Supervisor** | Prof. Dr. Lukas Gonon |
| **Submission** | May 2026 |
| **Study window** | 1 July – 30 December 2024 |

---

## Overview

This repository accompanies a Bachelor's thesis at the University of St. Gallen that benchmarks recent **time series foundation models (TSFMs)** against the **deep limit-order-book (LOB) family** of Lucchese et al. on tick-level NASDAQ TotalView-ITCH data. The deep LOB family (DeepLOB, DeepOF, DeepVOL) is the convolutional-and-recurrent architecture the literature has converged on since 2019 for short-horizon mid-price direction prediction. TSFMs are pre-trained, model-agnostic forecasters; recent releases (Chronos-2, TimesFM-2.5, Moirai-2, Sundial, Toto, FinCast, FlowState) claim to replace bespoke architectures across a wide range of forecasting tasks. This thesis tests that claim empirically on tick-level LOB classification.

Seven TSFMs are evaluated against three deep LOB models and two statistical baselines (AR(10), multinomial logistic regression) on **six NASDAQ-100 stocks × five event-time horizons** (*h* ∈ {10, 20, 50, 100, 1000} order-book events) across 127 trading days of 2024 data. Three regimes are tested: zero-shot, per-stock LoRA fine-tuning, and per-stock full fine-tuning. The **Model Confidence Set** of Hansen–Lunde–Nason (2011) is the primary inferential procedure; Diebold–Mariano tests give per-pair significance. Sensitivity studies sweep context length, input representation, and test stride. A custom **LoRA adapter for Moirai-2** is contributed in [`experiments/moirai2_finetuning/`](experiments/moirai2_finetuning/) to fill a gap in the released `uni2ts` library. It is the only TSFM fine-tuning configuration that gains accuracy over zero-shot in this benchmark.

### Headline results

- **Best deep model:** DeepOF, mean accuracy **0.4230** across 30 test cells.
- **Best zero-shot TSFM:** Toto, mean accuracy **0.3981** (a 2.5-pp gap).
- The Model Confidence Set treats the two as **statistically tied in roughly half** of the 30 test cells.
- **Five of six** fine-tuned TSFM configurations *lose* accuracy versus their zero-shot baseline.
- The deep advantage shrinks to ≈0 at the longest horizon (*h* = 1000).
- Finance-domain pre-training (FinCast) confers **no advantage** over general-purpose models.
- The custom Moirai-2 LoRA adapter is the **only fine-tuned TSFM to gain accuracy** (+0.61 pp).

Full per-cell results live in the thesis (available on request; see [Reproducibility & data access](#reproducibility--data-access)) and in the CSVs under [`evaluation_master/`](evaluation_master/).

---

## Research questions

- **RQ1.** In the zero-shot regime, do TSFMs match the deep LOB family on a tick-level 3-class mid-price direction task?
- **RQ2.** Does per-stock LoRA or full fine-tuning close any zero-shot gap?
- **RQ3.** How does the deep-versus-TSFM relative position evolve across horizons *h* ∈ {10, 20, 50, 100, 1000} order-book events?

A secondary sub-question is whether finance-domain pre-training (via FinCast) transfers to LOB classification more effectively than general-purpose pre-training.

---

## Models evaluated

The headline leaderboard evaluates **eighteen substantive candidates** plus an IID class-prior benchmark as a per-cell predictability gate.

| Tier | Model | Regime | Notes |
|---|---|---|---|
| Deep LOB | DeepLOB | trained per (symbol, horizon) | 40-channel raw book |
| Deep LOB | DeepOF | trained per (symbol, horizon) | 20-channel per-level OFI (Cont et al. 2014) |
| Deep LOB | DeepVOL | trained per (symbol, horizon) | 20-channel volume profile, per-window max-scaled |
| TSFM ZS | Chronos-2 | zero-shot | `amazon/chronos-2`, ~120 M params |
| TSFM ZS | TimesFM-2.5 | zero-shot | `google/timesfm-2.5-200m-pytorch`, ~200 M params |
| TSFM ZS | Moirai-2 | zero-shot | `Salesforce/moirai-2.0-R-small` |
| TSFM ZS | Sundial | zero-shot, sample-based (N = 20) | `thuml/sundial-base-128m` |
| TSFM ZS | Toto | zero-shot, sample-based (N = 20) | `Datadog/Toto-Open-Base-1.0`, ~151 M params |
| TSFM ZS | FinCast | zero-shot | `Vincent05R/FinCast`, ~1 B params (finance-pretrained) |
| TSFM ZS | FlowState | zero-shot | `ibm-granite/granite-timeseries-flowstate-r1` (rev `r1.1`), ~9 M params, state-space |
| TSFM LoRA | Chronos-2-LoRA | per-stock LoRA | r = 8, α = 16; via `chronos-forecasting` `pipeline.fit()` |
| TSFM LoRA | TimesFM-2.5-LoRA | per-stock LoRA | r = 4, α = 8, dropout 0.05; custom adapter + own training loop |
| TSFM LoRA | Moirai-2-LoRA | per-stock LoRA | r = 8, α = 16, dropout 0.05; **custom adapter, contributed** (see [`experiments/moirai2_finetuning/`](experiments/moirai2_finetuning/)) |
| TSFM Full | Chronos-2-Full | per-stock full FT | `pipeline.fit(finetune_mode="full")` |
| TSFM Full | TimesFM-2.5-Full | per-stock full FT | AdamW, own training loop |
| TSFM Full | Toto-Full | per-stock full FT | three-phase warmup–plateau–cosine schedule |
| Baseline | AR(10) | iterated *h*-step | fitted on training subsample |
| Baseline | Logistic regression | multinomial softmax per (symbol, horizon) | scikit-learn, `random_state=42` |

Per-symbol artefact counts: **90** deep checkpoints (3 × 6 × 5), **42** zero-shot TSFM runs (7 × 6), **18** LoRA adapters (3 × 6), **18** full-FT checkpoints (3 × 6), **12** baseline fits.

**Excluded with reason.** TLOB is in `scripts/deep/train_tlob.py` but not on the main grid. The released checkpoint runs roughly two orders of magnitude slower per event than the deep family. Lag-Llama is in the TSFM inference roster but not invoked on the test grid; lag-feature construction is prohibitive at the chosen test stride. See thesis §7.3.

---

## Data & target

- **Source.** Databento `XNAS.ITCH`, schema `mbp-10` (10-level event-clock book snapshots), session-filtered to 13:30–20:00 UTC.
- **Stocks (6).** AMZN, ARM, DDOG, NVDA, SNPS, TEAM, selected from the NASDAQ-100 by a liquidity-quintile procedure (5 names spanning the quintiles plus NVDA as a high-volume anchor).
- **Period.** 127 trading days, 1 July – 30 December 2024.
- **Splits** (chronological, no shuffling): Train 60 % (76 days), Val 20 % (25 days), Test 20 % (26 days, 21 Nov – 30 Dec 2024).
- **Target.** Three-class smoothed mid-price direction at horizon *h*, with symmetric per-(symbol, horizon) γ thresholds derived from training-partition return quantiles. Encoding: `0 = down`, `1 = stationary`, `2 = up`, `-1 = end-of-day NaN`.
- **Horizons.** *h* ∈ {10, 20, 50, 100, 1000} order-book events.
- **Test grid.** 6 symbols × 5 horizons = **30 cells**.

> ⚠ **The data is not in this repository.** Raw NASDAQ ITCH is licensed from Databento and cannot be redistributed. See [Reproducibility & data access](#reproducibility--data-access) for how to obtain it.

---

## Repository layout

```
.
├── README.md                          this file
├── LICENSE                            MIT (covers code, thesis text, own figures)
├── CITATION.cff                       cite-this-repository metadata
├── .env.example                       DATABENTO_API_KEY template
├── requirements.txt                   data acquisition + stock selection
├── requirements_deep.txt              deep LOB models (deeplob/deepof/deepvol/tlob)
├── requirements_eval.txt              evaluation harness (arch, scikit-learn, scipy)
├── requirements_tsfm.txt              TSFM stack (chronos, timesfm, uni2ts; needs Python <3.12)
│
├── scripts/                           command-line pipeline
│   ├── data_processing/               Databento download, stock selection, LOB processing
│   ├── deep/                          DeepLOB / DeepOF / DeepVOL / TLOB training
│   ├── tsfm/                          zero-shot inference + Chronos-2/TimesFM-2.5/Toto fine-tuning
│   ├── support/                       Parquet + streaming validators
│   ├── evaluate.py                    unified metrics + MCS + Diebold–Mariano
│   ├── run_eval_local.sh              canonical local eval driver
│   └── build_appendix_tables.py       LaTeX tables for the thesis appendix
│
├── notebooks/                         Colab-driven training / inference (23 notebooks)
│   ├── explore/                       initial data exploration
│   ├── ar/  logreg/                   statistical baselines
│   ├── deep/                          deep LOB training (A100)
│   ├── tsfm/                          zero-shot, fine-tuning, repr & ctx sensitivity sweeps
│   └── eval/                          local_evaluate_master.ipynb (canonical evaluator)
│
├── experiments/moirai2_finetuning/    custom Moirai-2 LoRA adapter contribution
│                                      (own README with implementation notes)
│
└── evaluation_master/                 aggregated eval outputs reported in the thesis (~11 MB)
    ├── synthesis.csv                  top-level summary
    ├── main/                          primary results: ZS vs FT, MCS, DM, reliability
    ├── ctx/                           context-length sensitivity
    ├── repr/                          representation choice sensitivity
    └── stride/                        test-stride sensitivity
```

---

## Reproducibility & data access

The raw NASDAQ ITCH data is licensed from Databento and cannot be redistributed under their terms of use. The derived artefacts are hosted on a private Google Drive at the author's discretion. These include **processed Parquet files (~44 GB)**, fine-tuned model **weights**, and raw per-cell **prediction tables**.

**To request access**, email **yanikalmer@icloud.com** with a one-line description of your intended use.

**What you can do without Drive access:**

- Request a copy of the thesis from the author (email above); the thesis is not redistributed in this repository
- Inspect every aggregated evaluation output: [`evaluation_master/`](evaluation_master/); every headline number in the thesis is derived from these CSVs
- Re-acquire the raw data yourself (Databento account + API key required; `scripts/data_processing/databento_cost_preview.py` quotes the cost before download)
- Train all models from scratch on your own processed data

**What you need Drive access for:**

- Skipping the multi-day raw-data download and processing step
- Skipping the GPU-heavy training phases (~30–80 A100-hours for deep models, ~30–35 for LoRA fine-tuning, ~15–20 for zero-shot TSFM inference)
- Reproducing exact predictions cell-for-cell (point estimates vary slightly with random seed and stride sampling on re-runs)

---

## Setup

The TSFM stack (`uni2ts`, `timesfm`) caps Python `<3.12`, so **Python 3.11 is the recommended baseline** for all phases.

Three suggested virtual environments by phase:

```bash
# 1. Base: data acquisition + evaluation harness
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements_eval.txt

# 2. Deep LOB models (only if running deep training locally)
python3.11 -m venv .venv-deep && source .venv-deep/bin/activate
pip install -r requirements_deep.txt

# 3. TSFMs (only if running TSFM locally)
python3.11 -m venv .venv-tsfm && source .venv-tsfm/bin/activate
pip install -r requirements_tsfm.txt
```

In practice, deep training and TSFM inference + fine-tuning happen on Colab via the notebooks under `notebooks/`. The base+eval venv is what you need locally for data acquisition and aggregation.

**Databento API key** (only needed for data acquisition):

```bash
cp .env.example .env
# then edit .env and set DATABENTO_API_KEY=<your key>
```

---

## Reproduction

Three tutorials covering different start points.

### Tutorial A: Replicate headline numbers from aggregated CSVs

Fastest path. **No GPU, no Drive access needed.** Every headline number reported in the thesis derives from the CSVs under `evaluation_master/`.

```bash
# Per-cell main-evaluation classification metrics
head evaluation_master/main/classification_metrics.csv

# Per-cell MCS membership and per-variant survival
head evaluation_master/main/mcs_by_variant.csv
head evaluation_master/main/mcs_results.csv

# Per-pair Diebold–Mariano tests (focused set)
head evaluation_master/main/dm_pairs_focus.csv

# Top-level synthesis row
cat evaluation_master/synthesis.csv

# Sensitivity studies
ls evaluation_master/ctx/      # context length
ls evaluation_master/repr/     # representation choice
ls evaluation_master/stride/   # test stride
```

### Tutorial B: Reproduce from processed Parquet to results

Skip data acquisition. Get processed Parquet from Drive, then train + infer + evaluate.

```bash
# 1. Pull processed/ from Drive (see Reproducibility & data access)
#    Expected layout: /path/to/processed/{AMZN,ARM,DDOG,NVDA,SNPS,TEAM}/features_labels.parquet

# 2. Deep model training (per stock × horizon)
python scripts/deep/train_deep.py \
  --processed-dir /path/to/processed \
  --output-dir results/deep \
  --models deeplob deepof deepvol \
  --symbols AMZN ARM DDOG NVDA SNPS TEAM \
  --horizons 10 20 50 100 1000

# 3. Zero-shot TSFM inference
python scripts/tsfm/run_tsfm.py \
  --processed-dir /path/to/processed \
  --output-dir results/tsfm \
  --models chronos2 timesfm moirai2 sundial toto fincast flowstate \
  --context-len 512 --stride 500

# 4. (Optional) LoRA fine-tuning per stock
python scripts/tsfm/finetune_chronos2.py --processed-dir /path/to/processed ...
python scripts/tsfm/finetune_timesfm.py  --processed-dir /path/to/processed ...
python -m experiments.moirai2_finetuning.train --processed-dir /path/to/processed ...

# 5. Aggregate → metrics + MCS + DM
bash scripts/run_eval_local.sh
```

GPU-heavy steps in practice ran on Colab via `notebooks/`. Each notebook mounts Drive and dispatches to the same scripts.

### Tutorial C: Full pipeline from raw Databento

```bash
# 1. Stock selection (NASDAQ-100 liquidity quintiles, last 12 months)
python scripts/data_processing/select_stocks.py

# 2. Preview Databento cost before downloading (charges per byte)
python scripts/data_processing/databento_cost_preview.py quote \
  --dataset XNAS.ITCH --schema mbp-10 \
  --symbols AMZN ARM DDOG NVDA SNPS TEAM \
  --start 2024-07-01 --end 2024-12-30

# 3. Download
python scripts/data_processing/databento_download.py \
  --dataset XNAS.ITCH --schema mbp-10 \
  --symbols AMZN ARM DDOG NVDA SNPS TEAM \
  --start 2024-07-01 --end 2024-12-30 \
  --output data/raw

# 4. Process to Parquet (γ thresholds, labels, features)
python scripts/data_processing/process_lob.py \
  --input-dirs data/raw \
  --output-dir data/processed \
  --symbols AMZN ARM DDOG NVDA SNPS TEAM

# 5. Continue with Tutorial B from step 2 onward
```

---

## Notebooks

The 23 notebooks under [`notebooks/`](notebooks/) are the Colab-driven training and inference entry points. Each mounts Google Drive, installs its requirements cell, and dispatches to a script under `scripts/` or `experiments/`. The one exception is `eval/local_evaluate_master.ipynb`, which is fully local and resolves the repo root dynamically (no Drive required).

**Drive layout assumed by the Colab notebooks.** Each Colab notebook mounts Google Drive at `/content/drive` and reads/writes under `MyDrive/Bachelor-Thesis/`. To run them as-is, mirror this layout in your own Drive:

```
MyDrive/Bachelor-Thesis/
├── processed/                    processed Parquet (request from author)
└── results/                      model outputs, checkpoints, predictions
    ├── deep/
    ├── tsfm/
    │   ├── chronos2/  timesfm/  moirai2/  sundial/  toto/  fincast/  flowstate/
    │   ├── finetuned/            LoRA adapters + full-FT checkpoints + predictions
    │   └── ft_checkpoints/
    ├── ar/
    └── logreg/
```

Or override the `PROCESSED_DIR` / `OUTPUT_DIR` constants at the top of each notebook.

- **`explore/explore_data.ipynb`**: initial data exploration and feature sanity checks.
- **`ar/`, `logreg/`**: statistical baselines (CPU, no Drive required for these).
- **`deep/colab_train_*.ipynb`** (×4): DeepLOB, DeepOF, DeepVOL, TLOB training (A100 recommended).
- **`tsfm/colab_run_*.ipynb`** (×8): zero-shot inference for each TSFM (Chronos-2, TimesFM-2.5, Moirai-2, Sundial, Toto, FinCast, FlowState, Lag-Llama).
- **`tsfm/colab_finetune_*.ipynb`** (×5): LoRA and full-FT recipes (Chronos-2, TimesFM-2.5, Toto).
- **`tsfm/colab_repr_ctx_*.ipynb`** (×2): per-model representation and context-length sensitivity sweeps (Chronos-2, TimesFM-2.5). These produce the data underlying thesis §6.2 and §6.3.
- **`eval/local_evaluate_master.ipynb`**: canonical local evaluation notebook; aggregates raw per-cell predictions into `evaluation_master/`.

---

## Moirai-2 LoRA contribution

The released `uni2ts` library does not expose a LoRA fine-tuning path for Moirai-2 (open issue [`uni2ts#231`](https://github.com/SalesforceAIResearch/uni2ts/issues/231)). This repository contributes a from-scratch LoRA adapter (~1,500 LOC) in [`experiments/moirai2_finetuning/`](experiments/moirai2_finetuning/), comprising a Lightning wrapper, a single-patch causal data pipeline, multi-token target alignment, and per-*k* loss masking. The pre-trained quantile output head is preserved; LoRA targets only the attention QKV/output and FFN projections.

In the thesis benchmark, this is **the only fine-tuned TSFM configuration that gains accuracy over zero-shot** (+0.61 pp mean accuracy across 6 stocks × 5 horizons). Setup, design notes, and reproduction instructions live in [`experiments/moirai2_finetuning/README.md`](experiments/moirai2_finetuning/README.md).

---

## Citation

A `CITATION.cff` is included so GitHub renders a *"Cite this repository"* button. To cite the thesis directly:

```bibtex
@thesis{almer2026lobtsfm,
  title    = {Can Time Series Foundation Models Predict Limit Order Book
              Mid-Price Movements? A Comparative Study Against Deep
              Learning Baselines},
  author   = {Almer, Yanik},
  year     = {2026},
  month    = {5},
  school   = {University of St.\,Gallen (HSG)},
  type     = {Bachelor's thesis},
  url      = {https://github.com/YanikAlmer/lob-tsfm-benchmark},
}
```

---

## License

Released under the **MIT License** (see [`LICENSE`](LICENSE)). The license covers all code and content in this repository. The thesis text and figures are not included; request a copy from the author.

Third-party model weights (Chronos-2, TimesFM-2.5, Moirai-2, Sundial, Toto, FinCast, FlowState, Lag-Llama, deep LOB family implementations) are subject to their respective upstream licenses. The Databento data is licensed separately and is not redistributed in this repository.

---

## Acknowledgments

Thesis supervised by Prof. Dr. Lukas Gonon (HSG). The empirical work depends on the model implementations published by Amazon (Chronos-2), Google Research (TimesFM-2.5), Salesforce AI Research (Moirai-2 / `uni2ts`), Tsinghua THUML (Sundial), Datadog (Toto), the FinCast authors, IBM Granite (FlowState), and the deep LOB family implementations of Lucchese et al. Statistical inference uses the `arch` package implementation of the Model Confidence Set.
