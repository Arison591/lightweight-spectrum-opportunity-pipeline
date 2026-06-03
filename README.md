# Lightweight Event-Level Spectrum Opportunity Pipeline

This repository contains the core CPU-only code for a lightweight, public-data-driven spectrum opportunity prediction pipeline.

The project is designed for experiments built from public NIST sweep/power data. It derives busy/idle event durations, builds event-level samples, trains lightweight tabular models, evaluates replay-oriented decision metrics, and renders paper-facing tables and figures.

## Scope

- CPU-only
- no deep learning
- reproducible config-driven pipeline
- supports both direct duration inputs and raw sweep/power fallback
- focused on `gamma = {5, 10, 20}` ms binary opportunity prediction

## What Is Included

- core source code under `src/`
- test suite under `tests/`
- runnable configs under `configs/`
- lightweight project documentation

## What Is Not Included

This GitHub-ready repository intentionally does not ship:

- raw downloaded data
- processed event/sample tables
- trained models
- prediction dumps
- paper build artifacts
- local submission folders

Those large local assets are kept outside the repository to make the codebase clean and easy to publish.

## Repository Layout

```text
.
|-- configs/
|-- data/
|   |-- raw/
|   |-- interim/
|   `-- processed/
|-- outputs/
|   |-- domain_stats/
|   |-- figures/
|   |-- logs/
|   |-- metrics/
|   |-- models/
|   |-- preds/
|   `-- tables/
|-- src/
|-- tests/
|-- README.md
`-- requirements.txt
```

The tracked `data/` and `outputs/` folders are placeholders only. They exist so the pipeline can run without changing code paths.

## Install

Use Python 3.9+.

```bash
pip install -r requirements.txt
```

`numpy<2` is pinned to keep the scientific stack stable on common Windows CPU environments.

## Input Data

Put your public NIST files under `data/raw/`.

The pipeline supports two input paths:

1. Duration-first path
   If duration-style files are present, the scanner parses them directly.

2. Raw sweep/power fallback
   If no duration-style files are found, the pipeline can derive event-level busy/idle durations from sweep/power CSV files such as:
   - `Time`
   - `Frequency`
   - `Sweep`
   - per-bin power columns

If timestamps are unavailable, hour-of-day features are disabled automatically.

## Run

### 1. Prepare events and samples

```bash
python -m src.main_prepare --config configs/lite.yaml
```

This step:

- scans `data/raw/`
- builds a catalog
- derives or parses events
- builds supervised samples
- writes domain summary outputs

Typical generated files:

- `outputs/tables/catalog.csv`
- `outputs/tables/domain_summary.csv`
- `data/processed/events_<domain>.csv`
- `data/processed/samples_<domain>.csv`

### 2. Train and evaluate

```bash
python -m src.main_train_eval --config configs/lite.yaml
```

Main settings:

- `within_domain`
- `cross_site`
- optional `cross_band`

Main model families:

- `majority_prior`
- `logreg`
- `random_forest`
- `xgb_noadapt`
- `xgb_source_selection_calibrated`

### 3. Render tables and figures

```bash
python -m src.main_render --config configs/lite.yaml
```

Typical outputs:

- `outputs/tables/domain_summary.csv`
- `outputs/tables/within_domain_results.csv`
- `outputs/tables/cross_site_results.csv`
- `outputs/tables/ablation_results.csv`
- `outputs/figures/duration_histograms.png`
- `outputs/figures/ru_vs_col.png`

## Default Experimental Protocol

- thresholds: `5`, `10`, `20` ms
- chronological split: `60 / 20 / 20`
- calibration support ratio: `0.05`
- source selection: top-`2` by idle-duration histogram Jensen-Shannon divergence
- decision threshold: `0.5`

Feature family:

- recent busy durations
- recent idle durations
- rolling event statistics
- recent busy ratio
- band-family indicator
- optional hour-of-day encoding

All duration features use `log1p`.

## Replay Metrics

The pipeline reports both classification and decision-oriented metrics.

Classification:

- `F1`
- `PR-AUC`
- `ROC-AUC`
- `Brier score`

Replay:

- `CAP@gamma`
- `COL@gamma`
- `RU@gamma`

## Configs

- `configs/lite.yaml`: default lightweight run
- `configs/four_site_lite.yaml`: small multi-site run
- `configs/raw_pilot.yaml`: faster raw-trace pilot
- `configs/smoke.yaml`: synthetic smoke test only

## Tests

Run:

```bash
python -m unittest discover -s tests -v
```

Covered paths include:

- empty raw directory failure handling
- end-to-end smoke execution on synthetic data

## Reproducibility Notes

- no time shuffling is used in train/val/test splits
- `next_idle_duration_ms` is kept in raw milliseconds
- source selection uses only pre-test target references
- calibration safely falls back when support data are insufficient

## Open-Source Hygiene

This repository is structured for code release. Large local assets are ignored by Git, including:

- downloaded raw data
- processed tables
- trained models
- prediction dumps
- local paper artifacts

If you want to reproduce full experiments, place the public data back into `data/raw/` and rerun the pipeline locally.
