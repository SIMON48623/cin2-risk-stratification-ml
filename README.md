# CIN2+ Calibrated Risk Stratification ML

Public reproducibility code for **calibrated and explainable CIN2+ risk stratification using routine clinical variables**.

This repository is a sanitized public version of the experimental workflow behind the published CIN2+ risk-stratification study. It is intended to show the modelling pipeline, not to release patient-level data or a deployable medical device.

## What is included

- Config-driven schema mapping for routine structured clinical variables.
- Data audit and analysis-dataset construction scripts.
- Internal out-of-fold evaluation for logistic regression, XGBoost, LightGBM, random forest, elastic-net, and tabular neural-network baselines.
- Probability calibration, decision-curve analysis, threshold reporting, external-validation scaffolding, sensitivity analysis, subgroup analysis, and explainability scripts.
- Synthetic example datasets under `data/synthetic/` so the code can be inspected and smoke-tested without private clinical data.

## What is intentionally not included

This public release does **not** include:

- original clinical Excel/CSV files;
- processed patient-level datasets;
- train/test split files;
- out-of-fold predictions or calibrated per-case predictions;
- per-case SHAP/waterfall explanations;
- model weights trained on private data;
- reviewer files, ethics documents, or hospital-internal material.

The `.gitignore` excludes raw data, processed data, model bundles, and generated results by default.

## Repository layout

```text
configs/          Configuration files for paths, schema, features, models and thresholds
src/              Reusable pipeline modules
scripts/          Stepwise analysis scripts
app/              Optional Streamlit prototype code; trained private model bundle is not included
data/synthetic/   Non-sensitive synthetic example datasets
results/          Runtime output directory; generated files are ignored by Git
docs/             Analysis notes and reproducibility checklist
tests/            Lightweight unit tests
```

## Quick start on synthetic data

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/00_audit_raw_data.py
python scripts/01_build_analysis_dataset.py
python scripts/03_run_oof_logistic.py
```

The default `configs/paths.yaml` points to:

```text
data/synthetic/development_synthetic.csv
data/synthetic/external_synthetic.csv
```

For private local replication, place your approved internal datasets under `data/raw/`, update `configs/paths.yaml`, run the scripts locally, and do not commit generated outputs.

## Data-availability statement

The real clinical datasets used in the published study are not publicly released because they contain patient-level clinical information. This repository provides code and synthetic examples only. The synthetic examples are artificial and must not be interpreted as clinical evidence.

## Citation

Wu Y, Wang A. *Calibrated and Explainable CIN2+ Risk Stratification Using Routine Clinical Data: Development and External Validation*. International Journal of Women's Health. 2026;18:614964. DOI: 10.2147/IJWH.S614964.

## Disclaimer

This repository is for research reproducibility and portfolio demonstration. It is not a medical device and must not be used for diagnosis, triage, or treatment decisions.
