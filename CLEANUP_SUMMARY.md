# Public-release cleanup summary

This repository is a sanitized public version of the CIN2+ risk-stratification experimental codebase.

## Removed from the uploaded working folder

- Raw clinical Excel files under `data/raw/`.
- Processed patient-level datasets under `data/processed/` and `results/processed_data/`.
- Patient-level external-validation datasets and predictions.
- Out-of-fold and calibrated per-case prediction files.
- Trained model objects and calibrators (`*.pkl`, `*.joblib`).
- SHAP summary/waterfall images and generated manuscript figures.
- Generated audit reports that may encode value distributions from private data.
- Python bytecode caches and temporary notebooks.

## Preserved

- Source code under `src/`.
- Stepwise analysis scripts under `scripts/`.
- Configuration files under `configs/`.
- Documentation under `docs/`.
- Unit tests under `tests/`.
- Non-sensitive synthetic datasets under `data/synthetic/`.

## Privacy posture

The public repository contains code and synthetic examples only. Real clinical data, private derived datasets, private trained model bundles, and generated patient-level outputs are excluded by design and covered by `.gitignore`.
