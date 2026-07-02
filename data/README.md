# Data policy

This public repository does **not** contain patient-level clinical data from the published study.

Included files:

- `data/synthetic/development_synthetic.csv`
- `data/synthetic/external_synthetic.csv`

These files are artificial examples generated only to exercise the pipeline and demonstrate the expected schema. They must not be interpreted as clinical evidence.

Private data should be placed locally under `data/raw/` and should not be committed. The `.gitignore` file excludes raw, processed, and derived patient-level outputs by default.
