# Results policy

Generated outputs are intentionally not committed in this public release.

The pipeline writes intermediate datasets, out-of-fold predictions, calibrated predictions, model objects, per-case explanations, figures, and tables under `results/` and `app/model_bundle/`. These outputs can be derived from private clinical data, so they are ignored by Git by default.

Run the scripts on the synthetic examples for a non-sensitive smoke test, or run them locally with private data without committing generated artifacts.
