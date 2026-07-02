from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.evaluation.internal_validation import run_internal_oof
from src.logging_utils import get_logger
from src.metrics import binary_metrics
from src.utils import safe_to_csv

logger = get_logger(__name__)

def main() -> None:
    selected_model = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv').iloc[0]['model_name']
    primary_oof, _, _ = run_internal_oof(model_name=selected_model, feature_set_name='primary')
    extended_oof, _, _ = run_internal_oof(model_name=selected_model, feature_set_name='extended')
    summary = pd.DataFrame([
        {'analysis_name':'primary', 'model_name':selected_model, **binary_metrics(primary_oof['y_true'], primary_oof['y_pred_proba'])},
        {'analysis_name':'extended_with_clinician_image_assessment', 'model_name':selected_model, **binary_metrics(extended_oof['y_true'], extended_oof['y_pred_proba'])},
    ])
    safe_to_csv(summary, ROOT / 'results/sensitivity/sensitivity_add_clinician_score.csv')
    logger.info('Sensitivity analysis with clinician score finished.')

if __name__ == '__main__':
    main()
