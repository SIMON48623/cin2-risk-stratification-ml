from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logging_utils import get_logger
from src.thresholds import choose_operating_points
from src.utils import safe_to_csv
from src.visualization.threshold_plots import plot_threshold_curves

logger = get_logger(__name__)

def main() -> None:
    selected_model = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv').iloc[0]['model_name']
    pred_path = ROOT / 'results/calibrated_predictions' / f'calibrated_{selected_model}.csv'
    if pred_path.exists():
        pred_df = pd.read_csv(pred_path)
        prob = pred_df.get('y_pred_proba_used', pred_df.get('y_pred_proba_calibrated', pred_df['y_pred_proba']))
    else:
        pred_df = pd.read_csv(ROOT / 'results/oof_predictions' / f'oof_{selected_model}.csv')
        prob = pred_df['y_pred_proba']
    candidates_df, operating_df = choose_operating_points(pred_df['y_true'], prob)
    safe_to_csv(candidates_df, ROOT / 'results/thresholds/threshold_candidates.csv')
    safe_to_csv(operating_df, ROOT / 'results/thresholds/threshold_operating_points.csv')
    safe_to_csv(operating_df, ROOT / 'results/internal_metrics/threshold_metrics_internal.csv')
    plot_threshold_curves(candidates_df, str(ROOT / 'results/figures/internal_threshold_curves.png'), 'Threshold operating curves')
    logger.info('Threshold report generated for %s', selected_model)

if __name__ == '__main__':
    main()
