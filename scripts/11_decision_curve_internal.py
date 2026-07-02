from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_curve import decision_curve_table
from src.logging_utils import get_logger
from src.utils import safe_to_csv
from src.visualization.decision_curve_plots import plot_decision_curve

logger = get_logger(__name__)

def main() -> None:
    selected_model = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv').iloc[0]['model_name']
    pred_path = ROOT / 'results/calibrated_predictions' / f'calibrated_{selected_model}.csv'
    if pred_path.exists():
        pred_df = pd.read_csv(pred_path)
        pred_df['y_pred_proba_used'] = pred_df.get('y_pred_proba_used', pred_df.get('y_pred_proba_calibrated', pred_df['y_pred_proba']))
    else:
        pred_df = pd.read_csv(ROOT / 'results/oof_predictions' / f'oof_{selected_model}.csv')
        pred_df['y_pred_proba_used'] = pred_df['y_pred_proba']
    dca_df = decision_curve_table(pred_df['y_true'], pred_df['y_pred_proba_used'], model_name=selected_model)
    safe_to_csv(dca_df, ROOT / 'results/decision_curve/decision_curve_internal.csv')
    plot_decision_curve(dca_df, str(ROOT / 'results/figures/figure_3_internal_decision_curve.png'), 'Internal decision curve')
    logger.info('Internal DCA generated for %s', selected_model)

if __name__ == '__main__':
    main()
