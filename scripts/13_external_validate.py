from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.decision_curve import decision_curve_table
from src.evaluation.external_validation import run_external_validation
from src.logging_utils import get_logger
from src.thresholds import apply_operating_points_to_external
from src.utils import safe_to_csv
from src.visualization.calibration_plots import plot_calibration_curves
from src.visualization.decision_curve_plots import plot_decision_curve

logger = get_logger(__name__)


def main() -> None:
    selected_model = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv').iloc[0]['model_name']
    results = run_external_validation(selected_model_name=selected_model, feature_set_name='primary')
    if not results:
        (ROOT / 'results/external_validation/external_validation_summary.txt').write_text(
            'External dataset not found. Configure configs/paths.yaml or set EXTERNAL_DATA_PATH and rerun this script.\n',
            encoding='utf-8',
        )
        logger.warning('External validation skipped because no external data was found.')
        return
    pred_df = results['predictions']
    plot_calibration_curves({'external': pred_df.rename(columns={'y_pred_proba_used': 'prob'})}, prob_col='prob', output_path=str(ROOT / 'results/figures/figure_5_external_calibration.png'), title='External calibration')
    dca_df = decision_curve_table(pred_df['y_true'], pred_df['y_pred_proba_used'], model_name=selected_model)
    safe_to_csv(dca_df, ROOT / 'results/decision_curve/decision_curve_external.csv')
    plot_decision_curve(dca_df, str(ROOT / 'results/figures/figure_6_external_decision_curve.png'), 'External decision curve')
    operating_path = ROOT / 'results/thresholds/threshold_operating_points.csv'
    if operating_path.exists():
        operating_df = pd.read_csv(operating_path)
        ext_threshold_df = apply_operating_points_to_external(pred_df['y_true'], pred_df['y_pred_proba_used'], operating_df)
        safe_to_csv(ext_threshold_df, ROOT / 'results/external_validation/threshold_metrics_external.csv')
        safe_to_csv(ext_threshold_df, ROOT / 'results/thresholds/threshold_transferability_external.csv')
    logger.info('External validation finished.')


if __name__ == '__main__':
    main()
