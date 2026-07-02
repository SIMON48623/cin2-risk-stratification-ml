from __future__ import annotations

import sys
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.calibration import calibrate_prediction_frame
from src.logging_utils import get_logger
from src.utils import safe_to_csv
from src.visualization.calibration_plots import plot_calibration_curves

logger = get_logger(__name__)

def main() -> None:
    rank_df = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv')
    top_models = rank_df.head(2)['model_name'].tolist()
    summary_rows = []
    curve_inputs = {}
    for model_name in top_models:
        oof_df = pd.read_csv(ROOT / 'results/oof_predictions' / f'oof_{model_name}.csv')
        summary_df, outputs, calibrators = calibrate_prediction_frame(oof_df)
        summary_df.insert(0, 'model_name', model_name)
        summary_rows.append(summary_df)
        best_method = summary_df.sort_values(['brier_score', 'ece', 'auroc'], ascending=[True, True, False]).iloc[0]['method']
        if best_method != 'raw':
            joblib.dump(calibrators[best_method], ROOT / 'results/calibrated_predictions' / f'{model_name}_best_calibrator.pkl')
        best_df = outputs[best_method if best_method != 'raw' else 'raw'].copy()
        prob_col = 'y_pred_proba_calibrated' if 'y_pred_proba_calibrated' in best_df.columns else 'y_pred_proba'
        best_df['y_pred_proba_used'] = best_df[prob_col]
        safe_to_csv(best_df, ROOT / 'results/calibrated_predictions' / f'calibrated_{model_name}.csv')
        curve_inputs[f'{model_name}_raw'] = outputs['raw'].assign(y_pred_proba_used=outputs['raw']['y_pred_proba'])
        for method in ('sigmoid', 'isotonic'):
            if method in outputs:
                curve_inputs[f'{model_name}_{method}'] = outputs[method].assign(y_pred_proba_used=outputs[method]['y_pred_proba_calibrated'])
    safe_to_csv(pd.concat(summary_rows, ignore_index=True), ROOT / 'results/internal_metrics/calibration_metrics_internal.csv')
    plot_calibration_curves(curve_inputs, prob_col='y_pred_proba_used', output_path=str(ROOT / 'results/figures/figure_2_internal_calibration_curves.png'), title='Internal calibration curves')
    logger.info('Calibration step finished for models: %s', top_models)

if __name__ == '__main__':
    main()
