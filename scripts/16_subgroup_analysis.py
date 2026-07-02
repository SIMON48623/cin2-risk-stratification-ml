from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import read_analysis_dataset
from src.evaluation.subgroup_analysis import add_age_group, subgroup_metrics
from src.logging_utils import get_logger
from src.utils import safe_to_csv

logger = get_logger(__name__)

def main() -> None:
    selected_model = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv').iloc[0]['model_name']
    pred_path = ROOT / 'results/calibrated_predictions' / f'calibrated_{selected_model}.csv'
    if pred_path.exists():
        pred_df = pd.read_csv(pred_path)
    else:
        pred_df = pd.read_csv(ROOT / 'results/oof_predictions' / f'oof_{selected_model}.csv').assign(y_pred_proba_used=lambda x: x['y_pred_proba'])
    data_df = read_analysis_dataset('primary')
    merged = data_df.merge(pred_df[['analysis_id','y_true','y_pred_proba_used']], on='analysis_id', how='inner')
    merged = add_age_group(merged)
    safe_to_csv(subgroup_metrics(merged, 'age_group'), ROOT / 'results/subgroup/subgroup_age.csv')
    safe_to_csv(subgroup_metrics(merged, 'menopausal_status'), ROOT / 'results/subgroup/subgroup_menopausal_status.csv')
    safe_to_csv(subgroup_metrics(merged, 'HPV_overall'), ROOT / 'results/subgroup/subgroup_hpv_status.csv')
    safe_to_csv(subgroup_metrics(merged, 'TZ_type'), ROOT / 'results/subgroup/subgroup_tz_type.csv')
    logger.info('Subgroup analysis exported.')

if __name__ == '__main__':
    main()
