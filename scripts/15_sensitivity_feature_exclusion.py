from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import read_analysis_dataset
from src.feature_sets import PRIMARY_FEATURES
from src.logging_utils import get_logger
from src.metrics import binary_metrics
from src.preprocessing import build_model_pipeline
from src.splitters import make_stratified_cv
from src.utils import safe_to_csv

logger = get_logger(__name__)

def run_custom_oof(model_name, features, analysis_name):
    df = read_analysis_dataset('primary')
    X = df[features]
    y = df['pathology_group'].astype(int).to_numpy()
    cv = make_stratified_cv()
    oof_prob = pd.Series(index=df.index, dtype=float)
    for fold_idx, (tr, va) in enumerate(cv.split(X, y), start=1):
        pipe = build_model_pipeline(model_name, feature_names=features, random_state=42 + fold_idx)
        pipe.fit(X.iloc[tr], y[tr])
        oof_prob.iloc[va] = pipe.predict_proba(X.iloc[va])[:, 1]
    return {'analysis_name':analysis_name, 'model_name':model_name, **binary_metrics(y, oof_prob.to_numpy())}

def main() -> None:
    selected_model = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv').iloc[0]['model_name']
    reduced_no_child = [f for f in PRIMARY_FEATURES if f != 'child_alive']
    reduced_repro = [f for f in PRIMARY_FEATURES if f not in {'gravidity','parity','child_alive'}]
    reduced_clinic = ['HPV_overall','HPV16','HPV18','cytology_grade','colpo_impression','TZ_type','iodine_negative']
    rows = [
        run_custom_oof(selected_model, PRIMARY_FEATURES, 'full_primary'),
        run_custom_oof(selected_model, reduced_no_child, 'exclude_child_alive'),
        run_custom_oof(selected_model, reduced_repro, 'exclude_reproductive_history'),
        run_custom_oof(selected_model, reduced_clinic, 'routine_clinic_only'),
    ]
    safe_to_csv(pd.DataFrame(rows), ROOT / 'results/sensitivity/sensitivity_feature_exclusion.csv')
    logger.info('Feature exclusion sensitivity finished.')

if __name__ == '__main__':
    main()
