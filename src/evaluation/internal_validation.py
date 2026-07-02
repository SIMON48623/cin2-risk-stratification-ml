from pathlib import Path

import pandas as pd

from src.constants import PROJECT_ROOT
from src.data_io import read_analysis_dataset
from src.feature_sets import EXTENDED_FEATURES, PRIMARY_FEATURES
from src.logging_utils import get_logger
from src.metrics import binary_metrics
from src.preprocessing import build_model_pipeline
from src.splitters import make_stratified_cv
from src.utils import safe_to_csv, seed_everything

logger = get_logger(__name__)


def get_feature_set(name: str) -> list[str]:
    return PRIMARY_FEATURES if name == 'primary' else EXTENDED_FEATURES


def run_internal_oof(model_name: str, feature_set_name: str = 'primary'):
    seed_everything(42)
    df = read_analysis_dataset(feature_set_name)
    features = get_feature_set(feature_set_name)
    X = df[features].copy()
    y = df['pathology_group'].astype(int).to_numpy()
    cv = make_stratified_cv()
    oof_rows = []
    fold_rows = []
    for fold_idx, (tr, va) in enumerate(cv.split(X, y), start=1):
        pipe = build_model_pipeline(model_name=model_name, feature_names=features, random_state=42 + fold_idx)
        pipe.fit(X.iloc[tr], y[tr])
        prob = pipe.predict_proba(X.iloc[va])[:, 1]
        fold_rows.append({'model_name': model_name, 'feature_set_name': feature_set_name, 'fold': fold_idx, **binary_metrics(y[va], prob)})
        oof_rows.append(pd.DataFrame({'analysis_id': df.iloc[va]['analysis_id'].to_numpy(), 'fold': fold_idx, 'model_name': model_name, 'feature_set_name': feature_set_name, 'y_true': y[va], 'y_pred_proba': prob}))
        logger.info('Completed fold %s for %s', fold_idx, model_name)
    oof_df = pd.concat(oof_rows, ignore_index=True)
    fold_df = pd.DataFrame(fold_rows)
    overall_df = pd.DataFrame([{'model_name': model_name, 'feature_set_name': feature_set_name, **binary_metrics(oof_df['y_true'], oof_df['y_pred_proba'])}])
    safe_to_csv(oof_df, PROJECT_ROOT / 'results/oof_predictions' / f'oof_{model_name}.csv')
    safe_to_csv(fold_df, PROJECT_ROOT / 'results/fold_metrics' / f'{model_name}_fold_metrics.csv')
    return oof_df, fold_df, overall_df
