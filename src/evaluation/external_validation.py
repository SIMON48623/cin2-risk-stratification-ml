import pandas as pd
import joblib

from src.constants import PROJECT_ROOT
from src.data_io import read_analysis_dataset, read_external_raw_dataset
from src.feature_sets import EXTENDED_FEATURES, PRIMARY_FEATURES
from src.logging_utils import get_logger
from src.metrics import binary_metrics, calibration_curve_table
from src.preprocessing import build_model_pipeline
from src.utils import safe_to_csv

logger = get_logger(__name__)


def prepare_external_dataset(raw_df: pd.DataFrame) -> pd.DataFrame:
    df = raw_df.copy()
    if 'pathology_fig' in df.columns and 'clinician_image_assessment' not in df.columns:
        df = df.rename(columns={'pathology_fig': 'clinician_image_assessment'})
    numeric_cols = ['age','menopausal_status','gravidity','parity','HPV_overall','HPV16','HPV18','HPV_other_hr','cytology_grade','colpo_impression','TZ_type','iodine_negative','atypical_vessels','child_alive','clinician_image_assessment','pathology_group']
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df[df['pathology_group'].isin([0, 1])].copy()
    df['analysis_id'] = range(1, len(df) + 1)
    return df


def run_external_validation(selected_model_name: str, feature_set_name: str = 'primary'):
    dev_df = read_analysis_dataset(feature_set_name)
    try:
        external_raw = read_external_raw_dataset()
    except FileNotFoundError:
        logger.warning('External dataset not found. Skipping external validation.')
        return {}
    ext_df = prepare_external_dataset(external_raw)
    features = PRIMARY_FEATURES if feature_set_name == 'primary' else EXTENDED_FEATURES
    pipe = build_model_pipeline(selected_model_name, feature_names=features, random_state=42)
    pipe.fit(dev_df[features], dev_df['pathology_group'].astype(int))
    raw_prob = pipe.predict_proba(ext_df[features])[:, 1]
    prob = raw_prob
    calib_path = PROJECT_ROOT / 'results/calibrated_predictions' / f'{selected_model_name}_best_calibrator.pkl'
    calibration_method = 'raw'
    if calib_path.exists():
        calibrator = joblib.load(calib_path)
        prob = calibrator.predict(raw_prob)
        calibration_method = calibrator.method
    pred_df = pd.DataFrame({'analysis_id': ext_df['analysis_id'], 'model_name': selected_model_name, 'feature_set_name': feature_set_name, 'calibration_method': calibration_method, 'y_true': ext_df['pathology_group'].astype(int), 'y_pred_proba': raw_prob, 'y_pred_proba_used': prob})
    metrics_df = pd.DataFrame([{'model_name': selected_model_name, 'feature_set_name': feature_set_name, 'calibration_method': calibration_method, **binary_metrics(pred_df['y_true'], pred_df['y_pred_proba_used'])}])
    curve_df = calibration_curve_table(pred_df['y_true'], pred_df['y_pred_proba_used'])
    safe_to_csv(pred_df, PROJECT_ROOT / 'results/external_validation/external_predictions.csv')
    safe_to_csv(metrics_df, PROJECT_ROOT / 'results/external_validation/model_performance_external.csv')
    safe_to_csv(curve_df, PROJECT_ROOT / 'results/external_validation/calibration_curve_external.csv')
    return {'predictions': pred_df, 'metrics': metrics_df, 'calibration_curve': curve_df}
