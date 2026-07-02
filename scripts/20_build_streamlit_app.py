from __future__ import annotations

import json
import sys
from pathlib import Path

import shutil
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import read_analysis_dataset
from src.feature_sets import PRIMARY_FEATURES
from src.logging_utils import get_logger
from src.preprocessing import build_model_pipeline
from src.exporters.model_cards import write_model_card
from src.utils import safe_to_json

logger = get_logger(__name__)


def main() -> None:
    summary_path = ROOT / 'results/internal_metrics/champion_model_summary.json'
    if summary_path.exists():
        selected_model = json.loads(summary_path.read_text(encoding='utf-8'))['selected_model']
    else:
        selected_model = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv').iloc[0]['model_name']
    df = read_analysis_dataset('primary')
    pipe = build_model_pipeline(selected_model, feature_names=PRIMARY_FEATURES, random_state=42)
    pipe.fit(df[PRIMARY_FEATURES], df['pathology_group'].astype(int))
    joblib.dump(pipe, ROOT / 'app/model_bundle/selected_model.pkl')
    calib_src = ROOT / 'results/calibrated_predictions' / f'{selected_model}_best_calibrator.pkl'
    calibration_method = 'raw'
    if calib_src.exists():
        shutil.copy2(calib_src, ROOT / 'app/model_bundle/calibrator.pkl')
        try:
            calibration_method = joblib.load(calib_src).method
        except Exception:
            calibration_method = 'custom'
    threshold_path = ROOT / 'results/thresholds/threshold_operating_points.csv'
    threshold_policy = pd.read_csv(threshold_path).to_dict(orient='records') if threshold_path.exists() else []
    feature_schema = {'features': PRIMARY_FEATURES, 'defaults': {f: 0 for f in PRIMARY_FEATURES}, 'description': 'Primary CIN2+ feature schema'}
    safe_to_json(feature_schema, ROOT / 'app/model_bundle/feature_schema.json')
    safe_to_json({'selected_model': selected_model, 'thresholds': threshold_policy}, ROOT / 'app/model_bundle/threshold_policy.json')
    write_model_card(str(ROOT / 'app/model_bundle/model_card.md'), selected_model, 'primary', calibration_method, f'{len(threshold_policy)} operating points')
    logger.info('Streamlit model bundle created for %s.', selected_model)


if __name__ == '__main__':
    main()
