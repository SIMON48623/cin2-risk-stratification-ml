from __future__ import annotations

from pathlib import Path
import json
import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_BUNDLE_DIR = PROJECT_ROOT / 'app' / 'model_bundle'


def bundle_exists():
    return (MODEL_BUNDLE_DIR / 'selected_model.pkl').exists()


def load_bundle():
    model = joblib.load(MODEL_BUNDLE_DIR / 'selected_model.pkl')
    calibrator = None
    if (MODEL_BUNDLE_DIR / 'calibrator.pkl').exists():
        calibrator = joblib.load(MODEL_BUNDLE_DIR / 'calibrator.pkl')
    with open(MODEL_BUNDLE_DIR / 'feature_schema.json', 'r', encoding='utf-8') as f:
        feature_schema = json.load(f)
    with open(MODEL_BUNDLE_DIR / 'threshold_policy.json', 'r', encoding='utf-8') as f:
        threshold_policy = json.load(f)
    explain_manifest = {}
    manifest_path = PROJECT_ROOT / 'results' / 'explainability' / 'explainability_manifest.json'
    if manifest_path.exists():
        explain_manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    return model, calibrator, feature_schema, threshold_policy, explain_manifest


def predict_from_input(input_dict):
    model, calibrator, feature_schema, threshold_policy, explain_manifest = load_bundle()
    features = feature_schema['features']
    df = pd.DataFrame([{feat: input_dict.get(feat) for feat in features}])
    raw_prob = model.predict_proba(df)[:, 1][0]
    used_prob = calibrator.predict([raw_prob])[0] if calibrator is not None else raw_prob
    return {
        'raw_probability': float(raw_prob),
        'used_probability': float(used_prob),
        'threshold_policy': threshold_policy,
        'explain_manifest': explain_manifest,
    }
