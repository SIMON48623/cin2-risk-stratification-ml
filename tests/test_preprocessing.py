from src.feature_sets import PRIMARY_FEATURES
from src.preprocessing import build_model_pipeline

def test_build_logistic_pipeline():
    pipe = build_model_pipeline("logistic", PRIMARY_FEATURES)
    assert "preprocessor" in pipe.named_steps
