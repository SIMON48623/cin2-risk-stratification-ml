from sklearn.pipeline import Pipeline
from src.encoders import build_preprocessor
from src.models.base import build_estimator

def build_model_pipeline(model_name, feature_names, random_state=42):
    scale_numeric = model_name in {'logistic', 'elastic_net'}
    return Pipeline([
        ('preprocessor', build_preprocessor(feature_names, scale_numeric=scale_numeric)),
        ('model', build_estimator(model_name, random_state=random_state)),
    ])
