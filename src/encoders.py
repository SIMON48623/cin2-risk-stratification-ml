from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from src.feature_sets import CONTINUOUS_FEATURES
from src.imputers import build_numeric_imputer, build_categorical_imputer

def build_preprocessor(feature_names, scale_numeric):
    numeric_features = [f for f in feature_names if f in CONTINUOUS_FEATURES]
    categorical_features = [f for f in feature_names if f not in numeric_features]
    num_steps = [('imputer', build_numeric_imputer())]
    if scale_numeric:
        num_steps.append(('scaler', StandardScaler()))
    num_pipe = Pipeline(num_steps)
    cat_pipe = Pipeline([('imputer', build_categorical_imputer())])
    return ColumnTransformer([
        ('num', num_pipe, numeric_features),
        ('cat', cat_pipe, categorical_features),
    ], remainder='drop', verbose_feature_names_out=False)
