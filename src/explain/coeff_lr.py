from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression

from src.data_io import read_analysis_dataset
from src.feature_sets import PRIMARY_FEATURES


def fit_logistic_for_interpretation() -> pd.DataFrame:
    df = read_analysis_dataset('primary')
    X = df[PRIMARY_FEATURES]
    y = df['pathology_group'].astype(int)
    imputer = SimpleImputer(strategy='most_frequent')
    X_imp = imputer.fit_transform(X)
    model = LogisticRegression(max_iter=3000, class_weight='balanced', solver='lbfgs')
    model.fit(X_imp, y)
    coef = model.coef_.reshape(-1)
    return pd.DataFrame({'feature': PRIMARY_FEATURES, 'coefficient': coef, 'odds_ratio': np.exp(coef)}).sort_values('odds_ratio', ascending=False)


def fit_logistic_case_contribution() -> pd.DataFrame:
    df = read_analysis_dataset('primary')
    X = df[PRIMARY_FEATURES]
    y = df['pathology_group'].astype(int)
    imputer = SimpleImputer(strategy='most_frequent')
    X_imp = imputer.fit_transform(X)
    model = LogisticRegression(max_iter=3000, class_weight='balanced', solver='lbfgs')
    model.fit(X_imp, y)
    proba = model.predict_proba(X_imp)[:, 1]
    idx = int(np.argmax(proba))
    contribution = X_imp[idx] * model.coef_.reshape(-1)
    return pd.DataFrame({'feature': PRIMARY_FEATURES, 'contribution': contribution, 'patient_probability': float(proba[idx])}).sort_values('contribution', ascending=False)
