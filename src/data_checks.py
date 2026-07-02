from __future__ import annotations

import pandas as pd

from src.feature_sets import LOW_PREVALENCE_EXCLUDE

SENSITIVE_IDENTIFIER_COLUMNS = {'patient_id', 'patient_name'}
from src.schema import LABEL_COLUMN, RENAMED_IMAGE_ASSESSMENT_COLUMN, missing_required_columns, valid_value_map


def validate_required_columns(df):
    return missing_required_columns(df)


def invalid_value_report(df):
    rows = []
    for col, valid_set in valid_value_map().items():
        if col not in df.columns:
            continue
        series = df[col].dropna()
        invalid = (~series.isin(valid_set)).sum()
        rows.append({'column': col, 'invalid_count': int(invalid), 'allowed_values': ','.join(map(str, sorted(valid_set)))})
    return pd.DataFrame(rows).sort_values(['invalid_count', 'column'], ascending=[False, True])


def missingness_report(df):
    return pd.DataFrame([
        {'column': col, 'missing_count': int(df[col].isna().sum()), 'missing_rate': round(df[col].isna().mean(), 4), 'dtype': str(df[col].dtype)}
        for col in df.columns
    ]).sort_values(['missing_rate', 'column'], ascending=[False, True])


def value_distribution_report(df, top_n=20):
    rows = []
    for col in df.columns:
        if col in SENSITIVE_IDENTIFIER_COLUMNS:
            continue
        vc = df[col].value_counts(dropna=False).head(top_n)
        for val, cnt in vc.items():
            rows.append({'column': col, 'value': 'NaN' if pd.isna(val) else val, 'count': int(cnt), 'rate': round(int(cnt) / max(len(df), 1), 4)})
    return pd.DataFrame(rows)


def low_prevalence_report(df, positive_threshold=5, prevalence_threshold=0.02):
    rows = []
    for col in df.columns:
        if col in SENSITIVE_IDENTIFIER_COLUMNS:
            continue
        s = pd.to_numeric(df[col], errors='coerce').dropna()
        if s.empty or not set(s.unique().tolist()).issubset({0, 1}):
            continue
        pos = int((s == 1).sum())
        prev = pos / max(len(s), 1)
        rows.append({'column': col, 'positive_count': pos, 'prevalence': round(prev, 4), 'flag_low_prevalence': pos <= positive_threshold or prev < prevalence_threshold, 'blueprint_default_exclude': col in LOW_PREVALENCE_EXCLUDE})
    return pd.DataFrame(rows).sort_values(['flag_low_prevalence', 'prevalence', 'column'], ascending=[False, True, True])


def data_audit_summary(df, dataset_name='dataset'):
    label = pd.to_numeric(df[LABEL_COLUMN], errors='coerce') if LABEL_COLUMN in df.columns else pd.Series(dtype=float)
    return pd.DataFrame([
        {'dataset': dataset_name, 'metric': 'n_rows_raw', 'value': int(len(df))},
        {'dataset': dataset_name, 'metric': 'n_columns_raw', 'value': int(df.shape[1])},
        {'dataset': dataset_name, 'metric': 'n_label_valid_rows', 'value': int(label.isin([0, 1]).sum()) if not label.empty else 0},
        {'dataset': dataset_name, 'metric': 'label_positive_count', 'value': int((label == 1).sum()) if not label.empty else None},
        {'dataset': dataset_name, 'metric': 'label_positive_rate', 'value': round(float((label == 1).mean()), 4) if not label.empty else None},
    ])


def build_audit_payload(df, dataset_name='dataset'):
    return {'dataset': dataset_name, 'n_rows_raw': int(len(df)), 'n_columns_raw': int(df.shape[1]), 'columns': df.columns.tolist()}
