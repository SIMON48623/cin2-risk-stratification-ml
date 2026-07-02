from __future__ import annotations

from collections import defaultdict
from typing import Iterable

import pandas as pd

from src.settings import DATASET_SCHEMA_CONFIG


LABEL_COLUMN = DATASET_SCHEMA_CONFIG['label_column']
RAW_IMAGE_ASSESSMENT_COLUMN = DATASET_SCHEMA_CONFIG['raw_image_assessment_column']
RENAMED_IMAGE_ASSESSMENT_COLUMN = DATASET_SCHEMA_CONFIG['renamed_image_assessment_column']
IDENTIFIER_COLUMNS = DATASET_SCHEMA_CONFIG.get('identifier_columns', ['patient_id', 'patient_name'])
REQUIRED_INTERNAL_COLUMNS = DATASET_SCHEMA_CONFIG.get('required_internal_columns', [])
OPTIONAL_INTERNAL_COLUMNS = DATASET_SCHEMA_CONFIG.get('optional_internal_columns', [])
COLUMN_ALIASES = DATASET_SCHEMA_CONFIG.get('column_aliases', {})
LABEL_POSITIVE_VALUES = {str(x).strip() for x in DATASET_SCHEMA_CONFIG.get('label_positive_values', [1, '1'])}
LABEL_NEGATIVE_VALUES = {str(x).strip() for x in DATASET_SCHEMA_CONFIG.get('label_negative_values', [0, '0'])}
BINARY_POSITIVE_VALUES = {str(x).strip() for x in DATASET_SCHEMA_CONFIG.get('binary_positive_values', [1, '1'])}
BINARY_NEGATIVE_VALUES = {str(x).strip() for x in DATASET_SCHEMA_CONFIG.get('binary_negative_values', [0, '0'])}
ORDINAL_MAPS = DATASET_SCHEMA_CONFIG.get('ordinal_maps', {})


def _normalized_lookup() -> dict[str, str]:
    lookup: dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            lookup[str(alias).strip().lower()] = canonical
    return lookup


def canonicalize_columns(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    lookup = _normalized_lookup()
    rename_map: dict[str, str] = {}
    used_targets: defaultdict[str, int] = defaultdict(int)
    for col in df.columns:
        key = str(col).strip().lower()
        target = lookup.get(key, str(col).strip())
        used_targets[target] += 1
        if used_targets[target] > 1:
            target = f"{target}__dup{used_targets[target]}"
        rename_map[col] = target
    out = df.rename(columns=rename_map).copy()
    if RAW_IMAGE_ASSESSMENT_COLUMN in out.columns and RENAMED_IMAGE_ASSESSMENT_COLUMN not in out.columns:
        out = out.rename(columns={RAW_IMAGE_ASSESSMENT_COLUMN: RENAMED_IMAGE_ASSESSMENT_COLUMN})
    return out, rename_map


def ensure_identifier_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if DATASET_SCHEMA_CONFIG.get('create_missing_identifiers', True):
        if 'patient_id' not in out.columns:
            out['patient_id'] = [f'case_{i:05d}' for i in range(1, len(out) + 1)]
        if 'patient_name' not in out.columns:
            out['patient_name'] = out['patient_id']
    return out


def map_binary_series(series: pd.Series) -> pd.Series:
    def _map(v):
        if pd.isna(v):
            return pd.NA
        s = str(v).strip()
        if s in BINARY_POSITIVE_VALUES:
            return 1
        if s in BINARY_NEGATIVE_VALUES:
            return 0
        try:
            f = float(v)
            if f in (0.0, 1.0):
                return int(f)
        except Exception:
            return pd.NA
        return pd.NA
    return series.map(_map)


def map_label_series(series: pd.Series) -> pd.Series:
    def _map(v):
        if pd.isna(v):
            return pd.NA
        s = str(v).strip()
        if s in LABEL_POSITIVE_VALUES:
            return 1
        if s in LABEL_NEGATIVE_VALUES:
            return 0
        try:
            f = float(v)
            if f in (0.0, 1.0):
                return int(f)
        except Exception:
            return pd.NA
        return pd.NA
    return series.map(_map)


def apply_ordinal_maps(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col, mapping in ORDINAL_MAPS.items():
        if col not in out.columns:
            continue
        mapped = out[col].map(mapping)
        out[col] = mapped.where(~mapped.isna(), out[col])
    return out


def normalize_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, str]]:
    out, rename_map = canonicalize_columns(df)
    out = ensure_identifier_columns(out)
    out = apply_ordinal_maps(out)
    binary_cols = [
        'menopausal_status', 'HPV_overall', 'HPV16', 'HPV18', 'HPV_other_hr',
        'iodine_negative', 'atypical_vessels', 'child_alive', RENAMED_IMAGE_ASSESSMENT_COLUMN,
    ]
    for col in binary_cols:
        if col in out.columns:
            out[col] = map_binary_series(out[col])
    for col in ['cytology_grade', 'colpo_impression', 'TZ_type', 'age', 'gravidity', 'parity']:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors='coerce')
    if LABEL_COLUMN in out.columns:
        out[LABEL_COLUMN] = map_label_series(out[LABEL_COLUMN])
    return out, rename_map


def required_columns() -> list[str]:
    req = list(REQUIRED_INTERNAL_COLUMNS)
    for col in IDENTIFIER_COLUMNS:
        if col not in req:
            req.append(col)
    return req


def missing_required_columns(df: pd.DataFrame) -> list[str]:
    return [col for col in required_columns() if col not in df.columns]


def valid_value_map() -> dict[str, set[int]]:
    return {
        LABEL_COLUMN: {0, 1},
        'menopausal_status': {0, 1},
        'HPV_overall': {0, 1},
        'HPV16': {0, 1},
        'HPV18': {0, 1},
        'HPV_other_hr': {0, 1},
        'iodine_negative': {0, 1},
        'atypical_vessels': {0, 1},
        'child_alive': {0, 1},
        RENAMED_IMAGE_ASSESSMENT_COLUMN: {0, 1},
        'cytology_grade': {0, 1, 2, 3, 4, 5},
        'colpo_impression': {0, 1, 2, 3, 4},
        'TZ_type': {1, 2, 3},
    }


# Backward-compatible aliases
RAW_REQUIRED_COLUMNS = required_columns()
VALID_VALUE_MAP = valid_value_map()
