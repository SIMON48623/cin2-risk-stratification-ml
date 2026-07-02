from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from src.constants import PROJECT_ROOT
from src.logging_utils import get_logger
from src.schema import normalize_dataframe
from src.settings import PATHS
from src.utils import ensure_parent

logger = get_logger(__name__)


def resolve_path(path_key_or_path):
    if isinstance(path_key_or_path, Path):
        return path_key_or_path
    if path_key_or_path in PATHS:
        return PROJECT_ROOT / PATHS[path_key_or_path]
    return PROJECT_ROOT / path_key_or_path


def _dataset_path(role='train') -> Path:
    env_key = 'TRAIN_DATA_PATH' if role == 'train' else 'EXTERNAL_DATA_PATH'
    if os.getenv(env_key):
        return Path(os.environ[env_key]).expanduser().resolve()
    key = 'train_raw_data' if role == 'train' else 'external_raw_data'
    if key in PATHS:
        return resolve_path(key)
    fallback = 'raw_data' if role == 'train' else 'external_data'
    return resolve_path(fallback)


def _read_table(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f'Dataset not found: {path}')
    logger.info('Reading dataset from %s', path)
    suffix = path.suffix.lower()
    if suffix in {'.xlsx', '.xls'}:
        return pd.read_excel(path)
    if suffix == '.csv':
        return pd.read_csv(path)
    if suffix == '.parquet':
        return pd.read_parquet(path)
    raise ValueError(f'Unsupported dataset format: {path.suffix}. Use CSV, Excel, or Parquet.')


def read_raw_dataset(path=None, normalize=True):
    path = Path(path) if path else _dataset_path('train')
    df = _read_table(path)
    if normalize:
        df, _ = normalize_dataframe(df)
    return df


def read_external_raw_dataset(path=None, normalize=True):
    path = Path(path) if path else _dataset_path('external')
    df = _read_table(path)
    if normalize:
        df, _ = normalize_dataframe(df)
    return df


def read_analysis_dataset(kind='primary', dataset_role='train'):
    if dataset_role == 'train':
        key = 'processed_primary_csv' if kind == 'primary' else 'processed_extended_csv'
    else:
        key = 'processed_external_primary_csv' if kind == 'primary' else 'processed_external_extended_csv'
    path = resolve_path(key)
    if not path.exists():
        raise FileNotFoundError(f'Processed dataset not found: {path}')
    return pd.read_csv(path)


def save_dataframe(df, path, index=False):
    path = ensure_parent(resolve_path(path) if isinstance(path, str) else path)
    if path.suffix.lower() == '.parquet':
        try:
            df.to_parquet(path, index=index)
        except Exception:
            df.to_csv(path.with_suffix('.csv'), index=index, encoding='utf-8-sig')
    else:
        df.to_csv(path, index=index, encoding='utf-8-sig')
