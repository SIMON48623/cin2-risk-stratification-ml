from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import read_external_raw_dataset, read_raw_dataset, save_dataframe
from src.feature_sets import EXTENDED_FEATURES, PRIMARY_FEATURES
from src.logging_utils import get_logger
from src.schema import LABEL_COLUMN, RENAMED_IMAGE_ASSESSMENT_COLUMN
from src.utils import safe_to_csv

logger = get_logger(__name__)


def build_dataset(raw_df: pd.DataFrame, dataset_role: str):
    df = raw_df.copy()
    exclusion_rows = []
    for col in ['age', 'gravidity', 'parity']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    if 'age' in df.columns:
        df.loc[(df['age'] < 15) | (df['age'] > 100), 'age'] = pd.NA
    if 'gravidity' in df.columns:
        df.loc[(df['gravidity'] < 0) | (df['gravidity'] > 20), 'gravidity'] = pd.NA
    if 'parity' in df.columns:
        df.loc[(df['parity'] < 0) | (df['parity'] > 20), 'parity'] = pd.NA
    before = len(df)
    invalid_mask = ~df[LABEL_COLUMN].isin([0, 1])
    if invalid_mask.any():
        exclusion_rows.append({'dataset': dataset_role, 'rule': 'invalid_label', 'n_excluded': int(invalid_mask.sum())})
    df = df.loc[~invalid_mask].copy()
    df[LABEL_COLUMN] = df[LABEL_COLUMN].astype(int)
    df['analysis_id'] = range(1, len(df) + 1)
    if RENAMED_IMAGE_ASSESSMENT_COLUMN not in df.columns:
        df[RENAMED_IMAGE_ASSESSMENT_COLUMN] = pd.NA

    # Do not carry patient-level identifiers into processed/public outputs.
    keep_base = ['analysis_id']
    optional_extra = [c for c in ['HPV_other_hr', 'atypical_vessels', RENAMED_IMAGE_ASSESSMENT_COLUMN, LABEL_COLUMN] if c in df.columns]
    primary_df = df[keep_base + PRIMARY_FEATURES + [c for c in optional_extra if c not in PRIMARY_FEATURES]].copy()
    extended_df = df[keep_base + EXTENDED_FEATURES + [c for c in optional_extra if c not in EXTENDED_FEATURES]].copy()

    if dataset_role == 'train':
        save_dataframe(primary_df, 'data/processed/analysis_dataset_primary.csv')
        save_dataframe(primary_df, 'data/processed/analysis_dataset_primary.parquet')
        save_dataframe(extended_df, 'data/processed/analysis_dataset_extended.csv')
        save_dataframe(extended_df, 'data/processed/analysis_dataset_extended.parquet')
        save_dataframe(primary_df, 'results/processed_data/analysis_dataset_primary.csv')
        save_dataframe(extended_df, 'results/processed_data/analysis_dataset_extended.csv')
    else:
        save_dataframe(primary_df, 'data/processed/external_dataset_primary.csv')
        save_dataframe(primary_df, 'data/processed/external_dataset_primary.parquet')
        save_dataframe(extended_df, 'data/processed/external_dataset_extended.csv')
        save_dataframe(extended_df, 'data/processed/external_dataset_extended.parquet')
        save_dataframe(primary_df, 'results/external_validation/external_dataset_primary.csv')
        save_dataframe(extended_df, 'results/external_validation/external_dataset_extended.csv')

    build_log = pd.DataFrame([
        {'dataset': dataset_role, 'metric': 'n_raw_rows', 'value': before},
        {'dataset': dataset_role, 'metric': 'n_final_rows', 'value': len(df)},
        {'dataset': dataset_role, 'metric': 'n_excluded_invalid_label', 'value': int(invalid_mask.sum())},
    ])
    safe_to_csv(build_log, ROOT / f'results/processed_data/{dataset_role}_dataset_build_log.csv')
    return primary_df, extended_df, exclusion_rows, build_log


def main() -> None:
    train_df = read_raw_dataset().copy()
    all_exclusion_rows = []
    all_logs = []
    _, _, exclusion_rows, build_log = build_dataset(train_df, 'train')
    all_exclusion_rows.extend(exclusion_rows)
    all_logs.append(build_log)
    try:
        ext_df = read_external_raw_dataset().copy()
        _, _, exclusion_rows, build_log = build_dataset(ext_df, 'external')
        all_exclusion_rows.extend(exclusion_rows)
        all_logs.append(build_log)
    except FileNotFoundError:
        logger.info('External dataset not found; external processed datasets not built.')
    if all_exclusion_rows:
        safe_to_csv(pd.DataFrame(all_exclusion_rows), ROOT / 'data/metadata/exclusion_log.csv')
    safe_to_csv(pd.concat(all_logs, ignore_index=True), ROOT / 'results/processed_data/dataset_build_log.csv')
    logger.info('Built analysis datasets for available roles.')


if __name__ == '__main__':
    main()
