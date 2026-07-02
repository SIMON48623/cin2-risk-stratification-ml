from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_io import read_analysis_dataset
from src.logging_utils import get_logger
from src.utils import safe_to_csv

logger = get_logger(__name__)


def describe_one(df: pd.DataFrame, dataset_name: str) -> pd.DataFrame:
    rows = []
    y = df['pathology_group'].astype(int)
    for col in [c for c in df.columns if c not in {'analysis_id', 'patient_id', 'patient_name'}]:
        if col == 'pathology_group':
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            rows.append({
                'dataset': dataset_name,
                'variable': col,
                'summary_all': f"{series.median():.2f} [{series.quantile(0.25):.2f}, {series.quantile(0.75):.2f}]",
                'summary_non_cin2p': f"{series[y == 0].median():.2f} [{series[y == 0].quantile(0.25):.2f}, {series[y == 0].quantile(0.75):.2f}]",
                'summary_cin2p': f"{series[y == 1].median():.2f} [{series[y == 1].quantile(0.25):.2f}, {series[y == 1].quantile(0.75):.2f}]",
            })
        else:
            vc = series.value_counts(dropna=False)
            rows.append({
                'dataset': dataset_name,
                'variable': col,
                'summary_all': '; '.join([f"{k}:{v}" for k, v in vc.items()]),
                'summary_non_cin2p': '',
                'summary_cin2p': '',
            })
    return pd.DataFrame(rows)


def main() -> None:
    table_frames = []
    train_df = read_analysis_dataset('primary', dataset_role='train')
    table_frames.append(describe_one(train_df, 'development'))
    try:
        ext_df = read_analysis_dataset('primary', dataset_role='external')
        table_frames.append(describe_one(ext_df, 'external_validation'))
    except FileNotFoundError:
        logger.info('No processed external dataset found for cohort description.')
    baseline_df = pd.concat(table_frames, ignore_index=True)
    safe_to_csv(baseline_df, ROOT / 'results/tables/table_2_baseline_characteristics.csv')
    logger.info('Baseline cohort table exported.')


if __name__ == '__main__':
    main()
