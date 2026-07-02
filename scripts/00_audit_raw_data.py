from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_checks import build_audit_payload, data_audit_summary, invalid_value_report, low_prevalence_report, missingness_report, validate_required_columns, value_distribution_report
from src.data_io import read_external_raw_dataset, read_raw_dataset
from src.logging_utils import get_logger
from src.utils import safe_to_csv, safe_to_json

logger = get_logger(__name__)


def audit_one(df, dataset_name: str) -> None:
    missing_columns = validate_required_columns(df)
    if missing_columns:
        raise ValueError(f'{dataset_name} is missing required columns: {missing_columns}')
    summary_df = data_audit_summary(df, dataset_name=dataset_name)
    missing_df = missingness_report(df)
    value_df = value_distribution_report(df)
    invalid_df = invalid_value_report(df)
    low_prev_df = low_prevalence_report(df)
    safe_to_csv(summary_df, ROOT / f'results/audit/{dataset_name}_audit_summary.csv')
    safe_to_json(build_audit_payload(df, dataset_name=dataset_name), ROOT / f'results/audit/{dataset_name}_audit_payload.json')
    safe_to_csv(invalid_df, ROOT / f'results/audit/{dataset_name}_invalid_value_report.csv')
    safe_to_csv(low_prev_df, ROOT / f'results/audit/{dataset_name}_low_prevalence_flags.csv')
    safe_to_csv(missing_df, ROOT / f'data/metadata/{dataset_name}_missingness_report.csv')
    safe_to_csv(value_df, ROOT / f'data/metadata/{dataset_name}_value_distribution_report.csv')
    logger.info('Audit finished for %s. n=%s', dataset_name, len(df))
    return summary_df


def main() -> None:
    train_df = read_raw_dataset()
    train_summary = audit_one(train_df, 'train')
    all_summary = [train_summary]
    try:
        ext_df = read_external_raw_dataset()
        ext_summary = audit_one(ext_df, 'external')
        all_summary.append(ext_summary)
    except FileNotFoundError:
        logger.info('External dataset not found; external audit skipped.')
    safe_to_csv(train_summary, ROOT / 'results/audit/raw_data_audit.csv')
    safe_to_json(build_audit_payload(train_df, dataset_name='train'), ROOT / 'results/audit/raw_data_audit.json')
    safe_to_csv(train_summary, ROOT / 'data/metadata/data_audit_summary.csv')
    safe_to_csv(__import__('pandas').concat(all_summary, ignore_index=True), ROOT / 'results/audit/all_dataset_audit_summary.csv')


if __name__ == '__main__':
    main()
