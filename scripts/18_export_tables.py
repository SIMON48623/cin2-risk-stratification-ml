from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exporters.tables import export_table_bundle
from src.logging_utils import get_logger

logger = get_logger(__name__)

def main() -> None:
    mapping = {
        str(ROOT / 'data/metadata/variable_dictionary_master.csv'): str(ROOT / 'results/tables/table_1_variable_dictionary.csv'),
        str(ROOT / 'results/tables/table_2_baseline_characteristics.csv'): str(ROOT / 'results/tables/table_2_baseline_characteristics.csv'),
        str(ROOT / 'results/internal_metrics/model_performance_internal.csv'): str(ROOT / 'results/tables/table_3_internal_oof_model_performance.csv'),
        str(ROOT / 'results/thresholds/threshold_operating_points.csv'): str(ROOT / 'results/tables/table_4_threshold_operating_characteristics.csv'),
        str(ROOT / 'results/sensitivity/sensitivity_add_clinician_score.csv'): str(ROOT / 'results/tables/table_5_sensitivity_analyses.csv'),
        str(ROOT / 'results/external_validation/model_performance_external.csv'): str(ROOT / 'results/tables/table_6_external_validation_performance.csv'),
    }
    export_table_bundle(mapping)
    logger.info('Table export finished.')

if __name__ == '__main__':
    main()
