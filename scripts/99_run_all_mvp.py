from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logging_utils import get_logger

logger = get_logger(__name__)

SCRIPTS = ['00_audit_raw_data.py','01_build_analysis_dataset.py','02_describe_cohort.py','03_run_oof_logistic.py','05_run_oof_xgboost.py','06_run_oof_lightgbm.py','09_compare_internal_models.py','10_calibrate_best_models.py','11_decision_curve_internal.py','12_threshold_report_internal.py','13_external_validate.py','14_sensitivity_add_clinician_score.py','15_sensitivity_feature_exclusion.py','16_subgroup_analysis.py','17_model_explainability.py','18_export_tables.py','19_export_figures.py','20_build_streamlit_app.py']

def main() -> None:
    for script in SCRIPTS:
        logger.info('Running %s', script)
        subprocess.run([sys.executable, str(ROOT / 'scripts' / script)], check=True)
    logger.info('MVP pipeline finished.')

if __name__ == '__main__':
    main()
