from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exporters.figures import export_figure_bundle
from src.logging_utils import get_logger
from src.visualization.cohort_flow import plot_cohort_flow

logger = get_logger(__name__)


def main() -> None:
    audit_summary = ROOT / 'results/audit/raw_data_audit.csv'
    if audit_summary.exists():
        plot_cohort_flow(pd.read_csv(audit_summary), str(ROOT / 'results/figures/figure_1_cohort_flow.png'))
    mapping = {
        str(ROOT / 'results/figures/figure_1_cohort_flow.png'): str(ROOT / 'results/figures/figure_1_cohort_flow.png'),
        str(ROOT / 'results/figures/figure_2_internal_calibration_curves.png'): str(ROOT / 'results/figures/figure_2_internal_calibration_curves.png'),
        str(ROOT / 'results/figures/figure_3_internal_decision_curve.png'): str(ROOT / 'results/figures/figure_3_internal_decision_curve.png'),
        str(ROOT / 'results/figures/figure_4_model_interpretability.png'): str(ROOT / 'results/figures/figure_4_model_interpretability.png'),
        str(ROOT / 'results/figures/figure_5_external_calibration.png'): str(ROOT / 'results/figures/figure_5_external_calibration.png'),
        str(ROOT / 'results/figures/figure_6_external_decision_curve.png'): str(ROOT / 'results/figures/figure_6_external_decision_curve.png'),
        str(ROOT / 'results/figures/figure_model_comparison_dashboard.png'): str(ROOT / 'results/figures/figure_model_comparison_dashboard.png'),
        str(ROOT / 'results/figures/figure_model_comparison_heatmap.png'): str(ROOT / 'results/figures/figure_model_comparison_heatmap.png'),
    }
    export_figure_bundle(mapping)
    logger.info('Figure export finished.')


if __name__ == '__main__':
    main()
