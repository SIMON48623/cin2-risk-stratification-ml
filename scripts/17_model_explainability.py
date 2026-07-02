from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explain.case_explanations import make_case_summary
from src.explain.coeff_lr import fit_logistic_case_contribution, fit_logistic_for_interpretation
from src.explain.shap_tree import compute_tree_importance, export_tree_shap_bundle
from src.logging_utils import get_logger
from src.utils import safe_to_csv, safe_to_json
from src.visualization.explainability_plots import plot_case_contribution, plot_feature_importance

logger = get_logger(__name__)


def main() -> None:
    ranking_path = ROOT / 'results/internal_metrics/champion_model_summary.json'
    if ranking_path.exists():
        selected_model = json.loads(ranking_path.read_text(encoding='utf-8'))['selected_model']
    else:
        selected_model = pd.read_csv(ROOT / 'results/internal_metrics/model_rank_internal.csv').iloc[0]['model_name']
    explain_meta = {'selected_model': selected_model}

    coeff_df = fit_logistic_for_interpretation()
    safe_to_csv(coeff_df, ROOT / 'results/explainability/logistic_coefficients.csv')
    safe_to_csv(coeff_df[['feature', 'odds_ratio']], ROOT / 'results/explainability/logistic_odds_ratios.csv')

    if selected_model in {'xgboost', 'lightgbm', 'random_forest'}:
        tree_df = compute_tree_importance(selected_model)
        safe_to_csv(tree_df, ROOT / 'results/explainability/shap_importance.csv')
        bundle_paths = export_tree_shap_bundle(selected_model, ROOT / 'results/explainability')
        plot_feature_importance(tree_df, 'importance_mean', str(ROOT / 'results/figures/figure_4_model_interpretability.png'), 'Champion model SHAP importance')
        explain_meta.update({'explanation_mode': 'tree_shap', **bundle_paths})
    else:
        case_df = fit_logistic_case_contribution()
        safe_to_csv(case_df, ROOT / 'results/explainability/case_explanations_linear.csv')
        plot_feature_importance(coeff_df.assign(abs_coef=lambda x: x['coefficient'].abs()), 'abs_coef', str(ROOT / 'results/figures/figure_4_model_interpretability.png'), 'Champion model coefficient magnitude')
        plot_case_contribution(case_df, str(ROOT / 'results/explainability/linear_case_contribution.png'))
        explain_meta.update({'explanation_mode': 'logistic_coefficients', 'case_plot': str(ROOT / 'results/explainability/linear_case_contribution.png')})

    pred_path = ROOT / 'results/calibrated_predictions' / f'calibrated_{selected_model}.csv'
    if pred_path.exists():
        pred_df = pd.read_csv(pred_path)
    else:
        pred_df = pd.read_csv(ROOT / 'results/oof_predictions' / f'oof_{selected_model}.csv')
    prob_col = 'y_pred_proba_used' if 'y_pred_proba_used' in pred_df.columns else 'y_pred_proba'
    safe_to_csv(make_case_summary(pred_df, prob_col=prob_col), ROOT / 'results/explainability/case_explanations.csv')
    safe_to_json(explain_meta, ROOT / 'results/explainability/explainability_manifest.json')
    logger.info('Explainability outputs finished. selected_model=%s', selected_model)


if __name__ == '__main__':
    main()
