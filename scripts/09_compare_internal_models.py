from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.logging_utils import get_logger
from src.metrics import binary_metrics
from src.statistics_compare import build_internal_ranking, champion_summary
from src.utils import safe_to_csv, safe_to_json
from src.visualization.performance_plots import plot_internal_heatmap, plot_internal_performance

logger = get_logger(__name__)


def main() -> None:
    rows = []
    for path in sorted((ROOT / 'results/oof_predictions').glob('oof_*.csv')):
        df = pd.read_csv(path)
        model_name = path.stem.replace('oof_', '')
        rows.append({'model_name': model_name, **binary_metrics(df['y_true'], df['y_pred_proba'])})
    if not rows:
        raise FileNotFoundError('No OOF prediction files found. Run model scripts first.')
    metrics_df = pd.DataFrame(rows).sort_values('model_name')
    ranking_df = build_internal_ranking(metrics_df)
    summary = champion_summary(ranking_df)
    safe_to_csv(metrics_df, ROOT / 'results/internal_metrics/model_performance_internal.csv')
    safe_to_csv(ranking_df, ROOT / 'results/internal_metrics/model_rank_internal.csv')
    safe_to_csv(metrics_df, ROOT / 'results/internal_metrics/pairwise_model_comparison.csv')
    safe_to_json(summary, ROOT / 'results/internal_metrics/champion_model_summary.json')
    (ROOT / 'results/internal_metrics/champion_model_summary.md').write_text(
        '# Champion model\n\n'
        f"Selected model: **{summary['selected_model']}**\n\n"
        f"{summary['selection_note']}\n",
        encoding='utf-8',
    )
    plot_internal_performance(ranking_df, str(ROOT / 'results/figures/figure_model_comparison_dashboard.png'))
    plot_internal_heatmap(ranking_df, str(ROOT / 'results/figures/figure_model_comparison_heatmap.png'))
    logger.info('Internal comparison exported. Champion=%s', summary['selected_model'])


if __name__ == '__main__':
    main()
