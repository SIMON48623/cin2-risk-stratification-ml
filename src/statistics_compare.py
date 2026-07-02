from __future__ import annotations

import pandas as pd


def build_internal_ranking(metrics_df: pd.DataFrame) -> pd.DataFrame:
    df = metrics_df.copy()
    df['rank_auroc'] = df['auroc'].rank(ascending=False, method='min')
    df['rank_auprc'] = df['auprc'].rank(ascending=False, method='min')
    df['rank_brier'] = df['brier_score'].rank(ascending=True, method='min')
    df['rank_ece'] = df['ece'].rank(ascending=True, method='min')
    df['performance_score'] = (
        0.30 * df['auroc'].fillna(0)
        + 0.25 * df['auprc'].fillna(0)
        + 0.25 * (1 - df['brier_score'].clip(lower=0, upper=1).fillna(1))
        + 0.20 * (1 - df['ece'].clip(lower=0, upper=1).fillna(1))
    )
    df['composite_rank'] = df[['rank_auroc', 'rank_auprc', 'rank_brier', 'rank_ece']].mean(axis=1)
    df['selection_priority'] = (
        0.5 * df['composite_rank'].rank(ascending=True, method='min')
        + 0.5 * df['performance_score'].rank(ascending=False, method='min')
    )
    return df.sort_values(['selection_priority', 'rank_brier', 'rank_auroc'], ascending=[True, True, True]).reset_index(drop=True)


def champion_summary(ranking_df: pd.DataFrame) -> dict:
    top = ranking_df.iloc[0].to_dict()
    return {
        'selected_model': top['model_name'],
        'selection_note': 'Champion selected by combined internal discrimination, calibration quality, and deployment-friendly composite ranking.',
        'top_metrics': {
            'auroc': float(top['auroc']),
            'auprc': float(top['auprc']),
            'brier_score': float(top['brier_score']),
            'ece': float(top['ece']),
        },
    }
