from __future__ import annotations

import matplotlib.pyplot as plt

from src.settings import PLOTTING_CONFIG
from src.utils import ensure_parent


def plot_feature_importance(df, value_col, output_path, title):
    plot_df = df.sort_values(value_col, ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=tuple(PLOTTING_CONFIG['figsize_wide']), dpi=PLOTTING_CONFIG['dpi'])
    ax.barh(plot_df['feature'], plot_df[value_col])
    ax.set_title(title)
    ax.set_xlabel(value_col)
    ensure_parent(output_path)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)


def plot_case_contribution(df, output_path, title='Representative case contribution'):
    plot_df = df.sort_values('contribution', ascending=True).tail(12)
    fig, ax = plt.subplots(figsize=tuple(PLOTTING_CONFIG['figsize_wide']), dpi=PLOTTING_CONFIG['dpi'])
    ax.barh(plot_df['feature'], plot_df['contribution'])
    ax.set_title(title)
    ax.set_xlabel('Contribution toward higher predicted risk')
    ensure_parent(output_path)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
