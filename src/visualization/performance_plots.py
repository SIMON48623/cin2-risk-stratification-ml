from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from src.settings import PLOTTING_CONFIG
from src.utils import ensure_parent


def plot_internal_performance(df, output_path):
    plot_df = df.sort_values('selection_priority').reset_index(drop=True)
    metrics = ['auroc', 'auprc', 'brier_score', 'ece']
    labels = ['AUROC', 'AUPRC', 'Brier', 'ECE']
    fig, axes = plt.subplots(2, 2, figsize=tuple(PLOTTING_CONFIG['figsize_wide']), dpi=PLOTTING_CONFIG['dpi'])
    axes = axes.ravel()
    x = np.arange(len(plot_df))
    for ax, metric, label in zip(axes, metrics, labels):
        ax.bar(x, plot_df[metric])
        ax.set_xticks(x)
        ax.set_xticklabels(plot_df['model_name'], rotation=30, ha='right')
        ax.set_title(label)
        if metric in {'auroc', 'auprc'}:
            ax.set_ylim(0, 1)
        else:
            upper = max(0.2, float(plot_df[metric].max()) * 1.15)
            ax.set_ylim(0, upper)
    fig.suptitle('Internal model comparison')
    ensure_parent(output_path)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)


def plot_internal_heatmap(df, output_path):
    plot_df = df.set_index('model_name')[['auroc', 'auprc', 'brier_score', 'ece']].copy()
    display = plot_df.copy()
    display['brier_score'] = 1 - display['brier_score']
    display['ece'] = 1 - display['ece']
    fig, ax = plt.subplots(figsize=(8, max(3.5, 0.8 * len(display))), dpi=PLOTTING_CONFIG['dpi'])
    im = ax.imshow(display.values, aspect='auto')
    ax.set_xticks(np.arange(display.shape[1]))
    ax.set_xticklabels(['AUROC', 'AUPRC', '1-Brier', '1-ECE'])
    ax.set_yticks(np.arange(display.shape[0]))
    ax.set_yticklabels(display.index.tolist())
    for i in range(display.shape[0]):
        for j in range(display.shape[1]):
            ax.text(j, i, f'{display.values[i, j]:.3f}', ha='center', va='center', fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_title('Internal model comparison heatmap')
    ensure_parent(output_path)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
