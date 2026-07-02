import matplotlib.pyplot as plt
from src.settings import PLOTTING_CONFIG
from src.utils import ensure_parent


def plot_cohort_flow(summary_df, output_path):
    fig, ax = plt.subplots(figsize=(8,5), dpi=PLOTTING_CONFIG['dpi'])
    ax.axis('off')
    text = '\n'.join([f"{row['metric']}: {row['value']}" for _, row in summary_df.iterrows()])
    ax.text(0.5, 0.5, text, ha='center', va='center', fontsize=12, bbox=dict(boxstyle='round,pad=0.8', edgecolor='black', facecolor='white'))
    ensure_parent(output_path)
    fig.savefig(output_path, bbox_inches='tight')
    plt.close(fig)
