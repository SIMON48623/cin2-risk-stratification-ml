import matplotlib.pyplot as plt
from src.settings import PLOTTING_CONFIG
from src.utils import ensure_parent


def plot_threshold_curves(df, output_path, title):
    fig, ax = plt.subplots(figsize=tuple(PLOTTING_CONFIG['figsize_wide']), dpi=PLOTTING_CONFIG['dpi'])
    for col in ['sensitivity','specificity','ppv','npv']:
        ax.plot(df['threshold'], df[col], label=col)
    ax.set_xlabel('Threshold'); ax.set_ylabel('Metric value'); ax.set_title(title); ax.legend()
    ensure_parent(output_path); fig.savefig(output_path, bbox_inches='tight'); plt.close(fig)
