import matplotlib.pyplot as plt
from src.settings import PLOTTING_CONFIG
from src.utils import ensure_parent


def plot_decision_curve(df, output_path, title):
    fig, ax = plt.subplots(figsize=tuple(PLOTTING_CONFIG['figsize_wide']), dpi=PLOTTING_CONFIG['dpi'])
    for model_name, sub in df.groupby('model'):
        ax.plot(sub['threshold'], sub['net_benefit'], label=model_name)
    ax.set_xlabel('Threshold probability'); ax.set_ylabel('Net benefit'); ax.set_title(title); ax.legend()
    ensure_parent(output_path); fig.savefig(output_path, bbox_inches='tight'); plt.close(fig)
