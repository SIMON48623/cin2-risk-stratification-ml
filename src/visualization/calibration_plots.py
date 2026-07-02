import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
from src.settings import PLOTTING_CONFIG
from src.utils import ensure_parent


def plot_calibration_curves(predictions, prob_col, output_path, title):
    fig, ax = plt.subplots(figsize=tuple(PLOTTING_CONFIG['figsize_square']), dpi=PLOTTING_CONFIG['dpi'])
    for name, df in predictions.items():
        frac, pred = calibration_curve(df['y_true'], df[prob_col], n_bins=10, strategy='uniform')
        ax.plot(pred, frac, marker='o', label=name)
    ax.plot([0,1], [0,1], linestyle='--')
    ax.set_xlabel('Predicted probability'); ax.set_ylabel('Observed event rate'); ax.set_title(title); ax.legend()
    ensure_parent(output_path); fig.savefig(output_path, bbox_inches='tight'); plt.close(fig)
