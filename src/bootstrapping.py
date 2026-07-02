import numpy as np

def bootstrap_mean_ci(values, n_boot=1000, alpha=0.05, random_state=42):
    values=np.asarray(values, dtype=float); rng=np.random.default_rng(random_state); means=[]
    for _ in range(n_boot): means.append(rng.choice(values, size=len(values), replace=True).mean())
    means=np.sort(np.asarray(means)); return float(values.mean()), float(np.quantile(means, alpha/2)), float(np.quantile(means, 1-alpha/2))
