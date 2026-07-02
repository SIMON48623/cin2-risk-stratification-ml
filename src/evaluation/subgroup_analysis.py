import numpy as np
import pandas as pd
from src.metrics import binary_metrics


def add_age_group(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out['age_group'] = pd.cut(out['age'], bins=[-np.inf, 34, 49, np.inf], labels=['<35', '35-49', '>=50'])
    return out


def subgroup_metrics(df: pd.DataFrame, group_col: str, prob_col: str = 'y_pred_proba_used') -> pd.DataFrame:
    rows = []
    for value, sub in df.groupby(group_col, dropna=False):
        if sub['y_true'].nunique() < 2:
            continue
        rows.append({'subgroup_variable': group_col, 'subgroup_value': value, 'n': int(len(sub)), 'positive_rate': float(sub['y_true'].mean()), **binary_metrics(sub['y_true'].to_numpy(), sub[prob_col].to_numpy())})
    return pd.DataFrame(rows)
