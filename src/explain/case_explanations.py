import pandas as pd


def make_case_summary(df: pd.DataFrame, prob_col='y_pred_proba') -> pd.DataFrame:
    high = df.sort_values(prob_col, ascending=False).head(3).copy(); high['case_type'] = 'highest_risk'
    low = df.sort_values(prob_col, ascending=True).head(3).copy(); low['case_type'] = 'lowest_risk'
    return pd.concat([high, low], ignore_index=True)
