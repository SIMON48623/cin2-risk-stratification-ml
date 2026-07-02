import pandas as pd
from src.metrics import binary_metrics

def summarize_oof(oof_df: pd.DataFrame, analysis_name: str) -> pd.DataFrame:
    return pd.DataFrame([{'analysis_name': analysis_name, **binary_metrics(oof_df['y_true'], oof_df['y_pred_proba'])}])
