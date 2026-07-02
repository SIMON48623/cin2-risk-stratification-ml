import pandas as pd


def merge_importance_sources(coeff_df=None, tree_df=None):
    frames=[]
    if coeff_df is not None and not coeff_df.empty:
        tmp=coeff_df.copy(); tmp['source']='logistic'; frames.append(tmp)
    if tree_df is not None and not tree_df.empty:
        tmp=tree_df.copy(); tmp['source']='tree'; frames.append(tmp)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
