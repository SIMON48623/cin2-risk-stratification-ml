import numpy as np
import pandas as pd
from src.metrics import threshold_confusion_metrics
from src.settings import THRESHOLDS_CONFIG

def threshold_grid():
    return np.arange(THRESHOLDS_CONFIG['grid_start'], THRESHOLDS_CONFIG['grid_end'] + THRESHOLDS_CONFIG['grid_step']/2, THRESHOLDS_CONFIG['grid_step'])

def scan_thresholds(y_true, y_prob):
    return pd.DataFrame([threshold_confusion_metrics(y_true, y_prob, float(t)) for t in threshold_grid()])

def choose_operating_points(y_true, y_prob):
    cand = scan_thresholds(y_true, y_prob)
    target = THRESHOLDS_CONFIG['high_sensitivity_target']
    hs = cand[cand['sensitivity'] >= target]
    if hs.empty:
        hs_row = cand.sort_values(['sensitivity','specificity'], ascending=[False, False]).head(1)
    else:
        hs_row = hs.sort_values(['specificity','threshold'], ascending=[False, True]).head(1)
    bal = cand.sort_values(['youden','threshold'], ascending=[False, True]).head(1)
    op = pd.concat([hs_row.assign(rule='high_sensitivity'), bal.assign(rule='balanced')], ignore_index=True)
    cols = ['rule','threshold','sensitivity','specificity','ppv','npv','tp','fp','tn','fn','youden','accuracy']
    return cand, op[cols]

def apply_operating_points_to_external(y_true, y_prob, operating_df):
    rows=[]
    for _, row in operating_df.iterrows():
        rows.append({'rule':row['rule'], **threshold_confusion_metrics(y_true, y_prob, float(row['threshold']))})
    return pd.DataFrame(rows)
