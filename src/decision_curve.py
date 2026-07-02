import numpy as np
import pandas as pd

def net_benefit(y_true, y_prob, threshold):
    y_true=np.asarray(y_true).astype(int); y_pred=(np.asarray(y_prob)>=threshold).astype(int)
    tp=((y_true==1)&(y_pred==1)).sum(); fp=((y_true==0)&(y_pred==1)).sum(); n=len(y_true)
    return (tp/n) - (fp/n)*(threshold/(1-threshold))

def decision_curve_table(y_true, y_prob, model_name, thresholds=None):
    y_true=np.asarray(y_true).astype(int)
    thresholds = thresholds if thresholds is not None else np.arange(0.05,0.96,0.01)
    prev = y_true.mean(); rows=[]
    for t in thresholds:
        rows.append({'threshold':float(t),'model':model_name,'net_benefit':float(net_benefit(y_true,y_prob,t))})
        rows.append({'threshold':float(t),'model':'treat_all','net_benefit':float(prev-(1-prev)*(t/(1-t)))})
        rows.append({'threshold':float(t),'model':'treat_none','net_benefit':0.0})
    return pd.DataFrame(rows)
