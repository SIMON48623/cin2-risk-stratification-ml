import math
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, confusion_matrix, roc_auc_score

def expected_calibration_error(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0,1,n_bins+1)
    ids = np.digitize(y_prob, bins)-1
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        mask = ids == i
        if not mask.any():
            continue
        ece += (mask.sum()/n) * abs(y_true[mask].mean() - y_prob[mask].mean())
    return float(ece)

def calibration_curve_table(y_true, y_prob, n_bins=10):
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    bins = np.linspace(0,1,n_bins+1)
    rows=[]
    for i in range(n_bins):
        left,right=bins[i],bins[i+1]
        mask = (y_prob >= left) & ((y_prob <= right) if i == n_bins-1 else (y_prob < right))
        if not mask.any():
            rows.append({'bin':i+1,'bin_left':left,'bin_right':right,'n':0,'mean_pred':np.nan,'event_rate':np.nan})
        else:
            rows.append({'bin':i+1,'bin_left':left,'bin_right':right,'n':int(mask.sum()),'mean_pred':float(y_prob[mask].mean()),'event_rate':float(y_true[mask].mean())})
    return pd.DataFrame(rows)

def threshold_confusion_metrics(y_true, y_prob, threshold):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0,1]).ravel()
    sens = tp / max(tp+fn, 1)
    spec = tn / max(tn+fp, 1)
    ppv = tp / max(tp+fp, 1)
    npv = tn / max(tn+fn, 1)
    acc = (tp+tn) / max(len(y_true), 1)
    youden = sens + spec - 1
    return {'threshold':float(threshold), 'tp':int(tp),'fp':int(fp),'tn':int(tn),'fn':int(fn),'sensitivity':float(sens),'specificity':float(spec),'ppv':float(ppv),'npv':float(npv),'accuracy':float(acc),'youden':float(youden)}

def binary_metrics(y_true, y_prob, threshold=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    out={}
    try: out['auroc']=float(roc_auc_score(y_true, y_prob))
    except Exception: out['auroc']=math.nan
    try: out['auprc']=float(average_precision_score(y_true, y_prob))
    except Exception: out['auprc']=math.nan
    out['brier_score']=float(brier_score_loss(y_true, y_prob))
    out['ece']=float(expected_calibration_error(y_true, y_prob))
    out.update(threshold_confusion_metrics(y_true, y_prob, threshold))
    return out
