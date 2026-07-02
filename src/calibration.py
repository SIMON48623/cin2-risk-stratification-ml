from dataclasses import dataclass
import joblib
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from src.metrics import binary_metrics
from src.utils import clip_proba

@dataclass
class ProbabilityCalibrator:
    method: str
    model: object
    def predict(self, prob):
        prob = clip_proba(np.asarray(prob).reshape(-1))
        if self.method == 'sigmoid':
            logits = np.log(prob/(1-prob)).reshape(-1,1)
            return clip_proba(self.model.predict_proba(logits)[:,1])
        return clip_proba(np.asarray(self.model.predict(prob)))

def fit_probability_calibrator(y_true, prob, method):
    prob = clip_proba(np.asarray(prob).reshape(-1))
    y_true = np.asarray(y_true).astype(int)
    if method == 'sigmoid':
        logits = np.log(prob/(1-prob)).reshape(-1,1)
        model = LogisticRegression(max_iter=2000, solver='lbfgs')
        model.fit(logits, y_true)
        return ProbabilityCalibrator(method='sigmoid', model=model)
    model = IsotonicRegression(out_of_bounds='clip', y_min=0.0, y_max=1.0)
    model.fit(prob, y_true)
    return ProbabilityCalibrator(method='isotonic', model=model)

def calibrate_prediction_frame(df, prob_col='y_pred_proba', methods=('sigmoid','isotonic')):
    y_true = df['y_true'].to_numpy()
    raw = df[prob_col].to_numpy()
    rows=[{'method':'raw', **binary_metrics(y_true, raw)}]
    outputs={'raw': df.copy()}
    calibrators={}
    for method in methods:
        calibrator = fit_probability_calibrator(y_true, raw, method)
        cal = calibrator.predict(raw)
        out_df = df.copy(); out_df['y_pred_proba_calibrated']=cal
        rows.append({'method':method, **binary_metrics(y_true, cal)})
        outputs[method]=out_df; calibrators[method]=calibrator
    return pd.DataFrame(rows), outputs, calibrators
