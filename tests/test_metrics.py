import numpy as np
from src.metrics import binary_metrics, expected_calibration_error

def test_binary_metrics_keys():
    y=np.array([0,0,1,1]); p=np.array([0.1,0.4,0.7,0.9]); out=binary_metrics(y,p); assert "auroc" in out and out["auroc"] > 0.5

def test_ece_nonnegative():
    y=np.array([0,1,0,1]); p=np.array([0.2,0.8,0.3,0.7]); assert expected_calibration_error(y,p) >= 0
