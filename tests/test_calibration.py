import numpy as np
from src.calibration import fit_probability_calibrator

def test_sigmoid_calibrator_predicts_probability():
    y=np.array([0,0,1,1,0,1]); p=np.array([0.1,0.2,0.7,0.8,0.3,0.9]); calib=fit_probability_calibrator(y,p,"sigmoid"); out=calib.predict(p); assert out.min() >= 0 and out.max() <= 1
