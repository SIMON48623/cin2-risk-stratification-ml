import numpy as np
from src.thresholds import choose_operating_points

def test_choose_operating_points():
    y=np.array([0,0,1,1,1,0]); p=np.array([0.1,0.2,0.7,0.8,0.6,0.3]); cand, op = choose_operating_points(y,p); assert not cand.empty and set(op["rule"]) == {"high_sensitivity", "balanced"}
