import numpy as np
from src.decision_curve import decision_curve_table

def test_decision_curve_table_has_rows():
    y=np.array([0,1,0,1,1]); p=np.array([0.2,0.8,0.4,0.7,0.9]); df=decision_curve_table(y,p,"test_model"); assert not df.empty
