from sklearn.linear_model import LogisticRegression
from src.settings import MODELS_CONFIG

def create_model(random_state=42):
    c=MODELS_CONFIG["logistic"]; return LogisticRegression(C=c["C"], max_iter=c["max_iter"], class_weight=c["class_weight"], solver="lbfgs", random_state=random_state)
