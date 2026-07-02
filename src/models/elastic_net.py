from sklearn.linear_model import LogisticRegression
from src.settings import MODELS_CONFIG

def create_model(random_state=42):
    c=MODELS_CONFIG["elastic_net"]; return LogisticRegression(penalty="elasticnet", C=c["C"], l1_ratio=c["l1_ratio"], max_iter=c["max_iter"], class_weight=c["class_weight"], solver="saga", random_state=random_state)
