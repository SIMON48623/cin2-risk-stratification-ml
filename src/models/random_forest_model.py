from sklearn.ensemble import RandomForestClassifier
from src.settings import MODELS_CONFIG

def create_model(random_state=42):
    c=MODELS_CONFIG["random_forest"]; return RandomForestClassifier(n_estimators=c["n_estimators"], max_depth=c["max_depth"], min_samples_leaf=c["min_samples_leaf"], class_weight=c["class_weight"], random_state=random_state, n_jobs=1)
