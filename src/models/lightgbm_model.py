from sklearn.ensemble import HistGradientBoostingClassifier
from src.settings import MODELS_CONFIG

def create_model(random_state=42):
    c=MODELS_CONFIG['lightgbm']
    try:
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=c['n_estimators'], learning_rate=c['learning_rate'], num_leaves=c['num_leaves'], subsample=c['subsample'], colsample_bytree=c['colsample_bytree'], random_state=random_state, n_jobs=1, verbose=-1)
    except Exception:
        return HistGradientBoostingClassifier(learning_rate=c['learning_rate'], max_iter=c['n_estimators'], random_state=random_state)
