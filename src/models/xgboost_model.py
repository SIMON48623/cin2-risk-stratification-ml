from sklearn.ensemble import HistGradientBoostingClassifier
from src.settings import MODELS_CONFIG

def create_model(random_state=42):
    c=MODELS_CONFIG['xgboost']
    try:
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=c['n_estimators'], learning_rate=c['learning_rate'], max_depth=c['max_depth'], subsample=c['subsample'], colsample_bytree=c['colsample_bytree'], reg_lambda=c['reg_lambda'], random_state=random_state, eval_metric='logloss', n_jobs=1)
    except Exception:
        return HistGradientBoostingClassifier(learning_rate=c['learning_rate'], max_depth=c['max_depth'], max_iter=c['n_estimators'], random_state=random_state)
