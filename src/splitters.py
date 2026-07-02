from sklearn.model_selection import StratifiedKFold
from src.settings import MODELS_CONFIG

def make_stratified_cv():
    c = MODELS_CONFIG['cv']
    return StratifiedKFold(n_splits=c['n_splits'], shuffle=c['shuffle'], random_state=c['random_state'])
