from src.models.elastic_net import create_model as create_elastic_net
from src.models.lightgbm_model import create_model as create_lightgbm
from src.models.logistic import create_model as create_logistic
from src.models.random_forest_model import create_model as create_random_forest
from src.models.tabular_nn import create_model as create_tabular_nn
from src.models.xgboost_model import create_model as create_xgboost

def build_estimator(model_name, random_state=42):
    mapping = {
        'logistic': create_logistic,
        'elastic_net': create_elastic_net,
        'xgboost': create_xgboost,
        'lightgbm': create_lightgbm,
        'random_forest': create_random_forest,
        'tabular_nn': create_tabular_nn,
    }
    return mapping[model_name](random_state=random_state)
