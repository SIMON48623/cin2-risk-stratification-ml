from pathlib import Path
import yaml
from src.constants import PROJECT_ROOT


def load_yaml(path):
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


PATHS = load_yaml('configs/paths.yaml')
DATASET_SCHEMA_CONFIG = load_yaml('configs/dataset_schema.yaml')
FEATURES_CONFIG = load_yaml('configs/features.yaml')
MODELS_CONFIG = load_yaml('configs/models.yaml')
ANALYSIS_PLAN = load_yaml('configs/analysis_plan.yaml')
PREPROCESSING_CONFIG = load_yaml('configs/preprocessing.yaml')
THRESHOLDS_CONFIG = load_yaml('configs/thresholds.yaml')
PLOTTING_CONFIG = load_yaml('configs/plotting.yaml')
LOGGING_CONFIG = load_yaml('configs/logging.yaml')
