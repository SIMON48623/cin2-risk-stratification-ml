from src.settings import FEATURES_CONFIG

PRIMARY_FEATURES = FEATURES_CONFIG['primary_features']
EXTENDED_FEATURES = FEATURES_CONFIG['extended_features']
FORBIDDEN_COLUMNS = FEATURES_CONFIG.get('forbidden_columns', ['patient_id', 'patient_name', 'pathology_group', 'pathology_fig'])
LOW_PREVALENCE_EXCLUDE = FEATURES_CONFIG.get('low_prevalence_exclude', ['HPV_other_hr', 'atypical_vessels'])
CONTINUOUS_FEATURES = FEATURES_CONFIG.get('continuous_features', ['age', 'gravidity', 'parity'])
LABEL_COLUMN = FEATURES_CONFIG.get('label', 'pathology_group')
