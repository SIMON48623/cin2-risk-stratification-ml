from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RANDOM_STATE = 42
LABEL_COLUMN = "pathology_group"
RAW_IMAGE_ASSESSMENT_COLUMN = "pathology_fig"
RENAMED_IMAGE_ASSESSMENT_COLUMN = "clinician_image_assessment"
