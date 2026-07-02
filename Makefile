audit:
	python scripts/00_audit_raw_data.py

build:
	python scripts/01_build_analysis_dataset.py

train:
	python scripts/03_run_oof_logistic.py
	python scripts/05_run_oof_xgboost.py
	python scripts/06_run_oof_lightgbm.py

all:
	python scripts/99_run_all_mvp.py
