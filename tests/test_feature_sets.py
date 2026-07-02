from src.feature_sets import PRIMARY_FEATURES, EXTENDED_FEATURES, FORBIDDEN_COLUMNS, LOW_PREVALENCE_EXCLUDE

def test_primary_feature_count():
    assert len(PRIMARY_FEATURES) == 12

def test_extended_contains_clinician_assessment():
    assert "clinician_image_assessment" in EXTENDED_FEATURES

def test_forbidden_contains_old_name():
    assert "pathology_fig" in FORBIDDEN_COLUMNS

def test_low_prevalence_default_excludes():
    assert set(LOW_PREVALENCE_EXCLUDE) == {"HPV_other_hr", "atypical_vessels"}
