from src.schema import RAW_REQUIRED_COLUMNS, VALID_VALUE_MAP

def test_required_columns_present_in_map_related_fields():
    assert "pathology_group" in RAW_REQUIRED_COLUMNS
    assert "pathology_group" in VALID_VALUE_MAP
