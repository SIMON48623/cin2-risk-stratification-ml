import pandas as pd

def test_rename_old_column():
    df = pd.DataFrame({"pathology_fig":[0,1],"pathology_group":[0,1]}); out=df.rename(columns={"pathology_fig":"clinician_image_assessment"}); assert "clinician_image_assessment" in out.columns
