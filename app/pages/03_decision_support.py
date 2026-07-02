from pathlib import Path
import pandas as pd
import streamlit as st
st.title('阈值与决策支持')
for path_str in ['results/thresholds/threshold_operating_points.csv', 'results/external_validation/threshold_metrics_external.csv']:
    path = Path(path_str)
    if path.exists():
        st.subheader(path.name)
        st.dataframe(pd.read_csv(path))
for fig in ['results/figures/figure_6_external_decision_curve.png']:
    if Path(fig).exists():
        st.image(fig, use_container_width=True)
