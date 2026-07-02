from pathlib import Path
import json
import pandas as pd
import streamlit as st

st.title('模型表现')
rank_path = Path('results/internal_metrics/model_rank_internal.csv')
summary_path = Path('results/internal_metrics/champion_model_summary.json')
if summary_path.exists():
    st.subheader('主推模型')
    st.json(json.loads(summary_path.read_text(encoding='utf-8')))
if not rank_path.exists():
    st.warning('尚未生成内部比较结果。请先运行 09_compare_internal_models.py')
else:
    st.dataframe(pd.read_csv(rank_path))
for fig in ['results/figures/figure_model_comparison_dashboard.png', 'results/figures/figure_model_comparison_heatmap.png', 'results/figures/figure_2_internal_calibration_curves.png', 'results/figures/figure_3_internal_decision_curve.png']:
    if Path(fig).exists():
        st.image(fig, use_container_width=True)
