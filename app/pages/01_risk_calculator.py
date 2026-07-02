from pathlib import Path

import streamlit as st

from app.app_utils import bundle_exists, load_bundle, predict_from_input

st.title('风险计算器')
if not bundle_exists():
    st.warning('尚未发现 model bundle。请先运行 scripts/20_build_streamlit_app.py')
    st.stop()
_, _, feature_schema, threshold_policy, explain_manifest = load_bundle()
inputs = {}
for feat in feature_schema['features']:
    default = feature_schema.get('defaults', {}).get(feat, 0)
    inputs[feat] = st.number_input(feat, value=float(default), step=1.0)
if st.button('计算风险'):
    result = predict_from_input(inputs)
    st.metric('Raw probability', f"{result['raw_probability']:.3f}")
    st.metric('Used probability', f"{result['used_probability']:.3f}")
    st.json(result['threshold_policy'])
    mode = explain_manifest.get('explanation_mode')
    if mode == 'tree_shap':
        for label, key in [('全局 SHAP beeswarm', 'summary_path'), ('SHAP 条形图', 'bar_path'), ('代表病例 waterfall', 'waterfall_path')]:
            p = explain_manifest.get(key)
            if p and Path(p).exists():
                st.image(p, caption=label, use_container_width=True)
    elif mode == 'logistic_coefficients':
        p = explain_manifest.get('case_plot')
        if p and Path(p).exists():
            st.image(p, caption='代表病例贡献图', use_container_width=True)
