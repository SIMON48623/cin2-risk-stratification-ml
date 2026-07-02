import streamlit as st
st.set_page_config(page_title='CIN2+ Risk App', layout='wide')
st.warning("Public repository: trained private clinical-data model bundle is not included. Run locally after approved training to generate app/model_bundle/.")

st.title('CIN2+ 风险分层原型')
st.write('这是一个研究型 Streamlit 原型，用于演示训练好的 CIN2+ 风险模型。')
st.info('请先运行 `python scripts/20_build_streamlit_app.py` 生成 model bundle，再使用本页面。')
