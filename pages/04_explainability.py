import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
from utils.shap_utils import compute_shap_values, plot_shap_summary, plot_shap_waterfall, get_shap_force_html, get_top_features
from utils.preprocessing import FEATURE_COLS

st.set_page_config(page_title="Explainability Center", page_icon="✈️", layout="wide")

from utils.sidebar import render_sidebar
render_sidebar()

if 'df' not in st.session_state or 'model' not in st.session_state:
    st.warning("Please upload data and ensure the model is loaded.")
    st.stop()

df = st.session_state['df']
model = st.session_state['model']
scaler = st.session_state['scaler']

st.title("Explainability Center")
st.write("Understand what drives the ML model's predictions using SHAP (SHapley Additive exPlanations).")

@st.cache_data
def get_shap_cache(df_sample, _model, _scaler):
    X = df_sample[FEATURE_COLS]
    X_sc = _scaler.transform(X)
    X_sc_df = pd.DataFrame(X_sc, columns=FEATURE_COLS)
    explainer, shap_values = compute_shap_values(_model, X_sc_df)
    return explainer, shap_values, X_sc_df

# Sample up to 500 rows for performance
with st.spinner("Computing SHAP values..."):
    sample_df = df.sample(n=min(len(df), 500), random_state=42).reset_index(drop=True)
    explainer, shap_values, X_sc_df = get_shap_cache(sample_df, model, scaler)

tab1, tab2, tab3 = st.tabs(["Global Summary", "Waterfall Plot", "Force Plot"])

with tab1:
    st.subheader("Global Feature Importance (Beeswarm Plot)")
    st.write("Shows which features most strongly impact the RUL prediction across the entire sampled fleet.")
    fig = plot_shap_summary(shap_values, X_sc_df)
    st.pyplot(fig)

with tab2:
    st.subheader("Per-Engine Waterfall Plot")
    engine_idx = st.selectbox("Select Sample Index for Waterfall", range(len(sample_df)))
    st.write(f"Showing breakdown for Engine {sample_df.loc[engine_idx, 'engine_id']} at Cycle {sample_df.loc[engine_idx, 'cycle']}")
    fig_wf = plot_shap_waterfall(shap_values, engine_idx)
    st.pyplot(fig_wf)

with tab3:
    st.subheader("Interactive Force Plot")
    st.write("Hover over the segments to see how individual sensor readings push the base prediction higher or lower.")
    idx_force = st.selectbox("Select Sample Index for Force Plot", range(len(sample_df)), key="force_idx")
    html_str = get_shap_force_html(explainer, shap_values, X_sc_df, idx_force)
    components.html(html_str, height=200)

st.divider()
st.subheader("Top Contributing Features (LLM Feed)")
top_f = get_top_features(shap_values, FEATURE_COLS, n=10)
top_f_df = pd.DataFrame(top_f)
st.bar_chart(top_f_df.set_index('feature')['importance'])
