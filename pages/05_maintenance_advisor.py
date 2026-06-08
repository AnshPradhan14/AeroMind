import streamlit as st
from utils.llm import get_groq_client, build_maintenance_prompt, stream_llm
from utils.shap_utils import compute_shap_values, get_top_features
from utils.preprocessing import FEATURE_COLS
import pandas as pd

st.set_page_config(page_title="AI Advisor", page_icon="🤖", layout="wide")

if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []

if 'df' not in st.session_state or 'fleet_summary' not in st.session_state or 'model' not in st.session_state:
    st.warning("Please upload data from the sidebar.")
    st.stop()

df = st.session_state['df']
fleet = st.session_state['fleet_summary']
model = st.session_state['model']
scaler = st.session_state['scaler']

try:
    client = get_groq_client()
except Exception as e:
    st.error("Groq API key not configured or invalid.")
    st.stop()

st.title("🤖 AI Maintenance Advisor")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Report Generation")
    
    try:
        global_idx = int(df['engine_id'].unique().tolist().index(st.session_state.get('global_engine_id', df['engine_id'].min())))
    except ValueError:
        global_idx = 0
        
    engine_id = st.selectbox("Select Engine for Report", df['engine_id'].unique(), index=global_idx, key='llm_engine_idx')
    
    if st.button("Generate Diagnostic Report", type="primary"):
        with st.spinner("Analyzing engine data..."):
            engine_summary = fleet[fleet['engine_id'] == engine_id].iloc[0]
            
            # Get SHAP top features
            engine_data = df[df['engine_id'] == engine_id].tail(1)
            X = engine_data[FEATURE_COLS]
            X_sc = scaler.transform(X)
            X_sc_df = pd.DataFrame(X_sc, columns=FEATURE_COLS)
            
            explainer, shap_vals = compute_shap_values(model, X_sc_df)
            top_features = get_top_features(shap_vals, FEATURE_COLS, n=5)
            
            prompt = build_maintenance_prompt(
                engine_id=engine_id,
                predicted_rul=engine_summary['predicted_rul'],
                health_score=engine_summary['health_score'],
                risk_level=engine_summary['risk_level'],
                top_features=top_features,
                anomaly_count=engine_data.get('anomaly_count', pd.Series([0])).iloc[0]
            )
            
            st.session_state['chat_history'].append({"role": "user", "content": prompt})
            st.success("Report request sent!")

with col2:
    st.subheader("Chat Interface")
    
    # Render history
    for msg in st.session_state['chat_history']:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # Handle streaming response if the last message was from the user
    if st.session_state['chat_history'] and st.session_state['chat_history'][-1]["role"] == "user":
        with st.chat_message("assistant"):
            stream = stream_llm(client, st.session_state['chat_history'])
            response = st.write_stream(stream)
            st.session_state['chat_history'].append({"role": "assistant", "content": response})

    # User input
    if prompt := st.chat_input("Ask for further maintenance advice..."):
        st.session_state['chat_history'].append({"role": "user", "content": prompt})
        st.rerun()
