import streamlit as st
from utils.llm import get_groq_client, build_maintenance_prompt, build_structured_prompt, build_fleet_batch_prompt, parse_llm_json, stream_llm, call_llm, load_chat_history, save_chat_history
from utils.shap_utils import compute_shap_values, get_top_features
from utils.preprocessing import FEATURE_COLS
import pandas as pd

st.set_page_config(page_title="AI Advisor", page_icon="✈️", layout="wide")

from utils.sidebar import render_sidebar
render_sidebar()

if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = load_chat_history()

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
    st.error("GROQ_API_KEY not set")
    st.stop()

st.title("AI Maintenance Advisor")

with st.sidebar:
    st.subheader("Batch Operations")
    if st.button("Generate Fleet Batch Report"):
        critical = fleet[fleet['risk_level'] == 'Critical']
        if len(critical) == 0:
            st.sidebar.info("No critical engines to analyze.")
        else:
            with st.spinner("Analyzing fleet..."):
                engine_data_list = []
                for _, row in critical.iterrows():
                    engine_data_list.append({
                        "engine_id": row['engine_id'],
                        "predicted_rul": row['predicted_rul'],
                        "health_score": row['health_score'],
                        "top_sensor": "Multiple" # simplified for batch
                    })
                batch_prompt = build_fleet_batch_prompt(engine_data_list)
                st.session_state['chat_history'].append({"role": "user", "content": "Generate fleet batch report."})
                raw_response = call_llm(client, batch_prompt, model=st.session_state.get('llm_model_choice', 'llama-3.3-70b-versatile'))
                st.session_state['chat_history'].append({"role": "assistant", "content": raw_response})
                save_chat_history(st.session_state['chat_history'])
                st.sidebar.success("Batch report generated!")

col1, col2 = st.columns([1, 2])

with col1:
    st.subheader("Report Generation")
    
    try:
        global_idx = int(df['engine_id'].unique().tolist().index(st.session_state.get('global_engine_id', df['engine_id'].min())))
    except ValueError:
        global_idx = 0
        
    engine_id = st.selectbox("Select Engine for Report", df['engine_id'].unique(), index=global_idx, key='llm_engine_idx')
    
    structured_mode = st.toggle("Structured Output (JSON/Tables)", value=False)
    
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
            
            if structured_mode:
                prompt = build_structured_prompt(
                    engine_id=engine_id,
                    predicted_rul=engine_summary['predicted_rul'],
                    health_score=engine_summary['health_score'],
                    risk_level=engine_summary['risk_level'],
                    top_features=top_features,
                    anomaly_count=engine_data.get('anomaly_count', pd.Series([0])).iloc[0]
                )
                
                raw_response = call_llm(client, prompt, model=st.session_state.get('llm_model_choice', 'llama-3.3-70b-versatile'))
                parsed = parse_llm_json(raw_response)
                
                if "error" in parsed:
                    st.error("Failed to parse LLM output as JSON.")
                    st.text(parsed["raw_text"])
                else:
                    st.markdown("### Root Cause Analysis")
                    st.write(parsed.get('root_cause_analysis', ''))
                    st.markdown("### Executive Summary")
                    st.write(parsed.get('executive_summary', ''))
                    st.markdown("### Action Items")
                    if 'action_items' in parsed:
                        st.dataframe(pd.DataFrame(parsed['action_items']), use_container_width=True)
                    
                    # Store a formatted markdown version in history
                    md_text = f"**Root Cause Analysis**\n{parsed.get('root_cause_analysis', '')}\n\n**Executive Summary**\n{parsed.get('executive_summary', '')}"
                    st.session_state['chat_history'].append({"role": "user", "content": "Generate structured report."})
                    st.session_state['chat_history'].append({"role": "assistant", "content": md_text})
                    save_chat_history(st.session_state['chat_history'])
            else:
                prompt = build_maintenance_prompt(
                    engine_id=engine_id,
                    predicted_rul=engine_summary['predicted_rul'],
                    health_score=engine_summary['health_score'],
                    risk_level=engine_summary['risk_level'],
                    top_features=top_features,
                    anomaly_count=engine_data.get('anomaly_count', pd.Series([0])).iloc[0]
                )
                st.session_state['chat_history'].append({"role": "user", "content": prompt})
                save_chat_history(st.session_state['chat_history'])
                st.success("Report request sent!")

with col2:
    st.subheader("Chat Interface")
    
    # Render history
    for msg in st.session_state['chat_history']:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
    # User input
    if prompt := st.chat_input("Ask for further maintenance advice..."):
        st.session_state['chat_history'].append({"role": "user", "content": prompt})
        st.rerun()

    model_choice = st.sidebar.selectbox("AI Model", ["llama-3.3-70b-versatile", "llama3-70b-8192"])
    st.session_state['llm_model_choice'] = model_choice

    # Handle streaming response if the last message was from the user
    if st.session_state['chat_history'] and st.session_state['chat_history'][-1]["role"] == "user":
        with st.chat_message("assistant"):
            stream = stream_llm(client, st.session_state['chat_history'], model=model_choice)
            response = st.write_stream(stream)
            st.session_state['chat_history'].append({"role": "assistant", "content": response})
            save_chat_history(st.session_state['chat_history'])
            st.rerun() # Rerun to update UI for PDF export
            
    # User input
    if prompt := st.chat_input("Ask for further maintenance advice..."):
        st.session_state['chat_history'].append({"role": "user", "content": prompt})
        save_chat_history(st.session_state['chat_history'])
        st.rerun()

    c1, c2 = st.columns([1, 1])
    with c1:
        # PDF Export Button
        if st.session_state['chat_history'] and st.session_state['chat_history'][-1]["role"] == "assistant":
            from utils.pdf_export import generate_engine_report
            llm_text = st.session_state['chat_history'][-1]["content"]
            engine_summary = fleet[fleet['engine_id'] == engine_id].iloc[0]
            pdf_bytes = generate_engine_report(engine_id, engine_summary, llm_text)
            
            st.download_button(
                label="📄 Export Engine Diagnostic (PDF)",
                data=pdf_bytes,
                file_name=f"engine_{engine_id}_diagnostic.pdf",
                mime="application/pdf"
            )
    with c2:
        if st.button("Clear History"):
            st.session_state['chat_history'] = []
            save_chat_history([])
            st.rerun()
