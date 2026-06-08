import streamlit as st
import pandas as pd
from utils.preprocessing import load_user_file, validate_upload, load_cmapss

# TASK-801: app.py entry point & sidebar
st.set_page_config(
    page_title="AeroMind",
    page_icon="✈️",
    layout="wide"
)

# Sidebar setup
with st.sidebar:
    st.header("✈️ AeroMind")
    st.write("AI-Powered Aircraft Engine Predictive Maintenance Platform")
    
    st.divider()
    
    st.subheader("Data Input")
    # TASK-107: Build Data Upload UI Component
    uploaded_file = st.file_uploader("Upload custom data (CSV/XLSX)", type=['csv', 'xlsx'])
    
    if uploaded_file is not None:
        try:
            df = load_user_file(uploaded_file)
            is_valid, msg = validate_upload(df)
            if is_valid:
                st.session_state['df'] = df
                st.success("File uploaded successfully!")
            else:
                st.error(f"Validation failed: {msg}")
        except Exception as e:
            st.error(f"Error loading file: {e}")
    else:
        # Load NASA default data if no file uploaded
        if 'df' not in st.session_state:
            try:
                st.session_state['df'] = load_cmapss('data/raw/train_FD001.txt')
            except FileNotFoundError:
                st.warning("Default NASA dataset not found. Please upload a file.")

    st.divider()
    
    # Placeholders for future phases (TASK-801)
    st.subheader("Settings")
    model_selector = st.selectbox("Select Model", ["XGBoost", "LightGBM", "LSTM"], disabled=True)
    
    engine_id_selector = st.selectbox(
        "Select Engine ID", 
        st.session_state['df']['engine_id'].unique() if 'df' in st.session_state else [],
        disabled='df' not in st.session_state
    )

st.title("Welcome to AeroMind Dashboard")
st.write("The platform is currently setting up Phase 1 features. Data Ingestion is complete.")

if 'df' in st.session_state:
    st.write("### Current Dataset Preview")
    st.dataframe(st.session_state['df'].head(10))
