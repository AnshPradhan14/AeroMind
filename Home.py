import streamlit as st
import pandas as pd
import os

from utils.preprocessing import load_user_file, validate_upload, load_cmapss, run_pipeline, FEATURE_COLS
from utils.models import load_model
from utils.prediction import predict_rul
from utils.anomaly import detect_anomalies_zscore, detect_anomalies_iforest, combine_anomaly_signals, engine_anomaly_summary
from utils.health import build_fleet_summary

st.set_page_config(
    page_title="AeroMind",
    page_icon="✈️",
    layout="wide"
)

# Load global artifacts once
@st.cache_resource
def load_global_artifacts():
    try:
        model = load_model('models/lightgbm.joblib')
        model_q10 = load_model('models/lgb_q10.joblib')
        model_q90 = load_model('models/lgb_q90.joblib')
        scaler = load_model('models/scaler.joblib')
        return model, model_q10, model_q90, scaler
    except Exception as e:
        st.error(f"Error loading models: {e}. Please ensure models are trained.")
        return None, None, None, None

global_model, global_model_q10, global_model_q90, global_scaler = load_global_artifacts()

if global_model is not None and 'model' not in st.session_state:
    st.session_state['model'] = global_model
    st.session_state['scaler'] = global_scaler

@st.cache_data
def process_data(raw_df: pd.DataFrame):
    # Run Preprocessing Pipeline
    df = run_pipeline(raw_df)
    
    # Predict RUL
    df = predict_rul(df, global_model, global_scaler, FEATURE_COLS, model_lower=global_model_q10, model_upper=global_model_q90)
    
    # Anomaly Detection
    active_sensors = [c for c in df.columns if c.startswith('sensor_') and '_roll' not in c and '_drift' not in c and c != 'sensor_std']
    df = detect_anomalies_zscore(df, active_sensors)
    df = detect_anomalies_iforest(df, active_sensors)
    df = combine_anomaly_signals(df)
    
    # Add a dummy sensor_std for health score computation just in case
    if 'sensor_std' not in df.columns:
        df['sensor_std'] = df[active_sensors].std(axis=1)

    from utils.health import compute_health_score, get_risk_level
    df['health_score'] = df.apply(
        lambda r: compute_health_score(
            r.get('predicted_rul', 0), 
            r.get('anomaly_count', 0),
            r.get('sensor_std', 0)
        ),
        axis=1
    )
    df['risk_level'] = df['health_score'].apply(get_risk_level)

    # Fleet Summary
    fleet_summary = build_fleet_summary(df)
    
    return df, fleet_summary

from utils.sidebar import render_sidebar
render_sidebar()

with st.sidebar:
    
    st.subheader("Data Input")
    uploaded_file = st.file_uploader("Upload custom data (CSV/XLSX)", type=['csv', 'xlsx'])
    
    if uploaded_file is not None:
        try:
            raw_df = load_user_file(uploaded_file)
            is_valid, msg = validate_upload(raw_df)
            if is_valid and 'model' in st.session_state:
                df, fleet_summary = process_data(raw_df)
                st.session_state['df'] = df
                st.session_state['fleet_summary'] = fleet_summary
                st.success("File processed successfully!")
            elif 'model' not in st.session_state:
                st.error("ML Models not found. Train models first.")
            else:
                st.error(f"Validation failed: {msg}")
        except Exception as e:
            st.error(f"Error loading file: {e}")
    else:
        if 'df' not in st.session_state:
            try:
                raw_df = load_cmapss('data/raw/train_FD001.txt')
                if 'model' in st.session_state:
                    df, fleet_summary = process_data(raw_df)
                    st.session_state['df'] = df
                    st.session_state['fleet_summary'] = fleet_summary
            except Exception as e:
                st.warning(f"Failed to load default data: {e}")

    st.divider()
    
    st.subheader("Settings")
    model_selector = st.selectbox("Select Model", ["XGBoost", "LightGBM"], disabled=True)
    
    engine_id_selector = st.selectbox(
        "Global Engine Selector", 
        st.session_state['df']['engine_id'].unique() if 'df' in st.session_state else [],
        disabled='df' not in st.session_state,
        key='global_engine_id'
    )

st.title("AeroMind: Predictive Maintenance Platform")
st.write("Welcome to AeroMind. Data preprocessing, machine learning inferences, and anomaly detection are fully active.")
st.write("Please navigate using the sidebar to explore engine health, visual analytics, explainability, and the AI Maintenance Advisor.")

if 'fleet_summary' in st.session_state:
    st.write("### Quick Fleet Overview")
    st.dataframe(st.session_state['fleet_summary'].head())
