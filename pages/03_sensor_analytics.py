import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Sensor Analytics", page_icon="✈️", layout="wide")

from utils.sidebar import render_sidebar
render_sidebar()

if 'df' not in st.session_state:
    st.warning("Please upload data from the sidebar to view the dashboard.")
    st.stop()

df = st.session_state['df']

st.title("Sensor Analytics")

# Filters
st.sidebar.subheader("Analytics Filters")
overlay_mode = st.sidebar.toggle("🔀 Overlay Mode")

if overlay_mode:
    selected_engines = st.sidebar.multiselect("Select Engines", df['engine_id'].unique(), default=[df['engine_id'].min()])
    engine_data = df[df['engine_id'].isin(selected_engines)]
else:
    engine_id = st.sidebar.selectbox("Select Engine ID", df['engine_id'].unique())
    engine_data = df[df['engine_id'] == engine_id]

active_sensors = [c for c in df.columns if c.startswith('sensor_') and '_roll' not in c and '_drift' not in c and c != 'sensor_std' and not c.endswith('_anomaly')]
selected_sensors = st.sidebar.multiselect("Select Sensors", active_sensors, default=active_sensors[:3])

st.subheader("Sensor Trends & Anomalies")
if selected_sensors:
    if overlay_mode:
        melted = engine_data.melt(id_vars=['cycle', 'engine_id'], value_vars=selected_sensors, 
                                  var_name='Sensor', value_name='Value')
        melted['Sensor_Engine'] = melted['Sensor'] + " (Eng " + melted['engine_id'].astype(str) + ")"
        fig_trend = px.line(melted, x='cycle', y='Value', color='Sensor_Engine', title="Sensor Overlay across Engines")
    else:
        # Melting for Plotly Express
        melted = engine_data.melt(id_vars=['cycle'], value_vars=selected_sensors, 
                                  var_name='Sensor', value_name='Value')
        fig_trend = px.line(melted, x='cycle', y='Value', color='Sensor', title=f"Sensor Trends for Engine {engine_id}")
    st.plotly_chart(fig_trend, use_container_width=True)
else:
    st.info("Select at least one sensor.")

st.divider()

st.subheader("Correlation Heatmap")
corr = engine_data[active_sensors + ['predicted_rul']].corr()
fig_corr = px.imshow(corr, text_auto=False, aspect="auto", title="Sensor Correlation Matrix")
st.plotly_chart(fig_corr, use_container_width=True)
