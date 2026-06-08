import streamlit as st
import plotly.express as px
from utils.health import get_risk_color

st.set_page_config(page_title="Engine Explorer", page_icon="✈️", layout="wide")

from utils.sidebar import render_sidebar
render_sidebar()

if 'df' not in st.session_state or 'fleet_summary' not in st.session_state:
    st.warning("Please upload data from the sidebar to view the dashboard.")
    st.stop()

df = st.session_state['df']
fleet = st.session_state['fleet_summary']

st.title("Engine Explorer")

# Engine Selection
try:
    global_idx = int(df['engine_id'].unique().tolist().index(st.session_state.get('global_engine_id', df['engine_id'].min())))
except ValueError:
    global_idx = 0

engine_id = st.selectbox("Select Engine ID", df['engine_id'].unique(), index=global_idx)

# Filter Data
engine_data = df[df['engine_id'] == engine_id]
engine_summary = fleet[fleet['engine_id'] == engine_id].iloc[0]

# Metrics
c1, c2, c3 = st.columns(3)
c1.metric("Health Score", f"{engine_summary['health_score']}/100")
c2.metric("Predicted RUL", f"{engine_summary['predicted_rul']:.0f} cycles")

risk = engine_summary['risk_level']
color = get_risk_color(risk)
c3.markdown(f"### Risk Status: <span style='color:{color}'>{risk}</span>", unsafe_allow_html=True)

st.divider()

# RUL Line Chart
st.subheader("Predicted RUL Trajectory")
import plotly.graph_objects as go

fig_rul = go.Figure()

if 'predicted_rul_lower' in engine_data.columns and 'predicted_rul_upper' in engine_data.columns:
    fig_rul.add_trace(go.Scatter(
        x=engine_data['cycle'].tolist() + engine_data['cycle'].tolist()[::-1],
        y=engine_data['predicted_rul_upper'].tolist() + engine_data['predicted_rul_lower'].tolist()[::-1],
        fill='toself',
        fillcolor='rgba(0, 210, 255, 0.2)',
        line=dict(color='rgba(255,255,255,0)'),
        hoverinfo="skip",
        name='80% Confidence Interval'
    ))

fig_rul.add_trace(go.Scatter(
    x=engine_data['cycle'],
    y=engine_data['predicted_rul'],
    mode='lines',
    line=dict(color='#00d2ff', width=3),
    name='Predicted RUL'
))

fig_rul.update_layout(title=f"RUL over Time (Engine {engine_id})", xaxis_title="Cycle", yaxis_title="RUL")
fig_rul.add_hline(y=0, line_dash="dash", line_color="red")
st.plotly_chart(fig_rul, use_container_width=True)

# Last 10 cycles table
st.subheader("Recent Sensor Readings (Last 10 Cycles)")
display_cols = ['cycle', 'predicted_rul'] + [c for c in engine_data.columns if c.startswith('sensor_') and '_roll' not in c and '_drift' not in c and c != 'sensor_std' and not c.endswith('_anomaly')]
st.dataframe(engine_data[display_cols].tail(10), use_container_width=True)
