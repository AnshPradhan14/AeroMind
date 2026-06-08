import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Executive Dashboard", page_icon="📊", layout="wide")

if 'fleet_summary' not in st.session_state:
    st.warning("Please upload data from the sidebar to view the dashboard.")
    st.stop()

fleet = st.session_state['fleet_summary']

st.title("📊 Executive Dashboard")
st.markdown("High-level overview of engine fleet health and operational risks.")

# Row 1: KPI Cards
col1, col2, col3, col4 = st.columns(4)
total_engines = len(fleet)
avg_health = fleet['health_score'].mean()
critical_count = len(fleet[fleet['risk_level'] == 'Critical'])
avg_rul = fleet['predicted_rul'].mean()

col1.metric("Total Engines", total_engines)
col2.metric("Average Health Score", f"{avg_health:.1f}/100")
col3.metric("High-Risk Engines", critical_count, delta_color="inverse")
col4.metric("Average Predicted RUL", f"{avg_rul:.0f} cycles")

st.divider()

# Row 2: Charts
c1, c2 = st.columns(2)

with c1:
    st.subheader("Risk Distribution")
    risk_counts = fleet['risk_level'].value_counts().reset_index()
    risk_counts.columns = ['Risk Level', 'Count']
    color_map = {'Healthy': '#2ecc71', 'Warning': '#f39c12', 'Critical': '#e74c3c'}
    fig_pie = px.pie(risk_counts, names='Risk Level', values='Count', hole=0.4, 
                     color='Risk Level', color_discrete_map=color_map)
    st.plotly_chart(fig_pie, use_container_width=True)

with c2:
    st.subheader("Health Score Distribution")
    fig_hist = px.histogram(fleet, x='health_score', nbins=20, 
                            color='risk_level', color_discrete_map=color_map,
                            category_orders={"risk_level": ["Healthy", "Warning", "Critical"]})
    fig_hist.update_layout(xaxis_title="Health Score", yaxis_title="Engine Count")
    st.plotly_chart(fig_hist, use_container_width=True)

st.divider()

# Row 3: Full-width table
st.subheader("Fleet Summary Details")
st.dataframe(fleet.sort_values('health_score'), use_container_width=True)
