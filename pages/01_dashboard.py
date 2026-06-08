import streamlit as st
import plotly.express as px

st.set_page_config(page_title="Executive Dashboard", page_icon="✈️", layout="wide")

from utils.sidebar import render_sidebar
render_sidebar()

if 'fleet_summary' not in st.session_state:
    st.warning("Please upload data from the sidebar to view the dashboard.")
    st.stop()

fleet = st.session_state['fleet_summary']

st.title("Executive Dashboard")
st.markdown("High-level overview of engine fleet health and operational risks.")

from utils.pdf_export import generate_fleet_report
pdf_bytes = generate_fleet_report(fleet)
st.download_button(
    label="📄 Export Fleet Report (PDF)",
    data=pdf_bytes,
    file_name="fleet_report.pdf",
    mime="application/pdf"
)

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

# Advanced Visualizations
st.subheader("Advanced Fleet Visualizations")

with st.expander("🌐 3D Fleet Health Heatmap", expanded=False):
    import plotly.graph_objects as go
    df = st.session_state['df']
    pivot_df = df.pivot(index='engine_id', columns='cycle', values='health_score').fillna(0)
    fig_3d = go.Figure(data=[go.Surface(
        z=pivot_df.values, 
        x=pivot_df.columns, 
        y=pivot_df.index,
        colorscale='Viridis'
    )])
    fig_3d.update_layout(
        title='Fleet Health over Time',
        scene=dict(
            xaxis_title='Cycle',
            yaxis_title='Engine ID',
            zaxis_title='Health Score'
        ),
        margin=dict(l=0, r=0, b=0, t=40)
    )
    st.plotly_chart(fig_3d, use_container_width=True)

with st.expander("🎞️ Animated RUL Degradation", expanded=False):
    df_anim = df.copy()
    # Normalize lifecycle to 10% bins to ensure smooth animation frames for all engines
    df_anim['lifecycle_pct'] = (df_anim['cycle'] / df_anim.groupby('engine_id')['cycle'].transform('max') * 10).astype(int) * 10
    anim_df = df_anim.groupby(['engine_id', 'lifecycle_pct'])[['predicted_rul', 'risk_level']].last().reset_index()
    anim_df = anim_df.sort_values(['lifecycle_pct', 'engine_id'])
    
    # Ensure all engines are strings so x-axis is categorical and stable
    anim_df['engine_id'] = anim_df['engine_id'].astype(str)
    
    fig_anim = px.bar(
        anim_df, 
        x='engine_id', 
        y='predicted_rul', 
        color='risk_level',
        color_discrete_map=color_map,
        animation_frame='lifecycle_pct',
        range_y=[0, anim_df['predicted_rul'].max() + 10],
        title='RUL Degradation Over Engine Lifecycle (%)',
        labels={'lifecycle_pct': 'Lifecycle %', 'predicted_rul': 'Predicted RUL', 'engine_id': 'Engine ID'}
    )
    st.plotly_chart(fig_anim, use_container_width=True)

st.divider()

# Row 3: Full-width table
st.subheader("Fleet Summary Details")
st.dataframe(fleet.sort_values('health_score'), use_container_width=True)
