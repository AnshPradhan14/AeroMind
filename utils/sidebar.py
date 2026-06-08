import streamlit as st

def render_sidebar():
    with st.sidebar:
        st.header("✈️ AeroMind")
        st.write("AI-Powered Aircraft Engine Predictive Maintenance Platform")
        st.divider()
        
        st.page_link("Home.py", label="Home")
        st.page_link("pages/01_Dashboard.py", label="Dashboard")
        st.page_link("pages/02_Engine_Analysis.py", label="Engine Analysis")
        st.page_link("pages/03_Sensor_Analytics.py", label="Sensor Analytics")
        st.page_link("pages/04_Explainability.py", label="Explainability")
        st.page_link("pages/05_Maintenance_Advisor.py", label="Maintenance Advisor")
        st.divider()
