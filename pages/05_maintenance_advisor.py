import streamlit as st

if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []

st.title("AI Maintenance Advisor")
st.write("The chat interface will be constructed in Phase 8.")
