"""Fraud detection dashboard.  Run:  streamlit run frontend/app.py   (API_URL defaults to localhost:8000)"""
import streamlit as st
import ui

st.set_page_config(page_title="Fraud Detection", page_icon="🛡️", layout="wide")
ui.inject()

pages = st.navigation({
    "": [st.Page("views/home.py", title="Overview", icon="🛡️", default=True)],
    "Operate": [
        st.Page("views/score.py", title="Score a transaction", icon="🔍"),
        st.Page("views/live_feed.py", title="Live feed", icon="📡"),
        st.Page("views/review_queue.py", title="Review queue", icon="🗂️"),
    ],
    "Analyse": [
        st.Page("views/monitoring.py", title="Monitoring", icon="📈"),
        st.Page("views/batch.py", title="Batch scoring", icon="📄"),
    ],
})
pages.run()
