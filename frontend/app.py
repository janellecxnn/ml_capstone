import os
from datetime import datetime

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Fraud Detection", layout="wide")
st.title("Fraud Detection Dashboard")

with st.form("score"):
    amount = st.number_input("Amount ($)", min_value=0.01, value=120.0)
    category = st.selectbox("Category", ["shopping_net", "grocery_pos", "gas_transport", "misc_net"])
    submitted = st.form_submit_button("Score transaction")

if submitted:
    tx = {"trans_id": "ui-1", "cc_num": "4532000000001234", "trans_time": datetime.now().isoformat(),
          "amount": amount, "merchant": "demo", "category": category,
          "cust_lat": 1.35, "cust_long": 103.82, "merch_lat": 1.29, "merch_long": 103.85}
    try:
        res = requests.post(f"{API_URL}/predict", json=tx, timeout=5).json()
        st.metric("Fraud score", res["score"])
        st.write(f"Decision: **{res['decision']}**")
    except requests.RequestException as e:
        st.error(f"API not reachable: {e}")
