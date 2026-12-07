import uuid
from datetime import datetime, time

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api_client import DECISION_STYLE, TOWARDS_FRAUD, TOWARDS_LEGIT, ApiError, call, decision_badge, get_json

CATEGORIES = ["entertainment", "food_dining", "gas_transport", "grocery_net", "grocery_pos", "health_fitness",
              "home", "kids_pets", "misc_net", "misc_pos", "personal_care", "shopping_net", "shopping_pos",
              "travel"]
PRESETS = {
    "Routine grocery shop": {"amount": 42.30, "category": "grocery_pos", "hour": 17, "merchant": "fraud_Kling Inc"},
    "Late-night online splurge": {"amount": 1024.50, "category": "shopping_net", "hour": 23,
                                      "merchant": "fraud_Kirlin and Sons"},
    "2 am grocery top-up": {"amount": 310.00, "category": "grocery_pos", "hour": 2, "merchant": "fraud_Heller-Langosh"},
}

st.title("🔍 Score a transaction")
preset = st.segmented_control("Start from an example", list(PRESETS), default=next(iter(PRESETS)))
p = PRESETS.get(preset or next(iter(PRESETS)))

with st.form("tx"):
    c1, c2, c3 = st.columns(3)
    amount = c1.number_input("Amount ($)", min_value=0.01, max_value=1_000_000.0, value=p["amount"], step=10.0)
    category = c2.selectbox("Category", CATEGORIES, index=CATEGORIES.index(p["category"]))
    merchant = c3.text_input("Merchant", p["merchant"])
    c1, c2, c3 = st.columns(3)
    day = c1.date_input("Date", datetime.now().date())
    at = c2.time_input("Time (UTC)", time(p["hour"], 14))
    cc_num = c3.text_input("Card number", "4532000000001234",
                           help="Use the same card several times to build up its history.")
    with st.expander("Locations"):
        c1, c2, c3, c4 = st.columns(4)
        cust_lat = c1.number_input("Customer latitude", -90.0, 90.0, 1.3521, format="%.4f")
        cust_long = c2.number_input("Customer longitude", -180.0, 180.0, 103.8198, format="%.4f")
        merch_lat = c3.number_input("Merchant latitude", -90.0, 90.0, 1.2903, format="%.4f")
        merch_long = c4.number_input("Merchant longitude", -180.0, 180.0, 103.8519, format="%.4f")
    submitted = st.form_submit_button("Score transaction", type="primary")

if submitted:
    tx = {"trans_id": f"ui-{uuid.uuid4().hex[:12]}", "cc_num": cc_num,
          "trans_time": datetime.combine(day, at).isoformat(), "amount": amount, "merchant": merchant,
          "category": category, "cust_lat": cust_lat, "cust_long": cust_long,
          "merch_lat": merch_lat, "merch_long": merch_long}
    try:
        res = call("POST", "/predict", json=tx, timeout=60).json()
        thresholds = get_json("/metrics").get("thresholds", {"review": 0.5, "block": 0.8})
    except ApiError as e:
        st.error(str(e), icon="🔌")
        st.stop()

    style = DECISION_STYLE[res["decision"]]
    left, right = st.columns([2, 3])
    with left:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=res["score"], number={"valueformat": ".3f"},
            gauge={"axis": {"range": [0, 1]}, "bar": {"color": style["color"], "thickness": 0.35},
                   "steps": [{"range": [0, thresholds["review"]], "color": "rgba(10,172,35,0.15)"},
                             {"range": [thresholds["review"], thresholds["block"]], "color": "rgba(251,179,21,0.25)"},
                             {"range": [thresholds["block"], 1], "color": "rgba(220,60,61,0.20)"}]},
            title={"text": "Fraud score"}))
        gauge.update_layout(height=260, margin={"t": 50, "b": 10, "l": 30, "r": 30})
        st.plotly_chart(gauge, width="stretch")
        st.markdown(f"### {decision_badge(res['decision'])}")
        st.caption(f"Review at ≥ {thresholds['review']}, block at ≥ {thresholds['block']} · "
                   f"model {res['model_version']} · id {res['trans_id']}")
    with right:
        reasons = pd.DataFrame(res["top_reasons"]).iloc[::-1]
        bars = go.Figure(go.Bar(
            x=reasons["impact"], y=reasons["feature"], orientation="h",
            marker_color=[TOWARDS_FRAUD if v > 0 else TOWARDS_LEGIT for v in reasons["impact"]],
            text=[f"{v:+.2f}" for v in reasons["impact"]], textposition="outside",
            hovertemplate="%{y}: %{x:+.3f} log-odds<extra></extra>"))
        bars.update_layout(title="Top reasons (SHAP)", height=300, margin={"t": 50, "b": 30, "l": 10, "r": 40},
                           xaxis_title="← towards legitimate · towards fraud →", xaxis_zeroline=True)
        st.plotly_chart(bars, width="stretch")
        st.caption("Red bars push the score towards fraud, blue bars towards legitimate.")
    with st.expander("Raw request and response"):
        st.json({"request": tx, "response": res})
