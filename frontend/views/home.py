import streamlit as st

from api_client import ApiError, api_url, get_json

st.title("🛡️ Real-time fraud detection")
st.write(
    "Every card transaction gets a **risk score**, a **decision** (approve, review or block) and the "
    "**top three reasons** it was flagged, in well under 300 ms. Analysts work through the review queue, "
    "and their verdicts are stored for retraining."
)

try:
    health = get_json("/health", timeout=60)
    ok = health["status"] == "ok"
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("API status", ("🟢 " if ok else "🟠 ") + health["status"])
    c2.metric("Model", health["model_version"])
    c3.metric("Database", {"ok": "🟢 connected", "down": "🔴 down", "memory": "🟡 in-memory"}[health["db"]])
    c4.metric("Uptime", f"{health['uptime_s'] // 3600}h {health['uptime_s'] % 3600 // 60}m")
    for issue in health.get("issues", []):
        st.warning(issue, icon="⚠️")
except ApiError as e:
    st.error(str(e), icon="🔌")

st.subheader("Pages")
st.markdown(
    "- **Score a transaction**: fill in a transaction, see the score, decision and SHAP reasons\n"
    "- **Live feed**: transactions streaming in from the simulator, flagged rows highlighted\n"
    "- **Review queue**: flagged transactions waiting for an analyst's *Fraud* / *Not fraud* verdict\n"
    "- **Monitoring**: latency, requests per minute, flag rate and score drift (PSI)\n"
    "- **Batch scoring**: upload a CSV, download it scored"
)

st.subheader("How it works")
st.markdown(
    "A LightGBM model trained on ~1M Sparkov transactions (time-based split) scores each transaction using "
    "its amount, time, category, distance to the merchant and the card's last 1 h / 24 h / 30 days of "
    "activity. On unseen months it reaches **PR-AUC 0.97** (logistic regression baseline: 0.38) and catches "
    "**99.5% of fraud** while flagging under 2% of transactions. Scores are calibrated: 0.4 means about a "
    "40% chance of fraud."
)
st.caption(f"API: [{api_url()}/docs]({api_url()}/docs) · Student project for the NUS Fintech Society ML/AI "
           "capstone. Trained on synthetic data. Not financial advice, and not a production fraud system.")
