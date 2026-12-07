import io
from pathlib import Path

import pandas as pd
import streamlit as st

from api_client import DECISION_STYLE, ApiError, call

SAMPLE = Path(__file__).resolve().parents[2] / "simulator" / "sample_batch.csv"

st.title("📄 Batch scoring")
st.caption("Upload a CSV of transactions (up to 10,000 rows) with the same columns as `/predict` "
           "(`trans_id` optional), or a raw Sparkov file. Each card's history comes from the file itself.")

uploaded = st.file_uploader("CSV file", type="csv")
use_sample = SAMPLE.exists() and st.button("Use the sample file (728 test-set transactions, 6 cards)")

if uploaded or use_sample:
    name, data = (uploaded.name, uploaded.getvalue()) if uploaded else (SAMPLE.name, SAMPLE.read_bytes())
    with st.spinner(f"Scoring {name}..."):
        try:
            r = call("POST", "/predict/batch", files={"file": (name, data, "text/csv")}, timeout=300)
        except ApiError as e:
            st.error(str(e), icon="🚫")
            st.stop()
    scored = pd.read_csv(io.StringIO(r.text))
    counts = scored["decision"].value_counts()
    cols = st.columns(4)
    cols[0].metric("Rows scored", f"{len(scored):,}")
    for col, d in zip(cols[1:], ["approve", "review", "block"], strict=True):
        col.metric(f"{DECISION_STYLE[d]['icon']} {DECISION_STYLE[d]['label']}", f"{counts.get(d, 0):,}")
    if "is_fraud" in scored.columns:
        flagged = scored["decision"] != "approve"
        caught = int((flagged & (scored["is_fraud"] == 1)).sum())
        st.info(f"The file has true labels: **{caught} of {int(scored['is_fraud'].sum())}** frauds flagged, "
                f"{int((flagged & (scored['is_fraud'] == 0)).sum())} false alarms.", icon="🎯")
    st.download_button("⬇️ Download scored CSV", r.content, file_name=f"{Path(name).stem}_scored.csv",
                       mime="text/csv", type="primary")
    st.dataframe(scored.sort_values("score", ascending=False), hide_index=True, width="stretch",
                 column_config={"score": st.column_config.ProgressColumn("score", min_value=0, max_value=1,
                                                                         format="%.3f")})
