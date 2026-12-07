import pandas as pd
import streamlit as st

from api_client import DECISION_STYLE, ApiError, get_json

st.title("📡 Live feed")
st.caption("The latest scored transactions, newest first. Start the simulator to stream test transactions: "
           "`python -m simulator.replay --url <API_URL>`")

c1, c2, c3 = st.columns([1, 1, 2])
auto = c1.toggle("Auto-refresh", value=True)
only_flagged = c2.toggle("Only flagged", value=False)
limit = c3.select_slider("Rows", [25, 50, 100, 200], value=50)


def highlight(row):
    return [f"background-color: {DECISION_STYLE[row['decision']]['row']}"] * len(row)


@st.fragment(run_every=3 if auto else None)
def feed():
    params = {"limit": limit}
    if only_flagged:
        params["decision"] = "review,block"
    try:
        rows = get_json("/transactions", params=params)
        metrics = get_json("/metrics")
    except ApiError as e:
        st.error(str(e), icon="🔌")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scored since start", f"{metrics['requests_total']:,}")
    m2.metric("Flag rate (last 1,000)", "–" if metrics["flag_rate"] is None else f"{metrics['flag_rate']:.1%}")
    m3.metric("⛔ Blocked", f"{metrics['decisions']['block']:,}")
    m4.metric("p95 latency", "–" if metrics["p95_ms"] is None else f"{metrics['p95_ms']:.0f} ms")

    if not rows:
        st.info("No transactions yet. Start the simulator or score one on the *Score a transaction* page.")
        return
    df = pd.DataFrame(rows)
    df["scored_at"] = pd.to_datetime(df["scored_at"]).dt.strftime("%H:%M:%S")
    df["decision_label"] = [f"{DECISION_STYLE[d]['icon']} {d}" for d in df["decision"]]
    df["reasons"] = [", ".join(r["feature"] for r in rs) for rs in df["top_reasons"]]
    df["label"] = df["label"].fillna("")
    view = df[["scored_at", "decision", "decision_label", "score", "amount", "category", "merchant",
               "reasons", "label", "trans_id"]]
    st.dataframe(
        view.style.apply(highlight, axis=1),
        hide_index=True, width="stretch", height=min(38 * (len(view) + 1), 760),
        column_order=["scored_at", "decision_label", "score", "amount", "category", "merchant", "reasons",
                      "label", "trans_id"],
        column_config={
            "scored_at": "Scored", "decision_label": "Decision",
            "score": st.column_config.ProgressColumn("Score", min_value=0, max_value=1, format="%.3f"),
            "amount": st.column_config.NumberColumn("Amount", format="$%.2f"),
            "reasons": "Top reasons", "label": "Analyst label", "trans_id": "ID",
        },
    )


feed()
