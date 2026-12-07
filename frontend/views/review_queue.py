import pandas as pd
import streamlit as st

from api_client import ApiError, call, decision_badge, get_json

st.title("🗂️ Review queue")
st.caption("Flagged transactions (review or block) that no analyst has labelled yet, newest first. "
           "Labels are stored with the prediction and can be used to retrain the model.")

if "labelled" not in st.session_state:
    st.session_state.labelled = []

try:
    queue = get_json("/transactions", params={"decision": "review,block", "unlabeled": True, "limit": 20})
except ApiError as e:
    st.error(str(e), icon="🔌")
    st.stop()

c1, c2 = st.columns([3, 1])
c1.metric("Waiting in queue (showing up to 20)", len(queue))
if c2.button("↻ Refresh"):
    st.rerun()


def label(trans_id: str, verdict: str) -> None:
    try:
        call("PATCH", f"/transactions/{trans_id}", json={"label": verdict})
        st.session_state.labelled.insert(0, (trans_id, verdict))
    except ApiError as e:
        st.session_state.label_error = str(e)


if err := st.session_state.pop("label_error", None):
    st.error(err)

if not queue:
    st.success("Queue is empty. Nothing to review.", icon="🎉")

for tx in queue:
    with st.container(border=True):
        top, buttons = st.columns([4, 1.4])
        with top:
            when = pd.Timestamp(tx["trans_time"]).strftime("%d %b %Y %H:%M")
            st.markdown(f"{decision_badge(tx['decision'])} &nbsp; **${tx['amount']:,.2f}** at "
                        f"**{tx['merchant']}** · {tx['category']} · {when} UTC · score **{tx['score']:.3f}**")
            reasons = " · ".join(f"`{r['feature']}` {r['impact']:+.2f}" for r in tx["top_reasons"])
            st.caption(f"Card {tx['cc_num'][:4]}…{tx['cc_num'][-4:]} · reasons: {reasons} · id {tx['trans_id']}")
        with buttons:
            b1, b2 = st.columns(2)
            b1.button("Fraud", key=f"f-{tx['trans_id']}", type="primary", width="stretch",
                      on_click=label, args=(tx["trans_id"], "fraud"))
            b2.button("Not fraud", key=f"n-{tx['trans_id']}", width="stretch",
                      on_click=label, args=(tx["trans_id"], "not_fraud"))

if st.session_state.labelled:
    with st.expander(f"Labelled this session ({len(st.session_state.labelled)})"):
        st.dataframe(pd.DataFrame(st.session_state.labelled, columns=["trans_id", "label"]), hide_index=True)
