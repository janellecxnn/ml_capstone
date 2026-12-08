import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from api_client import SERIES, ApiError, get_json

st.title("📈 Monitoring")
st.caption("Since the API last started. Per-minute series cover the last hour.")
auto = st.toggle("Auto-refresh every 5 s", value=True)


def line(df: pd.DataFrame, y: str, title: str, fmt: str, bands: list[tuple[float, str]] | None = None):
    fig = go.Figure(go.Scatter(x=df["minute"], y=df[y], mode="lines+markers", line={"color": SERIES, "width": 2},
                               marker={"size": 8}, hovertemplate=f"%{{x|%H:%M}}: %{{y:{fmt}}}<extra></extra>"))
    for value, text in bands or []:
        fig.add_hline(y=value, line={"color": "#9c9c9c", "dash": "dot", "width": 1}, annotation_text=text,
                      annotation_position="top left")
    fig.update_layout(title=title, height=280, margin={"t": 50, "b": 30, "l": 10, "r": 10}, hovermode="x unified",
                      yaxis={"tickformat": fmt, "rangemode": "tozero"}, xaxis={"tickformat": "%H:%M"})
    return fig


@st.fragment(run_every=5 if auto else None)
def dashboard():
    try:
        m = get_json("/metrics")
        health = get_json("/health")
    except ApiError as e:
        st.error(str(e), icon="🔌")
        return

    k = st.columns(6)
    k[0].metric("Status", ("🟢 " if health["status"] == "ok" else "🟠 ") + health["status"])
    k[1].metric("Requests", f"{m['requests_total']:,}")
    k[2].metric("p50 latency", "–" if m["p50_ms"] is None else f"{m['p50_ms']:.0f} ms")
    k[3].metric("p95 latency", "–" if m["p95_ms"] is None else f"{m['p95_ms']:.0f} ms",
                help="Target: under 300 ms")
    k[4].metric("Flag rate", "–" if m["flag_rate"] is None else f"{m['flag_rate']:.1%}",
                help="Share of the last 1,000 predictions sent to review or blocked")
    psi = m["psi"]
    drift = "–" if psi is None else f"{psi:.2f} " + ("🟢" if psi < 0.1 else "🟠" if psi < 0.25 else "🔴")
    k[5].metric("Score drift (PSI)", drift,
                help="Recent scores vs validation scores. <0.1 stable, 0.1–0.25 moderate, >0.25 large shift.")
    for issue in health.get("issues", []):
        st.warning(issue, icon="⚠️")
    if psi is not None and psi >= 0.25:
        st.info(
            "**Large score drift, which is expected during the demo.** The simulator deliberately replays cards "
            "that are about to be hit by fraud (`--fraud-boost`, half the cards by default), so far more of "
            "today's traffic is fraud than the 0.6% the model saw in its validation month. The drift check is "
            "doing its job: it notices the traffic no longer looks like the data the model was tuned on. In "
            "production, a PSI above 0.25 for a sustained period would trigger a review of the thresholds or a "
            "retrain. (Run the simulator with `--fraud-boost 0` to see normal traffic.)",
            icon="ℹ️",
        )

    series = pd.DataFrame(m["requests_per_min"])
    if series.empty:
        st.info("No predictions yet. Start the simulator to see traffic here.")
        return
    series["minute"] = pd.to_datetime(series["minute"])
    c1, c2 = st.columns(2)
    c1.plotly_chart(line(series, "requests", "Requests per minute", ",.0f"), width="stretch")
    c2.plotly_chart(line(series, "flag_rate", "Flag rate per minute", ".0%"), width="stretch")
    c1, c2 = st.columns(2)
    c1.plotly_chart(line(series, "avg_latency_ms", "Average latency (ms)", ",.0f", [(300, "300 ms target")]),
                    width="stretch")
    c2.plotly_chart(line(series.dropna(subset=["psi"]), "psi", "Score drift per minute (PSI)", ".2f",
                         [(0.1, "moderate"), (0.25, "large")]), width="stretch")

    d = m["decisions"]
    st.caption(f"Decisions since start: ✅ approve {d['approve']:,} · ⚠️ review {d['review']:,} · "
               f"⛔ block {d['block']:,} · errors {m['errors_total']} · thresholds: review ≥ "
               f"{m['thresholds']['review']}, block ≥ {m['thresholds']['block']} · model {m['model_version']}")
    with st.expander("Per-minute table"):
        st.dataframe(series, hide_index=True, width="stretch")


dashboard()
