"""Shared look and feel: dark navy cards, magenta / blue / white accents."""
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

MAGENTA = "#e352c8"
BLUE = "#55a8f5"
WHITE = "#f1f2f6"
CARD = "#353a50"
BG = "#2a2d3e"
MUTED = "#a3a7bd"
GRID = "rgba(241,242,246,0.08)"
DECISION_COLOURS = {"approve": BLUE, "review": "#f5b84a", "block": MAGENTA}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@300;400;500;600;700;800&display=swap');
html, body, [class*="css"], .stApp, .stMarkdown, button, input, textarea, select {{
  font-family: 'Figtree', sans-serif !important; font-weight: 300;
}}
h1, h2, h3, .kpi-value, .greeting, .pill {{ font-family: 'Figtree', sans-serif !important; }}
.stApp {{ background: {BG}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: #232636; border-right: 1px solid rgba(255,255,255,0.04); }}
[data-testid="stSidebarNav"] a span {{ font-size: 15px; }}
.block-container {{ padding-top: 2.2rem; max-width: 1280px; }}
h1 {{ font-weight: 700 !important; letter-spacing: -0.025em; font-size: 2.6rem !important; }}
h2, h3 {{ font-weight: 700 !important; letter-spacing: -0.015em; }}

/* cards */
.card {{ background: {CARD}; border-radius: 18px; padding: 20px 24px; height: 100%;
        box-shadow: 0 1px 0 rgba(255,255,255,0.03) inset; }}
.kpi-label {{ display:flex; align-items:center; gap:10px; color:{WHITE}; font-size:15px; opacity:.9 }}
.kpi-dot {{ width:14px; height:14px; border-radius:4px;
           background: linear-gradient(135deg, {MAGENTA}, {BLUE}); flex:none }}
.kpi-value {{ font-size: 40px; font-weight: 700; letter-spacing: -0.02em; margin-top: 18px; line-height: 1.05; color:{WHITE} }}
.kpi-sub {{ font-size: 13px; color:{MUTED}; margin-top: 6px }}
.greeting {{ display:flex; align-items:center; gap:14px; color:{WHITE}; font-size:22px; font-weight:300 }}
.avatar {{ width:52px; height:52px; border-radius:50%; display:grid; place-items:center;
          background: linear-gradient(135deg, {MAGENTA}, {BLUE}); font-weight:600; font-size:20px }}
.pill {{ display:inline-block; padding:6px 16px; border-radius:999px; font-weight:600;
        font-size:15px; color:#fff; letter-spacing:.04em }}
.status {{ display:inline-flex; align-items:center; gap:8px; padding:6px 14px; border-radius:999px;
          background:{CARD}; font-size:14px; color:{WHITE} }}
.status i {{ width:9px; height:9px; border-radius:50%; display:inline-block }}

/* streamlit widgets inside the dark theme */
[data-testid="stForm"], [data-testid="stVerticalBlockBorderWrapper"] {{
  background: {CARD}; border-radius: 18px !important; border: none !important; }}
[data-testid="stMetric"] {{ background:{CARD}; border-radius:18px; padding:16px 20px; }}
[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; }}
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 12px; border: 1px solid rgba(255,255,255,0.12); }}
.stButton > button[kind="primary"], [data-testid="stFormSubmitButton"] > button[kind="primary"] {{
  background: linear-gradient(135deg, {MAGENTA}, #b04ef0); border: none; }}
</style>
"""

pio.templates["fraud"] = go.layout.Template(
    layout={
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": {"family": "Figtree, sans-serif", "color": WHITE, "size": 13},
        "colorway": [MAGENTA, BLUE, WHITE, "#f5b84a", "#7c83ff"],
        "xaxis": {"gridcolor": GRID, "zeroline": False, "linecolor": GRID},
        "yaxis": {"gridcolor": GRID, "zeroline": False, "linecolor": GRID},
        "margin": {"l": 10, "r": 10, "t": 36, "b": 10},
        "legend": {"orientation": "h", "y": 1.12, "x": 0, "bgcolor": "rgba(0,0,0,0)"},
        "hoverlabel": {"bgcolor": CARD, "font_color": WHITE},
    }
)
pio.templates.default = "fraud"


def setup(title: str, icon: str = "🛡️") -> None:
    st.set_page_config(page_title=f"{title} · Fraud Detection", page_icon=icon, layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, subtitle: str = "", status: tuple[str, bool] | None = None) -> None:
    left, right = st.columns([3, 1.3])
    with left:
        st.markdown("<div class='greeting'><div class='avatar'>FD</div>Fraud Detection Console</div>",
                    unsafe_allow_html=True)
    with right:
        if status:
            text, ok = status
            colour = "#3ddc97" if ok else "#f5b84a"
            st.markdown(f"<div style='text-align:right'><span class='status'><i style='background:{colour}'></i>"
                        f"{text}</span></div>", unsafe_allow_html=True)
    st.markdown(f"<h1 style='margin-top:18px'>{title}</h1>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div style='color:{MUTED};margin:-8px 0 18px'>{subtitle}</div>", unsafe_allow_html=True)


def kpi(label: str, value: str, sub: str = "") -> str:
    sub_html = f"<div class='kpi-sub'>{sub}</div>" if sub else ""
    return (f"<div class='card'><div class='kpi-label'><span class='kpi-dot'></span>{label}</div>"
            f"<div class='kpi-value'>{value}</div>{sub_html}</div>")


def kpi_row(items: list[tuple]) -> None:
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        col.markdown(kpi(*item), unsafe_allow_html=True)


def card_title(text: str) -> None:
    st.markdown(f"<div class='kpi-label' style='margin-bottom:6px'><span class='kpi-dot'></span>{text}</div>",
                unsafe_allow_html=True)


def chart(fig: go.Figure, height: int = 300) -> None:
    fig.update_layout(height=height)
    st.plotly_chart(fig, config={"displayModeBar": False}, width="stretch")


def donut(labels: list[str], values: list[float], colours: list[str], centre: str = "") -> go.Figure:
    fig = go.Figure(go.Pie(labels=labels, values=values, hole=0.62, marker={"colors": colours},
                           textinfo="percent", sort=False))
    if centre:
        fig.add_annotation(text=centre, showarrow=False, font={"size": 20, "color": WHITE})
    fig.update_layout(showlegend=True, legend={"orientation": "v", "y": 0.5, "x": 1.02})
    return fig


def decision_pill(decision: str) -> str:
    colour = DECISION_COLOURS.get(decision, MUTED)
    return f"<span class='pill' style='background:{colour}'>{decision.upper()}</span>"
