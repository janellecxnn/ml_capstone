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
@import url('https://fonts.googleapis.com/css2?family=Figtree:wght@400;500;600;700;800&display=swap');
html, body, .stApp, .stMarkdown, button, input, textarea, select, label, p, li {{
  font-family: 'Figtree', sans-serif !important;
}}
.stApp {{ background: {BG}; }}
/* readable text even if Streamlit Cloud loads its light theme */
.stApp, .stApp p, .stApp li, .stApp span, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stMarkdown, [data-testid="stMetricValue"], [data-testid="stSidebarNav"] span {{ color: {WHITE} !important; }}
.stApp a, .stApp a span {{ color: {BLUE} !important; }}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {{ color: {MUTED} !important; }}
/* dark widgets even if Streamlit Cloud loads its light theme */
[data-baseweb="input"], [data-baseweb="base-input"], [data-baseweb="select"] > div, [data-baseweb="textarea"],
[data-testid="stFileUploaderDropzone"] {{
  background: #232636 !important; border-color: rgba(255,255,255,0.12) !important; }}
.stApp input, .stApp textarea, [data-baseweb="select"] div {{
  color: {WHITE} !important; -webkit-text-fill-color: {WHITE} !important; background: transparent !important; }}
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] {{ background: #232636 !important; color: {WHITE} !important; }}
[data-testid="stAlert"], [data-testid="stAlert"] > div, [data-testid="stAlertContainer"], .stApp [role="alert"] {{
  background: rgba(85,168,245,0.14) !important; border-color: rgba(85,168,245,0.3) !important; }}
[data-testid="stAlert"] *, [data-testid="stAlertContainer"] *, .stApp [role="alert"] * {{ color: {WHITE} !important; }}
button[data-testid^="stBaseButton"]:not([kind="primary"]):not([kind="primaryFormSubmit"]) {{
  background: {CARD} !important; color: {WHITE} !important; border: 1px solid rgba(255,255,255,0.14) !important; }}
button[data-testid^="stBaseButton"] * {{ color: inherit !important; }}
button[data-testid^="stBaseButton-segmented_controlActive"], button[data-testid^="stBaseButton-pillsActive"] {{
  background: rgba(227,82,200,0.22) !important; border-color: {MAGENTA} !important; }}
[data-baseweb="popover"] li, [data-baseweb="menu"] {{ background: #232636 !important; color: {WHITE} !important; }}
.stApp, .stMarkdown p, .stMarkdown li {{ font-size: 16.5px; line-height: 1.6; font-weight: 400; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stSidebar"] {{ background: #232636; border-right: 1px solid rgba(255,255,255,0.05); }}
[data-testid="stSidebarNav"] a span, [data-testid="stSidebarNav"] span {{ font-size: 16px; font-weight: 500; }}
[data-testid="stSidebarNavSeparator"] + div, [data-testid="stNavSectionHeader"] {{
  font-size: 12px !important; font-weight: 700 !important; letter-spacing: .1em; text-transform: uppercase;
  color: {MUTED} !important; }}
.block-container {{ padding-top: 2.4rem; max-width: 1280px; }}

/* typography */
h1 {{ font-weight: 800 !important; letter-spacing: -0.03em; font-size: 2.9rem !important; line-height: 1.1 !important; }}
h2 {{ font-weight: 700 !important; letter-spacing: -0.02em; font-size: 1.7rem !important; }}
h3 {{ font-weight: 700 !important; letter-spacing: -0.01em; font-size: 1.3rem !important; }}
label, [data-testid="stWidgetLabel"] p {{ font-size: 15px !important; font-weight: 600 !important; color: {WHITE} !important; }}

/* section header, like "Project Workflow" */
.section {{ display:flex; align-items:center; gap:12px; margin: 30px 0 14px; font-size: 19px;
           font-weight: 700; color: {WHITE}; letter-spacing: -0.01em; }}
.section .ico {{ width:32px; height:32px; border-radius:10px; display:grid; place-items:center; font-size:16px;
                background: rgba(227,82,200,0.14); }}
.section-sub {{ color:{MUTED}; font-size:14.5px; margin:-8px 0 14px 44px; }}

/* cards: every block gets the same surface */
.card,
[data-testid="stMetric"],
[data-testid="stForm"],
[data-testid="stPlotlyChart"],
[data-testid="stExpander"],
[class*="st-key-card"] {{
  background: {CARD}; border-radius: 18px !important; border: 1px solid rgba(255,255,255,0.06) !important;
  box-shadow: 0 6px 20px rgba(0,0,0,0.18);
}}
.card {{ padding: 22px 24px; height: 100%; }}
[data-testid="stMetric"] {{ padding: 20px 22px; }}
[data-testid="stForm"], [class*="st-key-card"] {{ padding: 22px 24px !important; }}
[data-testid="stPlotlyChart"] {{ padding: 12px 14px; }}
[data-testid="stDataFrame"] {{ border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,0.06); }}
[data-testid="stMetricLabel"] p {{ font-size: 15px !important; font-weight: 600 !important; color: {MUTED} !important; }}
[data-testid="stMetricValue"] {{ font-size: 2.3rem !important; font-weight: 800 !important; letter-spacing: -0.02em; }}
[data-testid="stAlert"] {{ border-radius: 14px; }}

/* KPI tiles */
.kpi-label {{ display:flex; align-items:center; gap:10px; color:{MUTED}; font-size:15px; font-weight:600 }}
.kpi-dot {{ width:14px; height:14px; border-radius:4px;
           background: linear-gradient(135deg, {MAGENTA}, {BLUE}); flex:none }}
.kpi-value {{ font-size: 42px; font-weight: 800; letter-spacing: -0.03em; margin-top: 16px; line-height: 1.05;
             color:{WHITE} }}
.kpi-sub {{ font-size: 14px; color:{MUTED}; margin-top: 8px }}
.greeting {{ display:flex; align-items:center; gap:14px; color:{WHITE}; font-size:22px; font-weight:600 }}
.avatar {{ width:52px; height:52px; border-radius:50%; display:grid; place-items:center;
          background: linear-gradient(135deg, {MAGENTA}, {BLUE}); font-weight:700; font-size:20px }}

/* pills and badges */
.pill {{ display:inline-block; padding:6px 16px; border-radius:999px; font-weight:700;
        font-size:15px; color:#fff; letter-spacing:.04em }}
.badge {{ display:inline-block; padding:4px 10px; border-radius:8px; font-size:11.5px; font-weight:800;
         letter-spacing:.08em; text-transform:uppercase }}
.status {{ display:inline-flex; align-items:center; gap:8px; padding:7px 14px; border-radius:999px;
          background:{CARD}; font-size:14px; font-weight:600; color:{WHITE};
          border: 1px solid rgba(255,255,255,0.06) }}
.status i {{ width:9px; height:9px; border-radius:50%; display:inline-block }}

/* buttons */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {{
  border-radius: 12px; border: 1px solid rgba(255,255,255,0.12); font-weight: 700; padding: .55rem 1.1rem; }}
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


def inject() -> None:
    """Load the shared CSS. Call once in app.py so every page is styled."""
    st.markdown(CSS, unsafe_allow_html=True)


def setup(title: str, icon: str = "🛡️") -> None:
    st.set_page_config(page_title=f"{title} · Fraud Detection", page_icon=icon, layout="wide")
    inject()


def section(title: str, icon: str = "▣", subtitle: str = "") -> None:
    """Small section heading with an icon tile, e.g. ui.section("Model health", "📈")."""
    st.markdown(f"<div class='section'><span class='ico'>{icon}</span>{title}</div>", unsafe_allow_html=True)
    if subtitle:
        st.markdown(f"<div class='section-sub'>{subtitle}</div>", unsafe_allow_html=True)


def card(name: str):
    """A styled block. Use:  with ui.card("score-form"): ...   (name must be unique on the page)."""
    return st.container(key=f"card_{name}")


BADGES = {"ok": ("#3ddc97", "rgba(61,220,151,0.14)"), "warn": ("#f5b84a", "rgba(245,184,74,0.14)"),
          "bad": (MAGENTA, "rgba(227,82,200,0.14)"), "info": (BLUE, "rgba(85,168,245,0.14)")}


def badge(text: str, kind: str = "info") -> str:
    fg, bg = BADGES.get(kind, BADGES["info"])
    return f"<span class='badge' style='color:{fg};background:{bg}'>{text}</span>"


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
