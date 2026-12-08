"""Tiny client for the fraud API, shared by every dashboard page."""
import os

import requests
import streamlit as st

DECISION_STYLE = {  # status colours always come with an icon and a label, never colour alone
    "approve": {"icon": "✅", "label": "Approve", "color": "#0aac23", "row": "rgba(10,172,35,0.10)"},
    "review": {"icon": "⚠️", "label": "Review", "color": "#fbb315", "row": "rgba(251,179,21,0.22)"},
    "block": {"icon": "⛔", "label": "Block", "color": "#dc3c3d", "row": "rgba(220,60,61,0.20)"},
}
TOWARDS_FRAUD, TOWARDS_LEGIT = "#ec4647", "#257de0"   # diverging pair for SHAP impacts
SERIES = "#257de0"


def _setting(name: str) -> str | None:
    """Streamlit secrets first (Streamlit Cloud), then environment variables (local, Docker)."""
    try:
        value = st.secrets.get(name)
    except (FileNotFoundError, st.errors.StreamlitAPIException):
        value = None
    return value or os.getenv(name)


def api_url() -> str:
    return (_setting("API_URL") or "http://localhost:8000").rstrip("/")


def api_key_headers() -> dict:
    key = _setting("API_KEY")
    return {"X-API-Key": key} if key else {}


@st.cache_resource
def _session() -> requests.Session:
    return requests.Session()


class ApiError(Exception):
    pass


def call(method: str, path: str, timeout: float = 30, **kwargs):
    """Call the API. Raises ApiError with a readable message instead of a stack trace."""
    try:
        headers = {**api_key_headers(), **kwargs.pop("headers", {})}
        r = _session().request(method, f"{api_url()}{path}", timeout=timeout, headers=headers, **kwargs)
    except requests.RequestException as e:
        raise ApiError(f"API not reachable at {api_url()} ({e.__class__.__name__}). "
                       "Is it running? On Render the first request after a nap can take ~1 minute.") from e
    if r.status_code == 401:
        raise ApiError("The API rejected the API key. Set API_KEY in the dashboard's secrets to the same "
                       "value as the API's API_KEY.")
    if r.status_code >= 400:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise ApiError(f"API error {r.status_code}: {detail}")
    return r


def get_json(path: str, **kwargs):
    return call("GET", path, **kwargs).json()


def decision_badge(decision: str) -> str:
    s = DECISION_STYLE[decision]
    return f":{'green' if decision == 'approve' else 'orange' if decision == 'review' else 'red'}-badge[{s['icon']} {s['label']}]"


def show_error(e: Exception) -> None:
    st.error(str(e), icon="🔌")
