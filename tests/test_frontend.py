"""Smoke-test every dashboard page against an in-process API (no server, no network)."""
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from tests.conftest import TX

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
sys.path.insert(0, str(FRONTEND))
import api_client

PAGES = ["home", "score", "live_feed", "review_queue", "monitoring", "batch"]


class _Forward:
    """Looks like requests.Session to api_client, but sends requests to the FastAPI TestClient."""

    def __init__(self, client):
        self.client = client

    def request(self, method, url, timeout=None, **kwargs):
        return self.client.request(method, url.replace(api_client.api_url(), ""), **kwargs)


@pytest.fixture
def wired(client, monkeypatch):
    monkeypatch.setattr(api_client, "_session", lambda: _Forward(client))
    client.post("/predict", json={**TX, "trans_id": "big", "amount": 5000.0})   # flagged by the dummy model
    client.post("/predict", json={**TX, "trans_id": "small", "amount": 3.0, "trans_time": "2026-12-09T12:00"})
    return client


def run(page: str) -> AppTest:
    at = AppTest.from_file(str(FRONTEND / "views" / f"{page}.py"), default_timeout=30)
    at.run()
    return at


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_errors(wired, page):
    at = run(page)
    assert not at.exception, at.exception
    assert not at.error, [e.value for e in at.error]


def test_score_page_scores_a_transaction(wired):
    at = run("score")
    at.button[0].click().run()   # the form's submit button
    assert not at.exception and not at.error
    assert any("Review at" in c.value for c in at.caption)


def test_review_queue_labels_a_transaction(wired):
    at = run("review_queue")
    fraud_buttons = [b for b in at.button if b.label == "Fraud"]
    assert len(fraud_buttons) == 1
    fraud_buttons[0].click().run()
    labelled = {r["trans_id"]: r["label"] for r in wired.get("/transactions").json()}
    assert labelled["big"] == "fraud"


def test_pages_show_clear_error_when_api_is_down(monkeypatch):
    def down():
        raise api_client.ApiError("API not reachable at http://localhost:8000 (ConnectionError).")

    monkeypatch.setattr(api_client, "_session", down)
    for page in ["home", "live_feed", "monitoring"]:
        at = run(page)
        assert not at.exception
        assert any("not reachable" in e.value for e in at.error)


def test_dashboard_sends_the_api_key(monkeypatch):
    from fastapi.testclient import TestClient

    from api.main import create_app
    from api.model import DummyModel, Thresholds
    from api.repository import MemoryRepository

    app = create_app(repo=MemoryRepository(), model=DummyModel(), thresholds=Thresholds(), api_key="k-123")
    with TestClient(app) as secured:
        monkeypatch.setattr(api_client, "_session", lambda: _Forward(secured))
        monkeypatch.setenv("API_KEY", "wrong")
        at = run("live_feed")
        assert any("API key" in e.value for e in at.error)
        monkeypatch.setenv("API_KEY", "k-123")
        at = run("live_feed")
        assert not at.exception and not at.error
