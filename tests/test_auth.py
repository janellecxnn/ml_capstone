import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.model import DummyModel, Thresholds
from api.repository import MemoryRepository
from tests.conftest import TX

KEY = "test-key-123"


@pytest.fixture
def secured():
    app = create_app(repo=MemoryRepository(), model=DummyModel(), thresholds=Thresholds(), api_key=KEY)
    with TestClient(app) as c:
        yield c


@pytest.mark.parametrize("method,path,kwargs", [
    ("POST", "/predict", {"json": TX}),
    ("POST", "/predict/batch", {"files": {"file": ("t.csv", b"a,b\n1,2\n", "text/csv")}}),
    ("GET", "/transactions", {}),
    ("PATCH", "/transactions/t1", {"json": {"label": "fraud"}}),
])
def test_protected_endpoints_need_the_key(secured, method, path, kwargs):
    r = secured.request(method, path, **kwargs)
    assert r.status_code == 401
    assert "X-API-Key" in r.json()["detail"]
    wrong = secured.request(method, path, headers={"X-API-Key": "nope"}, **kwargs)
    assert wrong.status_code == 401


def test_right_key_works(secured):
    r = secured.post("/predict", json=TX, headers={"X-API-Key": KEY})
    assert r.status_code == 200
    assert secured.patch("/transactions/t1", json={"label": "fraud"}, headers={"X-API-Key": KEY}).status_code == 200


@pytest.mark.parametrize("path", ["/health", "/metrics", "/docs", "/openapi.json", "/"])
def test_monitoring_and_docs_stay_open(secured, path):
    assert secured.get(path).status_code == 200


def test_no_key_configured_means_open(client):
    assert client.post("/predict", json=TX).status_code == 200
