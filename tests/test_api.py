from fastapi.testclient import TestClient

from api.main import app

client = TestClient(app)
TX = {
    "trans_id": "t1", "cc_num": "4532000000001234", "trans_time": "2026-12-09T02:14:00",
    "amount": 842.5, "merchant": "m1", "category": "shopping_net",
    "cust_lat": 1.35, "cust_long": 103.82, "merch_lat": 1.29, "merch_long": 103.85,
}


def test_health():
    assert client.get("/health").json()["status"] == "ok"


def test_predict_ok():
    r = client.post("/predict", json=TX)
    assert r.status_code == 200
    assert r.json()["decision"] in {"approve", "review", "block"}


def test_predict_bad_amount():
    assert client.post("/predict", json={**TX, "amount": -5}).status_code == 422
