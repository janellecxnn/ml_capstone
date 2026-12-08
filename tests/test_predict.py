from tests.conftest import TX


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model"] == "dummy"
    assert body["db"] == "memory"


def test_predict_matches_contract(client):
    r = client.post("/predict", json=TX)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {"trans_id", "score", "decision", "top_reasons", "model_version"}
    assert body["trans_id"] == "t1"
    assert 0 <= body["score"] <= 1
    assert body["decision"] in {"approve", "review", "block"}
    assert 1 <= len(body["top_reasons"]) <= 3
    assert set(body["top_reasons"][0]) == {"feature", "impact"}


def test_predict_bad_input_is_clear_422(client):
    r = client.post("/predict", json={**TX, "amount": -5})
    assert r.status_code == 422
    assert r.json()["detail"][0]["loc"] == ["body", "amount"]


def test_predict_logs_the_prediction(client, repo):
    client.post("/predict", json=TX)
    stored = repo.get("t1")
    assert stored["amount"] == 842.5
    assert stored["latency_ms"] >= 0
    assert stored["label"] is None


def test_same_trans_id_returns_same_answer_and_logs_once(client, repo):
    first = client.post("/predict", json=TX).json()
    second = client.post("/predict", json={**TX, "amount": 1.0}).json()
    assert first == second
    assert len(repo.list()) == 1


def test_history_is_used(client):
    # Customer usually spends ~$20 at m1; then a $900 at a new merchant should score higher
    # than the same $900 for a customer with no history.
    for i in range(5):
        client.post("/predict", json={**TX, "trans_id": f"h{i}", "amount": 20.0,
                                      "trans_time": f"2026-12-0{i + 1}T12:00:00"})
    with_history = client.post("/predict", json={**TX, "trans_id": "x1", "merchant": "new_shop",
                                                 "amount": 900.0}).json()
    no_history = client.post("/predict", json={**TX, "trans_id": "x2", "cc_num": "9999000011112222",
                                               "merchant": "new_shop", "amount": 900.0}).json()
    assert with_history["score"] > no_history["score"]
    assert "amount_vs_avg" in {r["feature"] for r in with_history["top_reasons"]}


def test_future_transactions_are_not_history(repo, client):
    client.post("/predict", json={**TX, "trans_id": "later", "trans_time": "2026-12-20T00:00:00"})
    from datetime import datetime, timedelta
    t = datetime(2026, 12, 9, 2, 14)
    assert repo.history(TX["cc_num"], since=t - timedelta(days=30), before=t) == []


def test_predict_still_works_when_db_down(down_client):
    r = down_client.post("/predict", json=TX)
    assert r.status_code == 200
    assert down_client.get("/health").json()["status"] == "degraded"
