from tests.conftest import TX


def score(client, trans_id, amount, hour="12"):
    return client.post("/predict", json={**TX, "trans_id": trans_id, "amount": amount,
                                         "trans_time": f"2026-12-09T{hour}:00:00"}).json()


def test_list_newest_first(client):
    score(client, "a", 10)
    score(client, "b", 10)
    ids = [r["trans_id"] for r in client.get("/transactions").json()]
    assert ids == ["b", "a"]


def test_list_filters_by_decision(client):
    low = score(client, "low", 5)            # small daytime amount -> approve
    high = score(client, "high", 5000, "02")  # big amount at 2am -> flagged
    assert low["decision"] == "approve" and high["decision"] != "approve"
    rows = client.get("/transactions", params={"decision": "review,block"}).json()
    assert [r["trans_id"] for r in rows] == ["high"]


def test_list_rejects_unknown_decision(client):
    assert client.get("/transactions", params={"decision": "maybe"}).status_code == 422


def test_list_limit_bounds(client):
    assert client.get("/transactions", params={"limit": 0}).status_code == 422
    assert client.get("/transactions", params={"limit": 501}).status_code == 422


def test_label_and_unlabeled_filter(client):
    score(client, "a", 10)
    score(client, "b", 10)
    r = client.patch("/transactions/a", json={"label": "fraud"})
    assert r.status_code == 200
    assert r.json()["label"] == "fraud" and r.json()["labeled_at"] is not None
    unlabeled = client.get("/transactions", params={"unlabeled": True}).json()
    assert [row["trans_id"] for row in unlabeled] == ["b"]


def test_label_unknown_id_is_404(client):
    assert client.patch("/transactions/nope", json={"label": "fraud"}).status_code == 404


def test_label_bad_value_is_422(client):
    score(client, "a", 10)
    assert client.patch("/transactions/a", json={"label": "maybe"}).status_code == 422


def test_db_down_gives_503_json(down_client):
    r = down_client.get("/transactions")
    assert r.status_code == 503
    assert r.json()["error"] == "database_unavailable"
