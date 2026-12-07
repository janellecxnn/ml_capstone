import io

import pandas as pd

from tests.conftest import TX


def upload(client, df: pd.DataFrame | str, name="tx.csv"):
    data = df if isinstance(df, str) else df.to_csv(index=False)
    return client.post("/predict/batch", files={"file": (name, data.encode(), "text/csv")})


def test_batch_returns_scored_csv(client, repo):
    df = pd.DataFrame([{**TX, "trans_id": f"b{i}", "amount": 10.0 * (i + 1)} for i in range(5)])
    df["my_extra_column"] = "kept"
    r = upload(client, df)
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/csv")
    assert 'filename="tx_scored.csv"' in r.headers["content-disposition"]
    out = pd.read_csv(io.StringIO(r.text))
    assert len(out) == 5
    assert {"score", "decision", "top_reason_1", "top_impact_1", "model_version", "my_extra_column"} <= set(out)
    assert out["decision"].isin(["approve", "review", "block"]).all()
    assert repo.list() == []  # batch scoring is not logged as live traffic


def test_batch_without_trans_id_gets_row_ids(client):
    df = pd.DataFrame([{k: v for k, v in TX.items() if k != "trans_id"}] * 2)
    out = pd.read_csv(io.StringIO(upload(client, df).text))
    assert list(out["trans_id"]) == ["row-1", "row-2"]


def test_batch_missing_columns_is_422(client):
    r = upload(client, pd.DataFrame([{"trans_id": "x", "amount": 5}]))
    assert r.status_code == 422
    assert "Missing column" in r.json()["detail"]


def test_batch_bad_rows_are_reported_by_row_number(client):
    df = pd.DataFrame([TX, {**TX, "trans_id": "bad", "amount": -1}])
    r = upload(client, df)
    assert r.status_code == 422
    rows = r.json()["detail"]["rows"]
    assert rows[0]["row"] == 3 and "amount" in rows[0]["errors"][0]


def test_batch_empty_and_garbage_files(client):
    assert upload(client, ",".join(TX) + "\n").status_code == 422
    assert upload(client, "").status_code == 422


def test_batch_row_limit(client, monkeypatch):
    import api.routes.predict as predict_routes

    monkeypatch.setattr(predict_routes, "MAX_BATCH_ROWS", 3)
    r = upload(client, pd.DataFrame([{**TX, "trans_id": f"r{i}"} for i in range(4)]))
    assert r.status_code == 422 and "Too many rows" in r.json()["detail"]
