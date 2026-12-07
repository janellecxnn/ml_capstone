import numpy as np

from api.metrics import Metrics, psi
from tests.conftest import TX


def test_metrics_after_predictions(client):
    for i in range(4):
        client.post("/predict", json={**TX, "trans_id": f"m{i}", "amount": 5.0 if i else 5000.0})
    client.post("/predict", json={**TX, "trans_id": "m1"})  # repeat: not counted twice
    body = client.get("/metrics").json()
    assert body["requests_total"] == 4
    assert body["p50_ms"] is not None and body["p95_ms"] >= body["p50_ms"]
    assert 0 <= body["flag_rate"] <= 1
    assert sum(body["decisions"].values()) == 4
    assert body["requests_per_min"][-1]["requests"] == 4
    assert body["thresholds"] == {"review": 0.5, "block": 0.8}


def test_metrics_empty(client):
    body = client.get("/metrics").json()
    assert body["requests_total"] == 0 and body["p95_ms"] is None and body["psi"] is None


def test_psi_detects_drift():
    rng = np.random.default_rng(0)
    reference = rng.beta(1, 20, 2000)
    assert psi(reference, rng.beta(1, 20, 500)) < 0.1      # same distribution: stable
    assert psi(reference, rng.beta(5, 5, 500)) > 0.25      # very different: drift
    assert psi(reference, reference[:10]) is None           # too few scores to judge


def test_metrics_reports_psi_once_enough_scores():
    m = Metrics(reference_scores=list(np.linspace(0, 1, 200)))
    for s in np.linspace(0, 1, 100):
        m.record(5.0, float(s), "approve")
    assert m.snapshot()["psi"] is not None
