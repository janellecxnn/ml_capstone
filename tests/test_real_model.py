"""The deployed LightGBM model, plugged into the API (skipped if the model file isn't there)."""
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.config import get_settings
from api.main import create_app
from api.model import DummyModel, RealModel, load_model, load_thresholds
from api.repository import MemoryRepository
from features.build import FEATURE_COLUMNS, build_features
from features.scoring import calibrate
from tests.conftest import TX

MODEL = Path("ml/models/lgbm-v2.joblib")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="ml/models/lgbm-v2.joblib not present")


@pytest.fixture(scope="module")
def model():
    return load_model(replace(get_settings(), model_path=str(MODEL), thresholds_path="ml/models/thresholds.json"))


@needs_model
def test_real_model_loads(model):
    assert isinstance(model, RealModel) and model.is_real and model.version == "lgbm-v2"


@needs_model
def test_real_model_scores_with_reasons(model):
    tx = {**TX, "trans_time": pd.Timestamp(TX["trans_time"])}
    score, reasons = model.score(tx, [])
    assert 0 <= score <= 1
    assert len(reasons) == 3 and all(r.feature in FEATURE_COLUMNS for r in reasons)
    assert abs(reasons[0].impact) >= abs(reasons[1].impact) >= abs(reasons[2].impact)


@needs_model
def test_api_score_matches_offline_score(model):
    """Parity: what the API returns equals the model applied to features built offline."""
    rows = [{**TX, "trans_id": f"p{i}", "amount": 20.0 + i, "trans_time": f"2026-12-0{i + 1}T12:00:00"}
            for i in range(5)] + [{**TX, "trans_id": "p-last", "amount": 950.0, "merchant": "new"}]
    raw = model.model.predict_proba(build_features(pd.DataFrame(rows))[FEATURE_COLUMNS])[:, 1][-1]
    offline = float(calibrate([raw], model.calibration)[0])

    app = create_app(repo=MemoryRepository(), model=model, thresholds=load_thresholds("ml/models/thresholds.json"))
    with TestClient(app) as client:
        for r in rows[:-1]:
            client.post("/predict", json=r)
        online = client.post("/predict", json=rows[-1]).json()
        assert client.get("/health").json()["model"] == "real"
    assert online["score"] == pytest.approx(offline, abs=1e-4)
    assert online["model_version"] == "lgbm-v2"


@needs_model
def test_scores_are_calibrated(model):
    assert model.calibration and model.calibration["method"] == "platt" and model.calibration["a"] > 0


@needs_model
def test_typical_fraud_pattern_scores_higher_than_routine_purchase(model):
    routine = {**TX, "amount": 12.0, "category": "grocery_pos", "trans_time": pd.Timestamp("2026-12-09T14:00")}
    fraud_like = {**TX, "amount": 1050.0, "category": "shopping_net", "trans_time": pd.Timestamp("2026-12-09T23:30")}
    assert model.score(fraud_like, [])[0] > model.score(routine, [])[0]


def test_missing_model_file_falls_back_to_dummy(tmp_path):
    settings = replace(get_settings(), model_path=str(tmp_path / "nope.joblib"))
    model = load_model(settings)
    assert isinstance(model, DummyModel) and "not found" in model.fallback_reason
    with TestClient(create_app(repo=MemoryRepository(), model=model)) as client:
        health = client.get("/health").json()
        assert health["status"] == "degraded" and health["model"] == "dummy"
        assert client.post("/predict", json=TX).status_code == 200


def test_corrupt_model_file_falls_back_to_dummy(tmp_path):
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    model = load_model(replace(get_settings(), model_path=str(bad)))
    assert isinstance(model, DummyModel) and "could not load" in model.fallback_reason
