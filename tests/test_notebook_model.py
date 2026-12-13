"""The default model: the pipeline saved by ml/notebooks/fraud_pipeline.ipynb (skipped if the file isn't there)."""
import pickle
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.config import Settings, get_settings
from api.main import create_app
from api.model import NotebookModel, _upgrade_sklearn_pickle, load_model, load_thresholds, notebook_features
from api.repository import MemoryRepository
from tests.conftest import TX

MODEL = Path("ml/models/fraud_model_sparkov.pkl")
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="ml/models/fraud_model_sparkov.pkl not present")


@pytest.fixture(scope="module")
def model():
    return load_model(replace(get_settings(), model_path=Settings.model_path,
                              thresholds_path=Settings.thresholds_path))


def card_rows():
    """Five ordinary purchases, then a big late-night online one, on the same card."""
    rows = [{**TX, "trans_id": f"n{i}", "amount": 20.0 + i, "category": "grocery_pos",
             "trans_time": f"2026-12-0{i + 1}T12:00:00"} for i in range(5)]
    return rows + [{**TX, "trans_id": "n-last", "amount": 950.0, "category": "shopping_net",
                    "trans_time": "2026-12-06T23:30:00"}]


@needs_model
def test_notebook_model_is_the_default(model):
    assert isinstance(model, NotebookModel) and model.is_real and model.version == "lgbm-sparkov-nb"
    t = load_thresholds(Settings.thresholds_path)
    assert (t.review, t.block) == (0.02, 0.58)


def test_features_match_the_notebook_definitions():
    cols = ["amount", "hour", "day_of_week", "distance_km", "prev_count", "amount_vs_avg",
            "prev_amount", "prev_amount2", "hours_since_last", "cat_grocery_pos", "cat_shopping_net"]
    rows = card_rows()
    shuffled = pd.DataFrame([rows[5], *rows[:5]])       # input order must not matter
    f = notebook_features(shuffled, cols).iloc[0]       # the big purchase
    assert f["prev_count"] == 5
    assert f["amount_vs_avg"] == pytest.approx(950 / 22.0)
    assert (f["prev_amount"], f["prev_amount2"]) == (24.0, 23.0)
    assert f["hours_since_last"] == pytest.approx(24 + 11.5)
    assert (f["hour"], f["cat_shopping_net"], f["cat_grocery_pos"]) == (23, 1, 0)
    first = notebook_features(pd.DataFrame(rows[:1]), cols).iloc[0]
    assert first["prev_count"] == 0 and first[["amount_vs_avg", "prev_amount", "hours_since_last"]].isna().all()


@needs_model
def test_api_score_matches_offline_score(model):
    """Parity: what /predict returns equals the notebook's pipeline applied to the same rows."""
    rows = card_rows()
    with MODEL.open("rb") as f:
        pipeline = _upgrade_sklearn_pickle(pickle.load(f))
    feats = notebook_features(pd.DataFrame(rows), list(pipeline.feature_names_in_))
    offline = float(pipeline.predict_proba(feats)[:, 1][-1])

    app = create_app(repo=MemoryRepository(), model=model, thresholds=load_thresholds(Settings.thresholds_path))
    with TestClient(app) as client:
        for r in rows[:-1]:
            client.post("/predict", json=r)
        online = client.post("/predict", json=rows[-1]).json()
        assert client.get("/health").json()["model"] == "real"
    assert online["score"] == pytest.approx(offline, abs=1e-4)
    assert online["model_version"] == "lgbm-sparkov-nb"
    assert len(online["top_reasons"]) == 3 and online["top_reasons"][0]["feature"] in model.columns


@needs_model
def test_fraud_pattern_scores_higher_than_routine_purchase(model):
    rows = [{**r, "trans_time": pd.Timestamp(r["trans_time"])} for r in card_rows()]
    history, fraud_like = rows[:-1], rows[-1]
    routine = {**rows[0], "trans_id": "r", "amount": 21.0, "trans_time": pd.Timestamp("2026-12-06T12:00")}
    assert model.score(fraud_like, history)[0] > model.score(routine, history)[0]


@needs_model
def test_batch_scores_equal_one_by_one(model):
    rows = card_rows()
    batch, _ = model.score_frame(pd.DataFrame(rows))
    hist = [{**r, "trans_time": pd.Timestamp(r["trans_time"])} for r in rows]
    single = [model.score(hist[i], hist[:i])[0] for i in range(len(rows))]
    assert batch == pytest.approx(single, abs=1e-4)
