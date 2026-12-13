"""Model loading and scoring.

Every model the API can use has the same shape:
    version: str
    is_real: bool
    fallback_reason: str | None      set when the real model should have loaded but didn't
    score(tx: dict, history: list[dict]) -> (score in [0, 1], top reasons)
    score_frame(df) -> (scores, reasons per row)       for /predict/batch

NotebookModel (the default) is the pipeline saved by ml/notebooks/fraud_pipeline.ipynb
(ml/models/fraud_model_sparkov.pkl). RealModel is the earlier LightGBM (ml/models/lgbm-v2.joblib),
still loadable with MODEL_PATH. Both give SHAP reasons. DummyModel is a hand-written rule used
when the model file is missing, so the API never fails to start.
"""
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from api.schemas import Reason
from features.build import FEATURE_COLUMNS, _to_naive_utc, build_features, haversine_km
from features.scoring import calibrate

log = logging.getLogger(__name__)


class DummyModel:
    """A hand-written placeholder rule, NOT a trained model.

    It gives plausible-looking output (big amounts, unusual amounts for the customer,
    late-night hours and new merchants score higher) so the dashboard has something
    realistic to show before A's model is ready. It is deterministic, which keeps tests stable.
    """

    version = "dummy-v0"
    is_real = False

    def __init__(self, fallback_reason: str | None = None):
        self.fallback_reason = fallback_reason

    def score_frame(self, df: pd.DataFrame) -> tuple[list[float], list[list[Reason]]]:
        # Each row scored on its own (the dummy rule only needs history for two of its parts).
        results = [self.score(row, []) for row in df.to_dict("records")]
        return [s for s, _ in results], [r for _, r in results]

    def score(self, tx: dict, history: list[dict]) -> tuple[float, list[Reason]]:
        amount = tx["amount"]
        hour = pd.Timestamp(tx["trans_time"]).hour
        past_amounts = [h["amount"] for h in history]
        avg = sum(past_amounts) / len(past_amounts) if past_amounts else None

        impacts = {
            "amount": 0.25 * min(1.0, math.log1p(amount) / math.log1p(2000)),
            "amount_vs_avg": 0.25 * min(1.0, (amount / avg - 1) / 4) if avg and amount > avg else 0.0,
            "hour": 0.2 if hour < 5 or hour >= 22 else 0.0,
            "is_new_merchant": 0.15 if history and tx["merchant"] not in {h["merchant"] for h in history}
            else 0.0,
        }
        score = round(min(1.0, 0.05 + sum(impacts.values())), 4)
        top = sorted(impacts.items(), key=lambda kv: abs(kv[1]), reverse=True)[:3]
        return score, [Reason(feature=f, impact=round(v, 4)) for f, v in top]


@dataclass(frozen=True)
class Thresholds:
    review: float = 0.5
    block: float = 0.8

    def decide(self, score: float) -> str:
        if score >= self.block:
            return "block"
        if score >= self.review:
            return "review"
        return "approve"


def load_thresholds(path: str) -> Thresholds:
    """Read A's thresholds.json; fall back to defaults if it's missing or malformed."""
    p = Path(path)
    if not p.exists():
        log.warning("%s not found: using default thresholds", path)
        return Thresholds()
    try:
        data = json.loads(p.read_text())
        t = Thresholds(review=float(data["review"]), block=float(data["block"]))
    except (ValueError, KeyError, TypeError) as e:
        log.error("Bad thresholds file %s (%s): using defaults", path, e)
        return Thresholds()
    if not 0 <= t.review <= t.block <= 1:
        log.error("Thresholds out of order in %s: using defaults", path)
        return Thresholds()
    return t


class RealModel:
    """A's LightGBM model. Features come from the shared features.build_features(), so the API
    computes exactly what training computed. Scores are calibrated probabilities (Platt scaling from
    thresholds.json). Reasons are SHAP values: LightGBM's pred_contrib is TreeSHAP (the same numbers
    shap.TreeExplainer gives), in the model's raw log-odds units."""

    is_real = True
    fallback_reason = None

    def __init__(self, model, version: str, calibration: dict | None = None):
        self.model = model
        self.version = version
        self.calibration = calibration
        expected = list(getattr(model, "feature_name_", FEATURE_COLUMNS))
        if expected != FEATURE_COLUMNS:
            raise ValueError("Model was trained on different features than features/build.py builds. "
                             "Retrain (python -m ml.train) or update features/.")

    def _predict(self, feats: pd.DataFrame) -> tuple[np.ndarray, list[list[Reason]]]:
        feats = feats[FEATURE_COLUMNS]
        scores = calibrate(self.model.predict_proba(feats)[:, 1], self.calibration)
        contrib = self.model.predict(feats, pred_contrib=True)[:, :-1]  # last column is the bias
        reasons = []
        for row in contrib:
            top = np.argsort(-np.abs(row))[:3]
            reasons.append([Reason(feature=FEATURE_COLUMNS[i], impact=round(float(row[i]), 4)) for i in top])
        return scores, reasons

    def score(self, tx: dict, history: list[dict]) -> tuple[float, list[Reason]]:
        rows = pd.DataFrame([*history, tx])        # the new transaction is the last row
        feats = build_features(rows).iloc[[-1]]
        scores, reasons = self._predict(feats)
        return round(float(scores[0]), 4), reasons[0]

    def score_frame(self, df: pd.DataFrame) -> tuple[list[float], list[list[Reason]]]:
        scores, reasons = self._predict(build_features(df))
        return [round(float(s), 4) for s in scores], reasons


def notebook_features(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """The features of ml/notebooks/fraud_pipeline.ipynb (cell "New features"), built the same way.

    Each row only looks at earlier rows of the same card. Returned in the input's row order, with
    exactly `columns` (the pipeline's feature_names_in_). Unknown categories become all zeros, and
    gaps (a card's first transactions) stay NaN for the pipeline's median imputer, as in training.
    """
    d = df.reset_index(drop=True)
    d = d.assign(trans_time=_to_naive_utc(d["trans_time"]), amount=d["amount"].astype(float))
    d = d.sort_values("trans_time", kind="mergesort")
    by_card = d.groupby("cc_num", sort=False)

    out = pd.DataFrame(index=d.index)
    out["amount"] = d["amount"]
    out["hour"] = d["trans_time"].dt.hour
    out["day_of_week"] = d["trans_time"].dt.day_of_week
    out["distance_km"] = haversine_km(d["cust_lat"], d["cust_long"], d["merch_lat"], d["merch_long"])
    out["prev_count"] = by_card.cumcount()
    past_total = by_card["amount"].cumsum() - d["amount"]
    out["amount_vs_avg"] = d["amount"] / (past_total / out["prev_count"])
    out["prev_amount"] = by_card["amount"].shift(1)
    out["prev_amount2"] = by_card["amount"].shift(2)
    out["hours_since_last"] = by_card["trans_time"].diff().dt.total_seconds() / 3600
    for col in columns:
        if col.startswith("cat_"):
            out[col] = (d["category"] == col[4:]).astype(int)
    return out.replace([np.inf, -np.inf], np.nan).sort_index()[columns]


class NotebookModel:
    """The tuned pipeline saved by ml/notebooks/fraud_pipeline.ipynb (fraud_model_sparkov.pkl):
    median imputer + scaler + LightGBM in one scikit-learn Pipeline. Scores are its raw probabilities,
    which is what the notebook's review/block cut-offs were chosen on. Reasons are TreeSHAP values
    (LightGBM pred_contrib) on the scaled features, in log-odds units, like RealModel."""

    is_real = True
    fallback_reason = None
    calibration = None

    def __init__(self, pipeline, version: str):
        self.pipeline = pipeline
        self.version = version
        self.columns = list(pipeline.feature_names_in_)
        self.preprocess = pipeline[:-1]
        self.lgbm = pipeline[-1]

    def _predict(self, feats: pd.DataFrame) -> tuple[np.ndarray, list[list[Reason]]]:
        scores = self.pipeline.predict_proba(feats)[:, 1]
        contrib = self.lgbm.predict(self.preprocess.transform(feats), pred_contrib=True)[:, :-1]
        reasons = []
        for row in contrib:
            top = np.argsort(-np.abs(row))[:3]
            reasons.append([Reason(feature=self.columns[i], impact=round(float(row[i]), 4)) for i in top])
        return scores, reasons

    def score(self, tx: dict, history: list[dict]) -> tuple[float, list[Reason]]:
        rows = pd.DataFrame([*history, tx])        # the new transaction is the last row
        feats = notebook_features(rows, self.columns).iloc[[-1]]
        scores, reasons = self._predict(feats)
        return round(float(scores[0]), 4), reasons[0]

    def score_frame(self, df: pd.DataFrame) -> tuple[list[float], list[list[Reason]]]:
        scores, reasons = self._predict(notebook_features(df, self.columns))
        return [round(float(s), 4) for s in scores], reasons


def load_model(settings):
    """Load A's model once at startup. Any problem -> DummyModel, and /health says degraded.
    A .pkl is the notebook's pipeline (NotebookModel); anything else is lgbm-v2 (RealModel)."""
    path = Path(settings.model_path)
    if not path.exists():
        log.error("Model file %s not found: using DummyModel", path)
        return DummyModel(fallback_reason=f"model file {path} not found")
    try:
        meta = _read_json(settings.thresholds_path)
        if path.suffix == ".pkl":
            import pickle
            import warnings

            from sklearn.exceptions import InconsistentVersionWarning

            # Our own committed file, never user input. It was saved with scikit-learn 1.7.2: the
            # version warning is expected and handled by _upgrade_sklearn_pickle (and tested).
            with path.open("rb") as f, warnings.catch_warnings():
                warnings.simplefilter("ignore", InconsistentVersionWarning)
                pipeline = _upgrade_sklearn_pickle(pickle.load(f))
            model = NotebookModel(pipeline, meta.get("model_version", path.stem))
        else:
            import joblib

            model = RealModel(joblib.load(path), meta.get("model_version", path.stem), meta.get("calibration"))
    except Exception as e:  # corrupt file, version mismatch, wrong features...
        log.exception("Could not load model %s: using DummyModel", path)
        return DummyModel(fallback_reason=f"could not load {path}: {e}")
    log.info("Loaded model %s from %s", model.version, path)
    return model


def _upgrade_sklearn_pickle(pipeline):
    """The notebook pickled its pipeline with scikit-learn 1.7.2; the API runs 1.9. The one fitted
    value 1.9 can't find is SimpleImputer's input dtype, renamed from _fit_dtype to _fill_dtype.
    Same value, new name. (tests/test_notebook_model.py checks the scores still match the notebook.)"""
    for _, step in pipeline.steps:
        for est in getattr(step, "steps", [(None, step)]):
            est = est[1]
            if hasattr(est, "_fit_dtype") and not hasattr(est, "_fill_dtype"):
                est._fill_dtype = est._fit_dtype
    return pipeline


def _read_json(path: str) -> dict:
    try:
        data = json.loads(Path(path).read_text())
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def load_reference_scores(path: str) -> list[float]:
    """Scores the model gave on validation data: the baseline /metrics compares against (PSI)."""
    try:
        return [float(s) for s in json.loads(Path(path).read_text()).get("reference_scores", [])]
    except (OSError, ValueError, TypeError):
        return []
