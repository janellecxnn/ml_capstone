"""Model loading and scoring.

Every model the API can use has the same shape:
    version: str
    is_real: bool
    score(tx: dict, history: list[dict]) -> (score in [0, 1], top reasons)

Right now only DummyModel exists. In Phase 3 a RealModel (A's LightGBM + SHAP)
is added behind the same interface, so nothing else in the API has to change.
"""
import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path

from api.schemas import Reason

log = logging.getLogger(__name__)


class DummyModel:
    """A hand-written placeholder rule, NOT a trained model.

    It gives plausible-looking output (big amounts, unusual amounts for the customer,
    late-night hours and new merchants score higher) so the dashboard has something
    realistic to show before A's model is ready. It is deterministic, which keeps tests stable.
    """

    version = "dummy-v0"
    is_real = False

    def score(self, tx: dict, history: list[dict]) -> tuple[float, list[Reason]]:
        amount = tx["amount"]
        hour = tx["trans_time"].hour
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


def load_model(settings):
    # Phase 3: if settings.model_path exists, load A's model here and return a RealModel.
    log.warning("Using DummyModel (real model not wired in yet)")
    return DummyModel()
