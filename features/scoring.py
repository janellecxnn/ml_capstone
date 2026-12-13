"""Turn the model's raw output into a calibrated probability. Shared by training, evaluation and the API.

LightGBM is trained with class weights (fraud counts ~13x), which pushes its raw scores up: a raw 0.05
is not a 5% chance of fraud. Platt scaling, fitted on the validation month, maps the raw score's
log-odds through a straight line and back:  p = sigmoid(a * logit(raw) + b).  It is monotonic, so the
ranking (PR-AUC, ROC-AUC) doesn't change. Only the numbers become readable: a score of 0.6 means
roughly a 60% chance the transaction is fraud.
"""
import numpy as np

_EPS = 1e-7


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), _EPS, 1 - _EPS)
    return np.log(p / (1 - p))


def calibrate(raw, calibration: dict | None):
    """Apply {"method": "platt", "a": ..., "b": ...}; no calibration -> raw scores unchanged."""
    raw = np.asarray(raw, dtype=float)
    if not calibration:
        return raw
    z = calibration["a"] * logit(raw) + calibration["b"]
    return 1.0 / (1.0 + np.exp(-z))
