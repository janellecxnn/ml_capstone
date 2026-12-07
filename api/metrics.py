"""In-memory monitoring for GET /metrics: latency, throughput, flag rate and score drift (PSI).

Counts since the process started (they reset on restart; the database keeps the full log).
"""
import threading
import time
from collections import deque

import numpy as np

PSI_BINS = 10
PSI_MIN_SCORES = 50     # fewer recent scores than this -> PSI not reported (too noisy)
KEEP_MINUTES = 60


def psi(reference, current, bins: int = PSI_BINS) -> float | None:
    """Population Stability Index of current scores vs reference scores.
    Rule of thumb: < 0.1 stable, 0.1-0.25 some shift, > 0.25 significant drift."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    if len(reference) < bins or len(current) < PSI_MIN_SCORES:
        return None
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return None
    edges[0], edges[-1] = -np.inf, np.inf
    expected = np.histogram(reference, edges)[0] / len(reference)
    actual = np.histogram(current, edges)[0] / len(current)
    expected, actual = np.clip(expected, 1e-4, None), np.clip(actual, 1e-4, None)
    return round(float(np.sum((actual - expected) * np.log(actual / expected))), 4)


class Metrics:
    def __init__(self, reference_scores: list[float] | None = None):
        self.reference = list(reference_scores or [])
        self._lock = threading.Lock()
        self._latencies = deque(maxlen=1000)
        self._recent = deque(maxlen=1000)        # (score, decision) of the latest predictions
        self._minutes: dict[int, dict] = {}      # epoch minute -> {count, flagged, latency_sum, scores}
        self.requests_total = 0
        self.decisions = {"approve": 0, "review": 0, "block": 0}
        self.errors_total = 0

    def record(self, latency_ms: float, score: float, decision: str) -> None:
        minute = int(time.time() // 60)
        with self._lock:
            self.requests_total += 1
            self.decisions[decision] += 1
            self._latencies.append(latency_ms)
            self._recent.append((score, decision))
            m = self._minutes.setdefault(minute, {"count": 0, "flagged": 0, "latency_sum": 0.0, "scores": []})
            m["count"] += 1
            m["flagged"] += decision != "approve"
            m["latency_sum"] += latency_ms
            m["scores"].append(score)
            for old in [k for k in self._minutes if k <= minute - KEEP_MINUTES]:
                del self._minutes[old]

    def record_error(self) -> None:
        with self._lock:
            self.errors_total += 1

    def snapshot(self) -> dict:
        with self._lock:
            latencies = list(self._latencies)
            recent = list(self._recent)
            minutes = sorted(self._minutes.items())
            decisions = dict(self.decisions)
            total, errors = self.requests_total, self.errors_total

        def pct(q):
            return round(float(np.percentile(latencies, q)), 2) if latencies else None

        series = [{
            "minute": time.strftime("%Y-%m-%dT%H:%M:00Z", time.gmtime(k * 60)),
            "requests": m["count"],
            "flag_rate": round(m["flagged"] / m["count"], 4),
            "avg_latency_ms": round(m["latency_sum"] / m["count"], 2),
            "psi": psi(self.reference, m["scores"]),
        } for k, m in minutes]
        flagged = sum(d != "approve" for _, d in recent)
        return {
            "requests_total": total,
            "errors_total": errors,
            "p50_ms": pct(50),
            "p95_ms": pct(95),
            "flag_rate": round(flagged / len(recent), 4) if recent else None,
            "decisions": decisions,
            "psi": psi(self.reference, [s for s, _ in recent]),
            "psi_window": len(recent),
            "requests_per_min": series,
        }
