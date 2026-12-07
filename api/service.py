"""The scoring pipeline: history -> features -> model -> decision -> log."""
import logging
import time
from datetime import UTC, datetime, timedelta

import pandas as pd

from api.metrics import Metrics
from api.repository import DuplicateTransaction, Repository, RepositoryUnavailable
from api.schemas import Prediction, Transaction
from features.build import HISTORY_DAYS

log = logging.getLogger(__name__)


class Scorer:
    def __init__(self, repo: Repository, model, thresholds, history_days: int = HISTORY_DAYS,
                 metrics: Metrics | None = None):
        self.repo = repo
        self.model = model
        self.thresholds = thresholds
        # Never fetch less history than the features look back over, or scores drift from training.
        self.history_days = max(history_days, HISTORY_DAYS)
        self.metrics = metrics or Metrics()

    def score_one(self, tx: Transaction) -> Prediction:
        start = time.perf_counter()

        # 1. Same trans_id seen before? Return the stored answer (safe retries, no double logging).
        try:
            existing = self.repo.get(tx.trans_id)
        except RepositoryUnavailable:
            existing = None
        if existing:
            return Prediction.model_validate(existing)

        # 2. This customer's recent history. If the DB is down, score without it rather than fail.
        try:
            history = self.repo.history(tx.cc_num, since=tx.trans_time - timedelta(days=self.history_days),
                                        before=tx.trans_time)
        except RepositoryUnavailable:
            history = []

        # 3. Score and decide.
        data = tx.model_dump()
        score, reasons = self.model.score(data, history)
        decision = self.thresholds.decide(score)
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        self.metrics.record(latency_ms, score, decision)

        # 4. Log it. A failed write must never cost the caller their answer.
        record = {
            **data,
            "score": score,
            "decision": decision,
            "top_reasons": [r.model_dump() for r in reasons],
            "model_version": self.model.version,
            "latency_ms": latency_ms,
            "scored_at": datetime.now(UTC).replace(tzinfo=None),
            "label": None,
            "labeled_at": None,
        }
        try:
            self.repo.insert(record)
        except DuplicateTransaction:
            pass  # a parallel request with the same trans_id got there first
        except RepositoryUnavailable:
            log.warning("Prediction %s not logged: database unavailable", tx.trans_id)

        return Prediction(trans_id=tx.trans_id, score=score, decision=decision,
                          top_reasons=reasons, model_version=self.model.version)

    def score_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Score a whole table at once (POST /predict/batch). Each row's history comes from the
        table itself, not the database, and nothing is logged: batch is for offline analysis."""
        scores, reasons = self.model.score_frame(df)
        out = df.copy()
        out["score"] = scores
        out["decision"] = [self.thresholds.decide(s) for s in scores]
        for k in range(3):
            out[f"top_reason_{k + 1}"] = [r[k].feature if len(r) > k else "" for r in reasons]
            out[f"top_impact_{k + 1}"] = [r[k].impact if len(r) > k else None for r in reasons]
        out["model_version"] = self.model.version
        return out
