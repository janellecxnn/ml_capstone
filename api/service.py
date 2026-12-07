"""The scoring pipeline: history -> model -> decision -> log."""
import logging
import time
from datetime import UTC, datetime, timedelta

from api.repository import DuplicateTransaction, Repository, RepositoryUnavailable
from api.schemas import Prediction, Transaction

log = logging.getLogger(__name__)


class Scorer:
    def __init__(self, repo: Repository, model, thresholds, history_days: int = 30):
        self.repo = repo
        self.model = model
        self.thresholds = thresholds
        self.history_days = history_days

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
