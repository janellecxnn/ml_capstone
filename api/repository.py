"""Storage for scored transactions.

One collection does two jobs: it is the prediction log, and it is each customer's
history for the next prediction. Two implementations share one interface:
- MemoryRepository: a Python list. Used by tests and when no DATABASE_URL is set.
- MongoRepository: MongoDB Atlas, for the deployed API.
"""
import logging
import threading
import time
from datetime import UTC, datetime

log = logging.getLogger(__name__)


class RepositoryUnavailable(Exception):
    """The database can't be reached (timeout, network, auth)."""


class DuplicateTransaction(Exception):
    """A record with this trans_id is already stored."""


def _now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Repository:
    kind = "base"

    def ping(self) -> bool:
        raise NotImplementedError

    def insert(self, record: dict) -> None:
        raise NotImplementedError

    def insert_many(self, records: list[dict]) -> int:
        """Bulk insert (used by the simulator to pre-load history). Skips duplicate trans_ids."""
        raise NotImplementedError

    def get(self, trans_id: str) -> dict | None:
        raise NotImplementedError

    def history(self, cc_num: str, since: datetime, before: datetime) -> list[dict]:
        """This customer's transactions with since <= trans_time < before, oldest first."""
        raise NotImplementedError

    def list(self, limit: int = 50, decisions: list[str] | None = None, unlabeled: bool = False,
             since: datetime | None = None, cc_num: str | None = None) -> list[dict]:
        """Most recently scored first. History pre-loaded by the simulator (seed=True) is left out."""
        raise NotImplementedError

    def set_label(self, trans_id: str, label: str) -> dict | None:
        """Returns the updated record, or None if trans_id is unknown."""
        raise NotImplementedError


class MemoryRepository(Repository):
    kind = "memory"

    def __init__(self):
        self._rows: list[dict] = []
        self._lock = threading.Lock()  # FastAPI runs sync routes in a thread pool

    def ping(self) -> bool:
        return True

    def insert(self, record: dict) -> None:
        with self._lock:
            if any(r["trans_id"] == record["trans_id"] for r in self._rows):
                raise DuplicateTransaction(record["trans_id"])
            self._rows.append(dict(record))

    def insert_many(self, records):
        added = 0
        for r in records:
            try:
                self.insert(r)
                added += 1
            except DuplicateTransaction:
                pass
        return added

    def get(self, trans_id: str) -> dict | None:
        with self._lock:
            return next((dict(r) for r in self._rows if r["trans_id"] == trans_id), None)

    def history(self, cc_num, since, before):
        with self._lock:
            rows = [dict(r) for r in self._rows
                    if r["cc_num"] == cc_num and since <= r["trans_time"] < before]
        return sorted(rows, key=lambda r: r["trans_time"])

    def list(self, limit=50, decisions=None, unlabeled=False, since=None, cc_num=None):
        with self._lock:
            rows = [dict(r) for r in self._rows if not r.get("seed")]
        if decisions:
            rows = [r for r in rows if r["decision"] in decisions]
        if unlabeled:
            rows = [r for r in rows if r.get("label") is None]
        if since:
            rows = [r for r in rows if r["scored_at"] >= since]
        if cc_num:
            rows = [r for r in rows if r["cc_num"] == cc_num]
        rows.sort(key=lambda r: r["scored_at"], reverse=True)
        return rows[:limit]

    def set_label(self, trans_id, label):
        with self._lock:
            for r in self._rows:
                if r["trans_id"] == trans_id:
                    r["label"], r["labeled_at"] = label, _now()
                    return dict(r)
        return None


class MongoRepository(Repository):
    kind = "mongo"
    COOLDOWN_S = 30  # after a failure, don't try the DB again for this long (circuit breaker)

    def __init__(self, url: str, db_name: str = "fraud", timeout_ms: int = 2000):
        self._url, self._db_name, self._timeout_ms = url, db_name, timeout_ms
        self._client = None
        self._col = None
        self._indexed = False
        self._down_until = 0.0

    def _collection(self):
        """Connect on first use, not at startup. MongoClient() itself can fail (e.g. a DNS lookup
        for a mongodb+srv:// address times out), and that must not stop the API from starting."""
        if self._col is None:
            from pymongo import MongoClient  # imported here so tests never need a database

            t = self._timeout_ms
            client = MongoClient(self._url, serverSelectionTimeoutMS=t, connectTimeoutMS=t, socketTimeoutMS=t)
            self._client = client
            self._col = client.get_default_database(default=self._db_name)["transactions"]
        return self._col

    def _run(self, fn):
        """Run fn(collection), turning pymongo's errors into our two exception types."""
        from pymongo.errors import DuplicateKeyError, PyMongoError

        # Circuit breaker: while the DB is known to be down, fail fast instead of waiting out
        # the timeout on every request (that would add seconds to each /predict).
        if time.monotonic() < self._down_until:
            raise RepositoryUnavailable("database marked down (circuit breaker open)")
        try:
            col = self._collection()
            if not self._indexed:
                self._create_indexes(col)
            return fn(col)
        except DuplicateKeyError as e:
            raise DuplicateTransaction(str(e)) from e
        except PyMongoError as e:
            log.warning("MongoDB error (skipping the DB for %ss): %s", self.COOLDOWN_S, e)
            self._down_until = time.monotonic() + self.COOLDOWN_S
            raise RepositoryUnavailable(str(e)) from e

    def _create_indexes(self, col) -> None:
        from pymongo import ASCENDING, DESCENDING

        col.create_index("trans_id", unique=True)
        col.create_index([("cc_num", ASCENDING), ("trans_time", ASCENDING)])
        col.create_index([("scored_at", DESCENDING)])
        self._indexed = True

    def ensure_indexes(self) -> None:
        self._run(lambda col: None)  # connecting creates the indexes

    def ping(self) -> bool:
        try:
            self._run(lambda col: self._client.admin.command("ping"))
            return True
        except RepositoryUnavailable:
            return False

    def insert(self, record):
        self._run(lambda col: col.insert_one(dict(record)))  # copy: insert_one adds _id to its argument

    def insert_many(self, records):
        from pymongo.errors import BulkWriteError

        def go(col):
            try:
                return len(col.insert_many([dict(r) for r in records], ordered=False).inserted_ids)
            except BulkWriteError as e:  # duplicates are skipped, the rest still go in
                return e.details.get("nInserted", 0)

        return self._run(go) if records else 0

    def get(self, trans_id):
        return self._run(lambda col: col.find_one({"trans_id": trans_id}, {"_id": 0}))

    def history(self, cc_num, since, before):
        query = {"cc_num": cc_num, "trans_time": {"$gte": since, "$lt": before}}
        return self._run(lambda col: list(col.find(query, {"_id": 0}).sort("trans_time", 1)))

    def list(self, limit=50, decisions=None, unlabeled=False, since=None, cc_num=None):
        query: dict = {"seed": {"$ne": True}}
        if decisions:
            query["decision"] = {"$in": decisions}
        if unlabeled:
            query["label"] = None  # matches null and missing
        if since:
            query["scored_at"] = {"$gte": since}
        if cc_num:
            query["cc_num"] = cc_num
        return self._run(lambda col: list(col.find(query, {"_id": 0}).sort("scored_at", -1).limit(limit)))

    def set_label(self, trans_id, label):
        from pymongo import ReturnDocument

        return self._run(lambda col: col.find_one_and_update(
            {"trans_id": trans_id}, {"$set": {"label": label, "labeled_at": _now()}},
            projection={"_id": 0}, return_document=ReturnDocument.AFTER))


def make_repository(settings) -> Repository:
    if not settings.use_mongo:
        log.warning("DATABASE_URL not set: using in-memory storage (data is lost on restart)")
        return MemoryRepository()
    repo = MongoRepository(settings.database_url, settings.db_name, settings.db_timeout_ms)
    try:
        repo.ensure_indexes()
    except RepositoryUnavailable:
        log.error("MongoDB unreachable at startup; the API will run degraded until it comes back")
    return repo
