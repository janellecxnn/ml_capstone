import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from api.model import DummyModel, Thresholds
from api.repository import MemoryRepository, Repository, RepositoryUnavailable

TX = {
    "trans_id": "t1", "cc_num": "4532000000001234", "trans_time": "2026-12-09T02:14:00",
    "amount": 842.5, "merchant": "m1", "category": "shopping_net",
    "cust_lat": 1.35, "cust_long": 103.82, "merch_lat": 1.29, "merch_long": 103.85,
}


class DownRepository(Repository):
    """Simulates MongoDB being unreachable: every call fails."""

    kind = "mongo"

    def ping(self):
        return False

    def _fail(self, *args, **kwargs):
        raise RepositoryUnavailable("simulated outage")

    insert = get = history = list = set_label = _fail


def make_client(repo):
    return TestClient(create_app(repo=repo, model=DummyModel(), thresholds=Thresholds(review=0.5, block=0.8),
                                 api_key=""))


@pytest.fixture
def repo():
    return MemoryRepository()


@pytest.fixture
def client(repo):
    with make_client(repo) as c:  # "with" runs the startup code
        yield c


@pytest.fixture
def down_client():
    with make_client(DownRepository()) as c:
        yield c
