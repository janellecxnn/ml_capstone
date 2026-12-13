"""FastAPI dependencies: hand each route the objects created once at startup, and check the API key."""
import secrets
from typing import Annotated

from fastapi import Depends, HTTPException, Request, Security
from fastapi.security import APIKeyHeader

from api.repository import Repository
from api.service import Scorer

_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False,
                               description="Required when the server has API_KEY set.")


def get_repo(request: Request) -> Repository:
    return request.app.state.repo


def get_scorer(request: Request) -> Scorer:
    return request.app.state.scorer


def require_api_key(request: Request, key: Annotated[str | None, Security(_api_key_header)] = None) -> None:
    """When API_KEY is set, scoring and transaction endpoints need a matching X-API-Key header.
    /health, /metrics and /docs stay open (uptime checks, monitoring, trying the API)."""
    expected = request.app.state.api_key
    if not expected:
        return
    if not key or not secrets.compare_digest(key.encode(), expected.encode()):
        raise HTTPException(401, "Missing or wrong API key: send it in the X-API-Key header.",
                            headers={"WWW-Authenticate": "ApiKey"})


# Use these as type hints in routes, e.g.  def route(repo: RepoDep): ...
RepoDep = Annotated[Repository, Depends(get_repo)]
ScorerDep = Annotated[Scorer, Depends(get_scorer)]
