"""FastAPI dependencies: hand each route the objects created once at startup."""
from typing import Annotated

from fastapi import Depends, Request

from api.repository import Repository
from api.service import Scorer


def get_repo(request: Request) -> Repository:
    return request.app.state.repo


def get_scorer(request: Request) -> Scorer:
    return request.app.state.scorer


# Use these as type hints in routes, e.g.  def route(repo: RepoDep): ...
RepoDep = Annotated[Repository, Depends(get_repo)]
ScorerDep = Annotated[Scorer, Depends(get_scorer)]
