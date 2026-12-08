import time

from fastapi import APIRouter, Request

from api.schemas import Health

router = APIRouter(tags=["system"])


@router.get("/health", response_model=Health)
def health(request: Request):
    """Is the API up, which model is loaded, and can it reach the database?"""
    state = request.app.state
    repo, model = state.repo, state.scorer.model
    db = "memory" if repo.kind == "memory" else ("ok" if repo.ping() else "down")
    return Health(
        status="degraded" if db == "down" else "ok",
        model_version=model.version,
        model="real" if model.is_real else "dummy",
        db=db,
        uptime_s=round(time.time() - state.started_at),
    )
