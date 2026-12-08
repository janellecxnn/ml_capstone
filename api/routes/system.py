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
    issues = []
    if db == "down":
        issues.append("database unreachable: predictions are scored without history and not logged")
    if getattr(model, "fallback_reason", None):
        issues.append(f"using the dummy model: {model.fallback_reason}")
    return Health(
        status="degraded" if issues else "ok",
        model_version=model.version,
        model="real" if model.is_real else "dummy",
        db=db,
        uptime_s=round(time.time() - state.started_at),
        issues=issues,
    )


@router.get("/metrics")
def metrics(request: Request):
    """Monitoring since the API started: request count, p50/p95 latency of /predict (ms), flag rate
    and score drift (PSI vs the validation scores) over the last 1,000 predictions, plus a
    per-minute series for the last hour."""
    scorer = request.app.state.scorer
    return {**scorer.metrics.snapshot(), "model_version": scorer.model.version,
            "thresholds": {"review": scorer.thresholds.review, "block": scorer.thresholds.block}}
