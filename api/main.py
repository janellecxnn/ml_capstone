"""FastAPI app. Run locally with:  uvicorn api.main:app --reload"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.config import get_settings
from api.model import load_model, load_thresholds
from api.repository import Repository, RepositoryUnavailable, make_repository
from api.routes import predict, system, transactions
from api.service import Scorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(repo: Repository | None = None, model=None, thresholds=None) -> FastAPI:
    """Build the app. Tests pass in their own repo/model; production builds them from settings."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once at startup: load the model and connect to the DB here, never per request.
        settings = get_settings()
        app.state.repo = repo or make_repository(settings)
        app.state.scorer = Scorer(
            repo=app.state.repo,
            model=model or load_model(settings),
            thresholds=thresholds or load_thresholds(settings.thresholds_path),
            history_days=settings.history_days,
        )
        app.state.started_at = time.time()
        yield

    app = FastAPI(title="Fraud Detection API", version="0.2.0", lifespan=lifespan)

    @app.exception_handler(RepositoryUnavailable)
    async def db_down(request: Request, exc: RepositoryUnavailable):
        return JSONResponse(status_code=503, content={
            "error": "database_unavailable",
            "detail": "The database can't be reached right now. Try again shortly.",
        })

    app.include_router(predict.router)
    app.include_router(transactions.router)
    app.include_router(system.router)
    return app


app = create_app()
