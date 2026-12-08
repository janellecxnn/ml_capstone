"""FastAPI app. Run locally with:  uvicorn api.main:app --reload"""
import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from api.config import get_settings
from api.metrics import Metrics
from api.model import load_model, load_reference_scores, load_thresholds
from api.repository import Repository, RepositoryUnavailable, make_repository
from api.routes import predict, system, transactions
from api.service import Scorer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def create_app(repo: Repository | None = None, model=None, thresholds=None,
               api_key: str | None = None) -> FastAPI:
    """Build the app. Tests pass in their own repo/model/key; production builds them from settings."""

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
            metrics=Metrics(load_reference_scores(settings.thresholds_path)),
        )
        app.state.api_key = settings.api_key if api_key is None else api_key
        if not app.state.api_key:
            logging.getLogger("api").warning("API_KEY not set: scoring endpoints are open to anyone")
        app.state.started_at = time.time()
        yield

    app = FastAPI(
        title="Fraud Detection API",
        version="1.0.0",
        description="Real-time card fraud scoring: a risk score, a decision (approve / review / block) "
                    "and the top SHAP reasons for each transaction. Usage examples: docs/api.md.",
        lifespan=lifespan,
    )
    # The dashboard calls the API from the server side, but allow browsers too (e.g. a JS client).
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

    @app.exception_handler(RepositoryUnavailable)
    async def db_down(request: Request, exc: RepositoryUnavailable):
        return JSONResponse(status_code=503, content={
            "error": "database_unavailable",
            "detail": "The database can't be reached right now. Try again shortly.",
        })

    @app.exception_handler(Exception)
    async def unexpected(request: Request, exc: Exception):
        # Last line of defence: log the stack trace, return clean JSON, never crash.
        logging.getLogger("api").exception("Unhandled error on %s %s", request.method, request.url.path)
        scorer = getattr(request.app.state, "scorer", None)
        if scorer is not None:
            scorer.metrics.record_error()
        return JSONResponse(status_code=500, content={
            "error": "internal_error",
            "detail": "Something went wrong while handling this request. It has been logged.",
        })

    @app.get("/", include_in_schema=False)
    def root():
        return {"name": "Fraud Detection API", "docs": "/docs", "health": "/health"}

    app.include_router(predict.router)
    app.include_router(transactions.router)
    app.include_router(system.router)
    return app


app = create_app()
