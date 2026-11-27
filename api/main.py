"""FastAPI application.  Run: uvicorn api.main:create_app --factory --reload"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI

from api.routes import machines, monitoring, predict, system
from database.connection import init_db
from src.config import Settings, get_settings
from src.logging_setup import setup_logging
from src.models.predict import PredictiveMaintenanceService


def create_app(
    settings: Settings | None = None,
    db_path: Path | None = None,
    models_dir: Path | None = None,
    service_factory: Callable[[], PredictiveMaintenanceService] | None = None,
) -> FastAPI:
    """Application factory (arguments let tests inject a temp DB and models folder)."""
    settings = settings or get_settings()
    setup_logging(settings.logging.level)
    app = FastAPI(
        title="Industrial Predictive Maintenance API",
        description="Simulated industrial monitoring. Not connected to real equipment.",
        version=system.API_VERSION,
    )
    app.state.settings = settings
    app.state.db_path = db_path or settings.paths.database
    app.state.models_dir = models_dir or settings.paths.models
    app.state.service = None
    app.state.service_factory = service_factory or (
        lambda: PredictiveMaintenanceService(settings, app.state.models_dir)
    )
    init_db(app.state.db_path)
    for module in (system, machines, predict, monitoring):
        app.include_router(module.router)
    return app

