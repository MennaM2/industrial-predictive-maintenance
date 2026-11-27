from __future__ import annotations

from fastapi import APIRouter, Request

from api.schemas import HealthResponse
from database.connection import get_connection
from src.models.predict import models_available

router = APIRouter(tags=["system"])
API_VERSION = "1.0.0"


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    state = request.app.state
    try:
        with get_connection(state.db_path) as connection:
            connection.execute("SELECT 1")
        database_ok = True
    except Exception:  # noqa: BLE001 - health must never raise
        database_ok = False
    status = models_available(state.models_dir)
    return HealthResponse(
        status="ok" if database_ok else "degraded",
        database=database_ok,
        failure_model_available=status["failure_model"],
        anomaly_model_available=status["anomaly_model"],
        version=API_VERSION,
    )
