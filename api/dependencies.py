"""FastAPI dependencies: shared state (settings, DB path, lazily loaded model service)."""
from __future__ import annotations

from fastapi import HTTPException, Request

from src.models.predict import ModelsNotAvailableError, PredictiveMaintenanceService


def get_db_path(request: Request):
    return request.app.state.db_path


def get_service(request: Request) -> PredictiveMaintenanceService:
    """Load the model service on first use (the API can start before models exist)."""
    state = request.app.state
    if state.service is None:
        try:
            state.service = state.service_factory()
        except ModelsNotAvailableError as error:
            raise HTTPException(status_code=503, detail=str(error)) from error
    return state.service
