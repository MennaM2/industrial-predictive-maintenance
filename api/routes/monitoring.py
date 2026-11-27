from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from api.dependencies import get_db_path
from api.schemas import PredictionRecord
from database import repository

router = APIRouter(tags=["monitoring"])


@router.get("/anomalies", response_model=list[PredictionRecord])
def anomalies(
    limit: int = Query(100, ge=1, le=2000), machine_id: str | None = None,
    db_path=Depends(get_db_path),
) -> list[dict]:
    """Readings flagged as anomalous (an anomaly is NOT a confirmed failure)."""
    return repository.get_anomalies(db_path, limit, machine_id)


@router.get("/maintenance", response_model=list[PredictionRecord])
def maintenance(db_path=Depends(get_db_path)) -> list[dict]:
    """Machines that currently need action, most urgent first."""
    return repository.get_maintenance_queue(db_path)


@router.get("/predictions", response_model=list[PredictionRecord])
def prediction_history(
    limit: int = Query(200, ge=1, le=5000), machine_id: str | None = None,
    db_path=Depends(get_db_path),
) -> list[dict]:
    """Historical prediction records (newest first)."""
    return repository.get_prediction_history(db_path, limit, machine_id)
