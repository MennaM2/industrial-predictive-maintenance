from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query

from api.dependencies import get_db_path
from api.schemas import MachineDetail, PredictionRecord
from database import repository

router = APIRouter(prefix="/machines", tags=["machines"])


@router.get("", response_model=list[PredictionRecord])
def list_machines(db_path=Depends(get_db_path)) -> list[dict]:
    """Latest status of every machine seen so far."""
    return repository.get_latest_status(db_path)


@router.get("/{machine_id}", response_model=MachineDetail)
def machine_detail(
    machine_id: str, limit: int = Query(300, ge=1, le=5000), db_path=Depends(get_db_path)
) -> dict:
    history = repository.get_machine_history(db_path, machine_id, limit)
    if not history:
        raise HTTPException(status_code=404, detail=f"Machine '{machine_id}' not found.")
    return {"machine_id": machine_id, "latest": history[-1], "history": history}
