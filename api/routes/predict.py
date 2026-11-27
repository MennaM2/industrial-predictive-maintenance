from __future__ import annotations

from fastapi import APIRouter, Depends

from api.dependencies import get_db_path, get_service
from api.schemas import PredictionResponse
from database import repository
from src.data.validation import SensorReading
from src.models.predict import PredictiveMaintenanceService

router = APIRouter(tags=["prediction"])


@router.post("/predict", response_model=PredictionResponse)
def predict(
    reading: SensorReading,
    service: PredictiveMaintenanceService = Depends(get_service),
    db_path=Depends(get_db_path),
) -> PredictionResponse:
    """Assess one sensor reading, store it, and return risk, anomaly and recommendation."""
    payload = reading.model_dump(mode="json")
    assessment = service.assess(payload)
    prediction_id = repository.save_assessment(db_path, payload, assessment, source="api")
    return PredictionResponse(
        machine_id=reading.machine_id, cycle=reading.cycle, prediction_id=prediction_id,
        **assessment,
    )
