"""Pydantic response models (the request model is SensorReading in src.data.validation)."""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class SensorContribution(BaseModel):
    sensor: str
    contribution: float


class ShapContribution(BaseModel):
    feature: str
    value: float
    shap_value: float
    direction: str


class PredictionResponse(BaseModel):
    machine_id: str
    cycle: int
    failure_probability: float
    failure_predicted: bool
    risk_level: str
    anomaly_score: float
    anomaly_severity: float
    is_anomalous: bool
    anomaly_detector: str
    anomalous_sensors: list[SensorContribution]
    shap_contributions: list[ShapContribution]
    action: str
    priority: int
    health_status: str
    rationale: str
    prediction_id: int


class PredictionRecord(BaseModel):
    """A stored prediction joined with its sensor reading."""

    model_config = ConfigDict(extra="allow")
    id: int
    machine_id: str
    timestamp: str
    cycle: int
    failure_probability: float
    risk_level: str
    is_anomalous: bool
    anomaly_score: float
    anomaly_severity: float
    anomalous_sensors: list[SensorContribution]
    shap_contributions: list[ShapContribution]
    action: str
    priority: int
    health_status: str
    rationale: str


class MachineDetail(BaseModel):
    machine_id: str
    latest: PredictionRecord
    history: list[PredictionRecord]


class HealthResponse(BaseModel):
    status: str
    database: bool
    failure_model_available: bool
    anomaly_model_available: bool
    version: str
