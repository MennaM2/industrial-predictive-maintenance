"""Data validation: schema checks for datasets and the Pydantic sensor-reading model."""
from __future__ import annotations

from datetime import datetime
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field

from src.data.schema import AI4I_RAW_TO_SNAKE, CMAPSS_COLUMNS, PRODUCT_TYPES
from src.logging_setup import get_logger

logger = get_logger(__name__)


class SchemaValidationError(ValueError):
    """Raised when a dataset does not match the expected schema."""


# Physically plausible ranges used only to *flag* suspicious rows (not to drop them).
AI4I_PLAUSIBLE_RANGES: dict[str, tuple[float, float]] = {
    "Air temperature [K]": (250.0, 350.0),
    "Process temperature [K]": (250.0, 360.0),
    "Rotational speed [rpm]": (0.0, 5000.0),
    "Torque [Nm]": (0.0, 200.0),
    "Tool wear [min]": (0.0, 500.0),
}


def validate_ai4i_raw(df: pd.DataFrame) -> dict:
    """Validate the raw AI4I dataframe and return a small report.

    Raises SchemaValidationError for structural problems (missing columns,
    non-binary target, unknown product type). Range problems are only reported.
    """
    missing_columns = [c for c in AI4I_RAW_TO_SNAKE if c not in df.columns]
    if missing_columns:
        raise SchemaValidationError(f"AI4I columns missing: {missing_columns}")

    if not set(df["Machine failure"].dropna().unique()) <= {0, 1}:
        raise SchemaValidationError("'Machine failure' must be binary (0/1).")
    unknown_types = set(df["Type"].dropna().unique()) - set(PRODUCT_TYPES)
    if unknown_types:
        raise SchemaValidationError(f"Unknown product types: {unknown_types}")

    for column in AI4I_PLAUSIBLE_RANGES:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise SchemaValidationError(f"Column '{column}' must be numeric.")

    issues: list[str] = []
    for column, (low, high) in AI4I_PLAUSIBLE_RANGES.items():
        n_out = int(((df[column] < low) | (df[column] > high)).sum())
        if n_out:
            issues.append(f"{column}: {n_out} values outside [{low}, {high}]")

    feature_columns = [c for c in df.columns if c not in ("UDI", "Product ID")]
    report = {
        "n_rows": int(len(df)),
        "n_duplicate_rows": int(df.duplicated(subset=feature_columns).sum()),
        "missing_values": {k: int(v) for k, v in df.isna().sum().items() if v},
        "failure_rate": float(df["Machine failure"].mean()),
        "issues": issues,
    }
    logger.info("AI4I validation report: %s", report)
    return report


def validate_cmapss_frame(df: pd.DataFrame, name: str) -> None:
    """Check that a C-MAPSS dataframe has the documented 26 columns."""
    if list(df.columns) != CMAPSS_COLUMNS:
        raise SchemaValidationError(
            f"{name}: expected {len(CMAPSS_COLUMNS)} columns, got {len(df.columns)}"
        )
    if df.isna().any().any():
        raise SchemaValidationError(f"{name}: contains missing values")


class SensorReading(BaseModel):
    """One telemetry reading (used by the API, MQTT ingestion and Modbus polling).

    Ranges are deliberately wide: they reject corrupt data, not abnormal machines.
    """

    machine_id: str = Field(min_length=1, max_length=32, pattern=r"^[A-Za-z0-9_\-]+$")
    cycle: int = Field(ge=0)
    timestamp: datetime | None = None
    product_type: Literal["L", "M", "H"]
    air_temperature_k: float = Field(ge=250, le=350)
    process_temperature_k: float = Field(ge=250, le=400)
    rotational_speed_rpm: float = Field(ge=0, le=10000)
    torque_nm: float = Field(ge=0, le=500)
    tool_wear_min: float = Field(ge=0, le=1000)
    vibration_mm_s: float = Field(ge=0, le=100)
    pressure_bar: float = Field(ge=0, le=100)
