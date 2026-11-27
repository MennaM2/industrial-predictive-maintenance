"""Column names and constants shared across the whole project."""
from __future__ import annotations

PRODUCT_TYPES: tuple[str, ...] = ("L", "M", "H")

# Verified against the UCI AI4I 2020 CSV header (raw name -> project name).
AI4I_RAW_TO_SNAKE: dict[str, str] = {
    "UDI": "udi",
    "Product ID": "product_id",
    "Type": "product_type",
    "Air temperature [K]": "air_temperature_k",
    "Process temperature [K]": "process_temperature_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "machine_failure",
    "TWF": "twf",
    "HDF": "hdf",
    "PWF": "pwf",
    "OSF": "osf",
    "RNF": "rnf",
}

AI4I_ID_COLUMNS: list[str] = ["udi", "product_id"]
# Failure-mode flags: they are the *causes* of the label, so using them as
# features is target leakage.
AI4I_LEAKAGE_COLUMNS: list[str] = ["twf", "hdf", "pwf", "osf", "rnf"]
AI4I_TARGET: str = "machine_failure"
AI4I_NUMERIC_FEATURES: list[str] = [
    "air_temperature_k",
    "process_temperature_k",
    "rotational_speed_rpm",
    "torque_nm",
    "tool_wear_min",
]

# Inputs required by the failure model at inference time.
FAILURE_INPUT_COLUMNS: list[str] = ["product_type", *AI4I_NUMERIC_FEATURES]

# Synthetic stream: vibration and pressure do NOT exist in AI4I. They are
# invented here and used only by the anomaly module and the dashboard.
SYNTHETIC_ONLY_COLUMNS: list[str] = ["vibration_mm_s", "pressure_bar"]
STREAM_SENSOR_COLUMNS: list[str] = [*AI4I_NUMERIC_FEATURES, *SYNTHETIC_ONLY_COLUMNS]
ANOMALY_SENSORS: list[str] = [
    "process_temperature_k",
    "vibration_mm_s",
    "pressure_bar",
    "rotational_speed_rpm",
    "torque_nm",
]

# NASA C-MAPSS: 1 unit id, 1 cycle, 3 operating settings, 21 sensors.
CMAPSS_COLUMNS: list[str] = (
    ["unit", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"s_{i}" for i in range(1, 22)]
)
CMAPSS_SENSOR_COLUMNS: list[str] = [f"s_{i}" for i in range(1, 22)]
CMAPSS_SETTING_COLUMNS: list[str] = [f"setting_{i}" for i in range(1, 4)]
