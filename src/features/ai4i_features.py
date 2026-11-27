"""AI4I feature engineering for failure classification.

AI4I rows are independent snapshots (no time dimension), so features are computed
row-wise. They encode the physical failure mechanisms described in the dataset
documentation (heat dissipation, power, overstrain).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import AI4I_NUMERIC_FEATURES

PRODUCT_TYPE_ORDER: dict[str, int] = {"L": 0, "M": 1, "H": 2}

ENGINEERED_FEATURES: list[str] = [
    "temperature_difference_k",
    "mechanical_power_w",
    "torque_wear_product",
]

FEATURE_SETS: dict[str, list[str]] = {
    "baseline": ["product_type_encoded", *AI4I_NUMERIC_FEATURES],
    "engineered": ["product_type_encoded", *AI4I_NUMERIC_FEATURES, *ENGINEERED_FEATURES],
}

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "product_type_encoded": "product quality variant (L=0, M=1, H=2)",
    "air_temperature_k": "air temperature",
    "process_temperature_k": "process temperature",
    "rotational_speed_rpm": "rotational speed",
    "torque_nm": "torque",
    "tool_wear_min": "tool wear",
    "temperature_difference_k": "process minus air temperature (heat dissipation)",
    "mechanical_power_w": "mechanical power (torque x angular speed)",
    "torque_wear_product": "torque x tool wear (overstrain indicator)",
}


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with encoded product type and general physics features added."""
    out = df.copy()
    out["product_type_encoded"] = out["product_type"].map(PRODUCT_TYPE_ORDER)
    if out["product_type_encoded"].isna().any():
        raise ValueError("Unknown product_type values (expected L, M or H).")
    out["temperature_difference_k"] = out["process_temperature_k"] - out["air_temperature_k"]
    angular_speed = out["rotational_speed_rpm"] * 2.0 * np.pi / 60.0
    out["mechanical_power_w"] = out["torque_nm"] * angular_speed
    out["torque_wear_product"] = out["torque_nm"] * out["tool_wear_min"]
    return out


def build_failure_features(df: pd.DataFrame, feature_set: str = "engineered") -> pd.DataFrame:
    """Build the model input matrix for the requested feature set."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"Unknown feature set '{feature_set}'. Options: {list(FEATURE_SETS)}")
    return add_engineered_features(df)[FEATURE_SETS[feature_set]].astype(float)