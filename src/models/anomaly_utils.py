"""Shared helpers for the anomaly detectors: severity and per-sensor attribution."""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def compute_severity(score: float, threshold: float, normal_median: float) -> float:
    """Scale-free severity: 0 at the typical normal score, 1 exactly at the threshold,
    2 means twice as far from normal as the threshold is."""
    denominator = max(threshold - normal_median, 1e-12)
    return float((score - normal_median) / denominator)


def threshold_from_normal_scores(normal_scores: np.ndarray, percentile: float) -> dict[str, float]:
    """Threshold = percentile of scores on held-out NORMAL data (so false-alarm rate on
    normal data is roughly 100 - percentile percent)."""
    return {
        "threshold": float(np.percentile(normal_scores, percentile)),
        "normal_median": float(np.median(normal_scores)),
    }


class FeatureProfile:
    """Mean/std of each feature on normal training data, used for z-score attribution."""

    def __init__(self) -> None:
        self.mean: pd.Series | None = None
        self.std: pd.Series | None = None

    def fit(self, x_normal: pd.DataFrame) -> FeatureProfile:
        self.mean = x_normal.mean()
        self.std = x_normal.std().replace(0.0, 1.0).fillna(1.0)
        return self

    def z_scores(self, x: pd.DataFrame) -> pd.DataFrame:
        return ((x - self.mean) / self.std).abs()


def sensor_contributions(
    feature_scores: Mapping[str, float],
    sensors: list[str],
    top_k: int = 3,
) -> list[dict]:
    """Aggregate per-feature scores to sensors (max over a sensor's derived features).

    Feature names start with the sensor name (e.g. ``vibration_mm_s_roll_mean_10``).
    The longest matching sensor prefix wins.
    """
    by_sensor: dict[str, float] = {}
    for feature, score in feature_scores.items():
        matches = [s for s in sensors if feature == s or feature.startswith(f"{s}_")]
        if not matches:
            continue
        sensor = max(matches, key=len)
        by_sensor[sensor] = max(by_sensor.get(sensor, 0.0), float(score))
    ranked = sorted(by_sensor.items(), key=lambda item: -item[1])[:top_k]
    return [{"sensor": s, "contribution": round(v, 3)} for s, v in ranked]
