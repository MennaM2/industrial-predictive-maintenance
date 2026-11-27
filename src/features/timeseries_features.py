"""Time-series feature engineering.

Every function uses only PAST and CURRENT observations (rolling windows are
trailing, lags use positive shifts). Nothing looks into the future, and all
operations are done per machine (``group_col``) so machines never leak into each other.
Data must be sorted by time within each group.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _trailing_slope(values: np.ndarray) -> float:
    x = np.arange(len(values), dtype=float)
    return float(np.polyfit(x, values, 1)[0])


def add_rolling_features(
    df: pd.DataFrame,
    columns: list[str],
    window: int,
    group_col: str = "machine_id",
    stats: tuple[str, ...] = ("mean", "std"),
) -> pd.DataFrame:
    """Trailing rolling statistics: mean, std, min, max. Column: ``{col}_roll_{stat}_{window}``."""
    allowed = {"mean", "std", "min", "max"}
    if not set(stats) <= allowed:
        raise ValueError(f"stats must be a subset of {allowed}")
    out = df.copy()
    for column in columns:
        grouped = out.groupby(group_col, sort=False)[column]
        for stat in stats:
            values = grouped.transform(
                lambda s, st=stat: getattr(s.rolling(window, min_periods=1), st)()
            )
            if stat == "std":
                values = values.fillna(0.0)  # std of a single observation
            out[f"{column}_roll_{stat}_{window}"] = values
    return out


def add_lag_features(
    df: pd.DataFrame, columns: list[str], lags: list[int], group_col: str = "machine_id"
) -> pd.DataFrame:
    """Lagged values. Column: ``{col}_lag_{k}``. First k rows of each group are NaN."""
    if any(k <= 0 for k in lags):
        raise ValueError("Lags must be positive (negative lags would use the future).")
    out = df.copy()
    for column in columns:
        grouped = out.groupby(group_col, sort=False)[column]
        for lag in lags:
            out[f"{column}_lag_{lag}"] = grouped.shift(lag)
    return out


def add_diff_features(
    df: pd.DataFrame, columns: list[str], periods: int = 1, group_col: str = "machine_id"
) -> pd.DataFrame:
    """Rate of change: x_t - x_{t-periods}. Column: ``{col}_diff_{periods}``."""
    if periods <= 0:
        raise ValueError("periods must be positive.")
    out = df.copy()
    for column in columns:
        grouped = out.groupby(group_col, sort=False)[column]
        out[f"{column}_diff_{periods}"] = grouped.diff(periods).fillna(0.0)
    return out


def add_trend_features(
    df: pd.DataFrame, columns: list[str], window: int, group_col: str = "machine_id"
) -> pd.DataFrame:
    """Slope of a trailing linear fit. Column: ``{col}_trend_{window}``."""
    out = df.copy()
    for column in columns:
        grouped = out.groupby(group_col, sort=False)[column]
        out[f"{column}_trend_{window}"] = grouped.transform(
            lambda s: s.rolling(window, min_periods=2).apply(_trailing_slope, raw=True)
        ).fillna(0.0)
    return out


def anomaly_feature_names(sensors: list[str], window: int) -> list[str]:
    """Names (and order) of the features used by the anomaly detectors."""
    names = list(sensors)
    names += [f"{s}_roll_mean_{window}" for s in sensors]
    return names


def build_anomaly_features(
    df: pd.DataFrame, sensors: list[str], window: int, group_col: str = "machine_id"
) -> pd.DataFrame:
    """Raw sensors + trailing rolling mean per machine (captures both spikes and sustained shifts)."""
    out = add_rolling_features(df, sensors, window, group_col, stats=("mean",))
    return out[anomaly_feature_names(sensors, window)].astype(float)
