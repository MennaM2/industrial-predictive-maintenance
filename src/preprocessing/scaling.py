"""Scaling helpers. A scaler must always be fitted on TRAINING data only."""
from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.preprocessing import MinMaxScaler, StandardScaler


def fit_scaler(train_df: pd.DataFrame, columns: list[str], kind: str = "minmax") -> BaseEstimator:
    """Fit a scaler on the training dataframe only."""
    scalers = {"minmax": MinMaxScaler, "standard": StandardScaler}
    if kind not in scalers:
        raise ValueError(f"Unknown scaler kind: {kind}")
    return scalers[kind]().fit(train_df[columns])


def apply_scaler(df: pd.DataFrame, columns: list[str], scaler: BaseEstimator) -> pd.DataFrame:
    """Return a copy of df with ``columns`` transformed by an already-fitted scaler."""
    scaled = df.copy()
    scaled[columns] = scaler.transform(df[columns])
    return scaled
