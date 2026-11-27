"""Cleaning steps for AI4I. Row dropping only: no statistics are learned here,
so cleaning cannot leak information between train and test."""
from __future__ import annotations

import pandas as pd

from src.data.schema import AI4I_ID_COLUMNS, AI4I_NUMERIC_FEATURES, AI4I_TARGET
from src.logging_setup import get_logger

logger = get_logger(__name__)


def missing_value_report(df: pd.DataFrame) -> pd.Series:
    """Number of missing values per column (only columns with missing values)."""
    counts = df.isna().sum()
    return counts[counts > 0]


def clean_ai4i(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing values and exact duplicate measurements.

    Identifier columns are ignored when looking for duplicates because UDI is
    unique by construction.
    """
    required = ["product_type", *AI4I_NUMERIC_FEATURES, AI4I_TARGET]
    before = len(df)
    cleaned = df.dropna(subset=required)
    n_missing = before - len(cleaned)
    subset = [c for c in cleaned.columns if c not in AI4I_ID_COLUMNS]
    cleaned = cleaned.drop_duplicates(subset=subset, keep="first")
    n_duplicates = before - n_missing - len(cleaned)
    logger.info(
        "Cleaning: %d rows -> %d (dropped %d with NaN, %d duplicates)",
        before, len(cleaned), n_missing, n_duplicates,
    )
    return cleaned.reset_index(drop=True)


def iqr_outlier_report(df: pd.DataFrame, columns: list[str], k: float = 1.5) -> pd.DataFrame:
    """Count values outside [Q1 - k*IQR, Q3 + k*IQR] per column.

    This is *analysis only*. In predictive maintenance, extreme values are often the
    failures we want to detect, so outliers are NOT removed.
    """
    rows = []
    for column in columns:
        q1, q3 = df[column].quantile([0.25, 0.75])
        iqr = q3 - q1
        low, high = q1 - k * iqr, q3 + k * iqr
        n_out = int(((df[column] < low) | (df[column] > high)).sum())
        rows.append(
            {"column": column, "lower_bound": low, "upper_bound": high,
             "n_outliers": n_out, "pct_outliers": 100.0 * n_out / len(df)}
        )
    return pd.DataFrame(rows)
