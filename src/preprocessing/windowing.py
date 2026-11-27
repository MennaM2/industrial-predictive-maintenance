"""Sliding-window utilities for time-series models (C-MAPSS)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def make_windows(values: np.ndarray, window: int) -> np.ndarray:
    """Return all length-``window`` windows of a (T, F) array as (T-window+1, window, F).

    Window i covers rows i .. i+window-1, so it contains only past + current rows
    relative to its last row.
    """
    if values.shape[0] < window:
        return np.empty((0, window, values.shape[1]), dtype=values.dtype)
    return sliding_window_view(values, window, axis=0).transpose(0, 2, 1)


def pad_to_window(values: np.ndarray, window: int) -> np.ndarray:
    """Left-pad a short (T, F) sequence by repeating its first row up to ``window`` rows."""
    if values.shape[0] >= window:
        return values
    padding = np.repeat(values[:1], window - values.shape[0], axis=0)
    return np.concatenate([padding, values], axis=0)


def build_training_windows(
    df: pd.DataFrame,
    feature_columns: list[str],
    target_column: str,
    window: int,
    group_column: str = "unit",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (X, y, groups) where each window is labelled with the target at its last row.

    Windows never cross engine boundaries.
    """
    xs, ys, groups = [], [], []
    for group_id, group in df.groupby(group_column, sort=True):
        group = group.sort_values("cycle")
        windows = make_windows(group[feature_columns].to_numpy(dtype=np.float32), window)
        if len(windows) == 0:
            continue
        targets = group[target_column].to_numpy(dtype=np.float32)[window - 1:]
        xs.append(windows)
        ys.append(targets)
        groups.append(np.full(len(windows), group_id))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(groups)


def last_window_per_group(
    df: pd.DataFrame, feature_columns: list[str], window: int, group_column: str = "unit"
) -> tuple[np.ndarray, np.ndarray]:
    """The final window of every engine (padded if the engine has < window cycles).

    This is how a C-MAPSS test engine is evaluated: predict RUL at its last observed cycle.
    """
    windows, ids = [], []
    for group_id, group in df.groupby(group_column, sort=True):
        values = group.sort_values("cycle")[feature_columns].to_numpy(dtype=np.float32)
        windows.append(pad_to_window(values, window)[-window:])
        ids.append(group_id)
    return np.stack(windows), np.array(ids)


def window_summary_features(windows: np.ndarray) -> np.ndarray:
    """Flatten (n, w, f) windows into (n, 4f): last value, mean, std, linear slope.

    Used by the tree-model baseline so it can be compared fairly against the LSTM.
    """
    n, w, _ = windows.shape
    time_axis = np.arange(w, dtype=np.float32)
    time_centered = time_axis - time_axis.mean()
    slope = (windows * time_centered[None, :, None]).sum(axis=1) / (time_centered**2).sum()
    return np.concatenate(
        [windows[:, -1, :], windows.mean(axis=1), windows.std(axis=1), slope], axis=1
    )
