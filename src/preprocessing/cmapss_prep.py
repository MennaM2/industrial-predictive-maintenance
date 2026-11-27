"""C-MAPSS preprocessing: RUL labels, sensor selection, engine-level splitting."""
from __future__ import annotations

import numpy as np
import pandas as pd


def add_rul_labels(train_df: pd.DataFrame, clip: int) -> pd.DataFrame:
    """RUL = (last cycle of the engine) - (current cycle), then clipped at ``clip``.

    Clipping reflects the "piece-wise linear" assumption: early in life an engine is
    healthy and its exact remaining life is not observable from the sensors.
    """
    out = train_df.copy()
    max_cycle = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = max_cycle - out["cycle"]
    out["rul_clipped"] = out["rul"].clip(upper=clip)
    return out


def select_informative_sensors(train_df: pd.DataFrame, columns: list[str], min_std: float) -> list[str]:
    """Keep sensors whose std on TRAINING data is >= min_std (drops constant sensors)."""
    stds = train_df[columns].std()
    return [c for c in columns if stds[c] >= min_std]


def split_engines(
    units: np.ndarray, val_fraction: float, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Split engine ids (not rows!) into train/validation so no engine appears in both."""
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(np.unique(units))
    n_val = max(1, int(round(len(shuffled) * val_fraction)))
    return np.sort(shuffled[n_val:]), np.sort(shuffled[:n_val])
