import numpy as np
import pandas as pd

from src.preprocessing.cmapss_prep import add_rul_labels, select_informative_sensors, split_engines
from src.preprocessing.windowing import (
    build_training_windows,
    last_window_per_group,
    make_windows,
    pad_to_window,
    window_summary_features,
)


def _engines() -> pd.DataFrame:
    rows = []
    for unit, length in ((1, 12), (2, 8)):
        for cycle in range(1, length + 1):
            rows.append({"unit": unit, "cycle": cycle, "s_1": float(cycle), "s_2": 5.0})
    return pd.DataFrame(rows)


def test_make_windows_shape_and_content():
    values = np.arange(10, dtype=np.float32).reshape(10, 1)
    windows = make_windows(values, 4)
    assert windows.shape == (7, 4, 1)
    assert windows[0, :, 0].tolist() == [0, 1, 2, 3]
    assert make_windows(values[:3], 4).shape[0] == 0


def test_training_windows_never_cross_engines_and_label_is_last_row():
    df = add_rul_labels(_engines(), clip=125)
    x, y, groups = build_training_windows(df, ["s_1"], "rul", window=5)
    assert x.shape[0] == (12 - 5 + 1) + (8 - 5 + 1)
    for window, target, unit in zip(x, y, groups, strict=True):
        last_cycle = window[-1, 0]
        assert target == df[df.unit == unit]["cycle"].max() - last_cycle


def test_rul_labels_and_clipping():
    df = add_rul_labels(_engines(), clip=5)
    assert df[df.unit == 1]["rul"].iloc[0] == 11
    assert df[df.unit == 1]["rul_clipped"].iloc[0] == 5
    assert df[df.unit == 1]["rul"].iloc[-1] == 0


def test_last_window_pads_short_engines():
    windows, ids = last_window_per_group(_engines(), ["s_1"], window=10)
    assert windows.shape == (2, 10, 1)
    assert windows[1, 0, 0] == 1.0 and windows[1, -1, 0] == 8.0  # padded with first row


def test_pad_and_summary_features():
    padded = pad_to_window(np.array([[1.0], [2.0]]), 4)
    assert padded.shape == (4, 1)
    summary = window_summary_features(np.arange(8, dtype=np.float32).reshape(1, 8, 1))
    assert summary.shape == (1, 4)
    assert summary[0, 3] == np.float32(1.0)  # slope of 0..7 is 1


def test_sensor_selection_and_engine_split_have_no_overlap():
    kept = select_informative_sensors(_engines(), ["s_1", "s_2"], min_std=0.01)
    assert kept == ["s_1"]
    train_units, val_units = split_engines(np.arange(1, 101), 0.2, seed=1)
    assert set(train_units).isdisjoint(val_units) and len(val_units) == 20
