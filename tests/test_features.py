import numpy as np
import pandas as pd
import pytest

from src.features.ai4i_features import FEATURE_SETS, build_failure_features
from src.features.timeseries_features import (
    add_diff_features,
    add_lag_features,
    add_rolling_features,
    add_trend_features,
    anomaly_feature_names,
    build_anomaly_features,
)
from tests.conftest import make_ai4i_frame


def _stream(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frames = []
    for machine in ("A", "B"):
        frames.append(pd.DataFrame({"machine_id": machine, "x": rng.normal(size=n)}))
    return pd.concat(frames, ignore_index=True)


def test_failure_feature_sets_and_physics():
    df = make_ai4i_frame(50)
    engineered = build_failure_features(df, "engineered")
    assert list(engineered.columns) == FEATURE_SETS["engineered"]
    expected_power = df["torque_nm"] * df["rotational_speed_rpm"] * 2 * np.pi / 60
    assert np.allclose(engineered["mechanical_power_w"], expected_power)
    assert "twf" not in engineered.columns
    with pytest.raises(ValueError):
        build_failure_features(df, "nonsense")


def test_rolling_features_do_not_use_the_future():
    """Changing values AFTER row t must not change features at rows <= t."""
    df = _stream()
    baseline = add_rolling_features(df, ["x"], 5)
    modified = df.copy()
    cutoff = 30  # inside machine A
    modified.loc[cutoff + 1: 59, "x"] += 1000.0
    changed = add_rolling_features(modified, ["x"], 5)
    cols = [c for c in baseline.columns if c.startswith("x_roll")]
    pd.testing.assert_frame_equal(baseline.loc[:cutoff, cols], changed.loc[:cutoff, cols])


def test_diff_trend_and_lag_use_only_the_past():
    df = _stream()
    modified = df.copy()
    modified.loc[31:59, "x"] += 500.0
    for func, kwargs in ((add_diff_features, {}), (add_trend_features, {"window": 5}),
                         (add_lag_features, {"lags": [1, 3]})):
        a, b = func(df, ["x"], **kwargs), func(modified, ["x"], **kwargs)
        new_cols = [c for c in a.columns if c not in df.columns]
        pd.testing.assert_frame_equal(a.loc[:30, new_cols], b.loc[:30, new_cols])


def test_features_do_not_mix_machines():
    df = _stream()
    out = add_rolling_features(df, ["x"], 5, stats=("mean",))
    first_b = out[out["machine_id"] == "B"].iloc[0]
    assert first_b["x_roll_mean_5"] == pytest.approx(first_b["x"])  # no history from machine A


def test_negative_lags_rejected():
    with pytest.raises(ValueError):
        add_lag_features(_stream(), ["x"], [-1])


def test_buffered_inference_matches_batch_training_features():
    """Features from a rolling buffer (inference) equal the full-history features (training)."""
    from src.data.schema import ANOMALY_SENSORS
    from src.data.synthetic_generator import generate_stream

    df = generate_stream(1, 40, seed=3)
    window = 10
    full = build_anomaly_features(df, ANOMALY_SENSORS, window)
    tail = df.iloc[max(0, 39 - window + 1): 40][["machine_id", *ANOMALY_SENSORS]]
    streamed = build_anomaly_features(tail.reset_index(drop=True), ANOMALY_SENSORS, window)
    assert list(full.columns) == anomaly_feature_names(ANOMALY_SENSORS, window)
    np.testing.assert_allclose(full.iloc[-1].to_numpy(), streamed.iloc[-1].to_numpy(), rtol=1e-9)
