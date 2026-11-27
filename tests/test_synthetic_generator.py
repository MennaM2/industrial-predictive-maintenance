import numpy as np

from src.data.synthetic_generator import MachineSimulator, generate_stream


def test_stream_is_reproducible_and_has_expected_columns():
    a = generate_stream(2, 50, seed=1, anomaly_probability=0.05)
    b = generate_stream(2, 50, seed=1, anomaly_probability=0.05)
    assert a.equals(b)
    assert {"machine_id", "cycle", "vibration_mm_s", "pressure_bar", "is_anomaly"} <= set(a.columns)
    assert len(a) == 100


def test_no_anomalies_when_probability_is_zero():
    df = generate_stream(2, 300, seed=2, anomaly_probability=0.0)
    assert df["is_anomaly"].sum() == 0


def test_injected_anomalies_shift_the_affected_sensor():
    df = generate_stream(6, 800, seed=5, anomaly_probability=0.01)
    normal, bad = df[df.is_anomaly == 0], df[df.anomaly_type == "bearing_wear"]
    if len(bad):
        assert bad["vibration_mm_s"].mean() > normal["vibration_mm_s"].mean()
    assert df["is_anomaly"].sum() > 0


def test_values_are_physically_sane():
    df = generate_stream(1, 500, seed=7)
    assert df["tool_wear_min"].between(0, 260).all()
    assert df["pressure_bar"].gt(0).all() and df["torque_nm"].ge(5).all()
    assert np.isfinite(df.select_dtypes("number").to_numpy()).all()


def test_simulator_step_is_stateful():
    sim = MachineSimulator("M001", seed=1)
    assert [sim.step()["cycle"] for _ in range(3)] == [1, 2, 3]
