import numpy as np
import pandas as pd
import pytest


def make_ai4i_frame(n_rows: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Small AI4I-like frame (snake_case schema) with physics-style failure rules.

    FOR TESTS ONLY: it mimics the schema, not the real data distribution.
    """
    rng = np.random.default_rng(seed)
    air = rng.normal(300, 2, n_rows)
    process = air + 10 + rng.normal(0, 1, n_rows)
    rpm = rng.normal(1538, 179, n_rows)
    torque = np.clip(rng.normal(40, 10, n_rows), 3, None)
    wear = rng.uniform(0, 250, n_rows)
    power = torque * rpm * 2 * np.pi / 60
    failure = (
        ((process - air < 8.6) & (rpm < 1380)) | (power < 3500) | (power > 9000)
        | (wear * torque > 11000)
    ).astype(int)
    return pd.DataFrame({
        "udi": np.arange(1, n_rows + 1),
        "product_id": [f"X{i}" for i in range(n_rows)],
        "product_type": rng.choice(["L", "M", "H"], n_rows, p=[0.6, 0.3, 0.1]),
        "air_temperature_k": air, "process_temperature_k": process,
        "rotational_speed_rpm": rpm, "torque_nm": torque, "tool_wear_min": wear,
        "machine_failure": failure,
    })


@pytest.fixture
def ai4i_frame() -> pd.DataFrame:
    return make_ai4i_frame()


def simulated_readings(n: int, machine_id: str = "M001", seed: int = 1) -> list[dict]:
    """Normal (anomaly-free) readings from the synthetic simulator."""
    from src.data.synthetic_generator import MachineSimulator

    simulator = MachineSimulator(machine_id, "M", seed=seed, anomaly_probability=0.0)
    return [simulator.step() for _ in range(n)]
