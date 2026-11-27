"""Fleet of simulated machines shared by the MQTT publisher, the Modbus server and the
direct pipeline. Everything is SYNTHETIC: there is no connection to real equipment."""
from __future__ import annotations

import numpy as np

from src.data.synthetic_generator import MachineSimulator


def build_fleet(
    n_machines: int, seed: int, anomaly_probability: float, interval_seconds: float = 1.0
) -> list[MachineSimulator]:
    """Deterministic fleet: the same seed always gives the same machine ids and product types."""
    rng = np.random.default_rng(seed)
    types = rng.choice(["L", "M", "H"], size=n_machines, p=[0.6, 0.3, 0.1])
    return [
        MachineSimulator(
            machine_id=f"M{index + 1:03d}",
            product_type=str(types[index]),
            seed=seed * 1000 + index,
            anomaly_probability=anomaly_probability,
            interval_seconds=interval_seconds,
            live_timestamps=True,
        )
        for index in range(n_machines)
    ]


def product_type_registry(n_machines: int, seed: int) -> dict[str, str]:
    """machine_id -> product type (static metadata that is not carried over Modbus)."""
    return {m.machine_id: m.product_type for m in build_fleet(n_machines, seed, 0.0)}
