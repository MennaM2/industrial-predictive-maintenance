"""Synthetic industrial sensor stream (Dataset C).

EVERYTHING produced here is synthetic. It is NOT real industrial measurement data.
Normal behaviour is a simple physical-looking model; anomalies are *injected* by us,
which means anomaly-detection scores measured on this data are circular (we know what
we injected). Treat results as a pipeline sanity check, not as proof of real-world
performance.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

ANOMALY_TYPES: tuple[str, ...] = ("bearing_wear", "pressure_drop", "overheat", "torque_spike")
TOOL_REPLACEMENT_WEAR_MIN = 240.0
LABEL_SEVERITY_THRESHOLD = 0.5  # an injected episode counts as anomalous once its ramp >= 50%


@dataclass
class _Episode:
    kind: str
    length: int
    ramp: int
    age: int = 0

    @property
    def severity(self) -> float:
        return min(1.0, (self.age + 1) / self.ramp)


class MachineSimulator:
    """Generates one reading per ``step()`` for a single machine (stateful)."""

    def __init__(
        self,
        machine_id: str,
        product_type: str = "M",
        seed: int = 0,
        anomaly_probability: float = 0.0,
        start_time: datetime | None = None,
        interval_seconds: float = 1.0,
        live_timestamps: bool = False,
    ) -> None:
        self.machine_id = machine_id
        self.product_type = product_type
        self.anomaly_probability = anomaly_probability
        self.interval_seconds = interval_seconds
        self.live_timestamps = live_timestamps
        self._rng = np.random.default_rng(seed)
        self._start = start_time or datetime(2026, 1, 1, tzinfo=timezone.utc)
        self.cycle = 0
        self.tool_wear = float(self._rng.uniform(0, 100))
        self._base_rpm = float(self._rng.normal(1500, 40))
        self._base_torque = float(self._rng.normal(40, 3))
        self._episode: _Episode | None = None
        self.last_truth: dict = {"is_anomaly": 0, "anomaly_type": "none"}

    def _maybe_start_episode(self) -> None:
        if self._episode is None and self._rng.random() < self.anomaly_probability:
            length = int(self._rng.integers(30, 80))
            self._episode = _Episode(
                kind=str(self._rng.choice(ANOMALY_TYPES)),
                length=length,
                ramp=max(5, length // 3),
            )

    def step(self) -> dict:
        self.cycle += 1
        rng = self._rng
        self.tool_wear += float(rng.uniform(0.5, 1.5))
        if self.tool_wear >= TOOL_REPLACEMENT_WEAR_MIN:
            self.tool_wear = 0.0  # tool replaced

        air = 300.0 + 1.5 * np.sin(self.cycle / 50.0) + rng.normal(0, 0.3)
        process = air + 10.0 + rng.normal(0, 0.5)
        rpm = self._base_rpm + rng.normal(0, 60)
        torque = max(5.0, self._base_torque + rng.normal(0, 4))
        vibration = 1.0 + 0.0006 * rpm + 0.003 * self.tool_wear + rng.normal(0, 0.12)
        pressure = 6.0 + rng.normal(0, 0.15)

        self._maybe_start_episode()
        truth = {"is_anomaly": 0, "anomaly_type": "none"}
        if self._episode is not None:
            ep = self._episode
            severity = ep.severity
            if ep.kind == "bearing_wear":
                vibration += 1.2 * severity
            elif ep.kind == "pressure_drop":
                pressure -= 1.5 * severity
            elif ep.kind == "overheat":
                process += 10.0 * severity
            elif ep.kind == "torque_spike":
                torque += 25.0 * severity
            if severity >= LABEL_SEVERITY_THRESHOLD:
                truth = {"is_anomaly": 1, "anomaly_type": ep.kind}
            ep.age += 1
            if ep.age >= ep.length:
                self._episode = None
        self.last_truth = truth

        if self.live_timestamps:
            timestamp = datetime.now(timezone.utc)
        else:
            timestamp = self._start + timedelta(seconds=self.interval_seconds * self.cycle)
        return {
            "machine_id": self.machine_id,
            "cycle": self.cycle,
            "timestamp": timestamp.isoformat(),
            "product_type": self.product_type,
            "air_temperature_k": round(float(air), 3),
            "process_temperature_k": round(float(process), 3),
            "rotational_speed_rpm": round(float(rpm), 1),
            "torque_nm": round(float(torque), 3),
            "tool_wear_min": round(float(self.tool_wear), 2),
            "vibration_mm_s": round(float(max(vibration, 0.0)), 4),
            "pressure_bar": round(float(max(pressure, 0.0)), 4),
        }


def generate_stream(
    n_machines: int,
    cycles_per_machine: int,
    seed: int,
    anomaly_probability: float = 0.0,
    first_machine_index: int = 1,
) -> pd.DataFrame:
    """Generate a full synthetic dataset. Ground-truth labels are in ``is_anomaly``
    / ``anomaly_type`` (evaluation only; never published to the live pipeline)."""
    rows: list[dict] = []
    type_rng = np.random.default_rng(seed)
    for offset in range(n_machines):
        index = first_machine_index + offset
        simulator = MachineSimulator(
            machine_id=f"M{index:03d}",
            product_type=str(type_rng.choice(["L", "M", "H"], p=[0.6, 0.3, 0.1])),
            seed=seed * 1000 + index,
            anomaly_probability=anomaly_probability,
        )
        for _ in range(cycles_per_machine):
            reading = simulator.step()
            reading.update(simulator.last_truth)
            rows.append(reading)
    return pd.DataFrame(rows)
