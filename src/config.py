"""Central, validated project configuration.

Every path is resolved relative to the project root (derived from this file's
location), so nothing is hardcoded to a specific machine. Defaults live in the
models below; ``configs/config.yaml`` overrides them.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, field_validator

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH: Path = PROJECT_ROOT / "configs" / "config.yaml"


class ProjectConfig(BaseModel):
    name: str
    seed: int = 42


class PathsConfig(BaseModel):
    raw_data: Path
    interim_data: Path
    processed_data: Path
    synthetic_data: Path
    models: Path
    artifacts: Path
    mlruns: Path
    database: Path

    @field_validator("*")
    @classmethod
    def _make_absolute(cls, value: Path) -> Path:
        return value if value.is_absolute() else PROJECT_ROOT / value


class LoggingConfig(BaseModel):
    level: str = "INFO"


class RandomForestConfig(BaseModel):
    n_estimators: int = 300
    max_depth: int = 12
    min_samples_leaf: int = 2


class XGBoostConfig(BaseModel):
    n_estimators: int = 300
    max_depth: int = 4
    learning_rate: float = 0.05
    subsample: float = 0.8
    colsample_bytree: float = 0.8


class Ai4iConfig(BaseModel):
    filename: str = "ai4i2020.csv"
    test_size: float = 0.2
    val_size: float = 0.2
    threshold_beta: float = 2.0
    medium_recall_target: float = 0.95
    random_forest: RandomForestConfig = RandomForestConfig()
    xgboost: XGBoostConfig = XGBoostConfig()


class CmapssConfig(BaseModel):
    subset: str = "FD001"
    window_size: int = 30
    rul_clip: int = 125
    near_term_horizon: int = 30
    val_engine_fraction: float = 0.2
    min_sensor_std: float = 0.01
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.2
    epochs: int = 40
    batch_size: int = 256
    learning_rate: float = 0.001
    patience: int = 6


class SyntheticConfig(BaseModel):
    n_train_machines: int = 8
    n_val_machines: int = 3
    n_test_machines: int = 5
    cycles_per_machine: int = 1500
    anomaly_probability: float = 0.002


class IsolationForestConfig(BaseModel):
    n_estimators: int = 300
    max_samples: float | int = 0.85
    max_features: float | int = 0.2


class AutoencoderConfig(BaseModel):
    hidden_size: int = 16
    bottleneck_size: int = 4
    epochs: int = 60
    batch_size: int = 256
    learning_rate: float = 0.001
    patience: int = 8


class AnomalyConfig(BaseModel):
    rolling_window: int = 10
    threshold_percentile: float = 98.0
    critical_severity: float = 1.5
    primary_detector: str = "isolation_forest"
    isolation_forest: IsolationForestConfig = IsolationForestConfig()
    autoencoder: AutoencoderConfig = AutoencoderConfig()


class SimulationConfig(BaseModel):
    n_machines: int = 6
    interval_seconds: float = 2.0
    anomaly_probability: float = 0.01
    mqtt_host: str = "localhost"
    mqtt_port: int = 1883
    mqtt_topic_prefix: str = "plant/line1"
    modbus_host: str = "127.0.0.1"
    modbus_port: int = 5020


class ApiConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000


class Settings(BaseModel):
    project: ProjectConfig
    paths: PathsConfig
    logging: LoggingConfig = LoggingConfig()
    ai4i: Ai4iConfig = Ai4iConfig()
    cmapss: CmapssConfig = CmapssConfig()
    synthetic: SyntheticConfig = SyntheticConfig()
    anomaly: AnomalyConfig = AnomalyConfig()
    simulation: SimulationConfig = SimulationConfig()
    api: ApiConfig = ApiConfig()


@lru_cache(maxsize=1)
def get_settings(config_path: Path = DEFAULT_CONFIG_PATH) -> Settings:
    """Load and validate the YAML config. Cached so it is read only once."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as file:
        raw_config = yaml.safe_load(file)
    return Settings(**raw_config)
