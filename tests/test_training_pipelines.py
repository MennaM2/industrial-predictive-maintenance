"""End-to-end training on small synthetic/fake data (no real datasets, no GPU)."""
import json

import joblib
import numpy as np
import pytest

from src.config import get_settings
from src.models.train_anomaly import run_training as train_anomaly
from src.models.train_failure import run_training as train_failure
from src.models.train_failure import split_dataset
from tests.conftest import simulated_readings


def test_split_is_stratified_and_disjoint(ai4i_frame):
    train, val, test = split_dataset(ai4i_frame, 0.2, 0.2, seed=1)
    assert len(train) + len(val) + len(test) == len(ai4i_frame)
    assert set(train.udi).isdisjoint(val.udi) and set(train.udi).isdisjoint(test.udi)
    rates = [d["machine_failure"].mean() for d in (train, val, test)]
    assert max(rates) - min(rates) < 0.03


def test_failure_training_saves_bundle_and_metadata(ai4i_frame, tmp_path):
    settings = get_settings()
    meta = train_failure(
        ai4i_frame, settings, tmp_path / "models", tmp_path / "artifacts",
        model_names=("logistic_regression", "random_forest"),
        use_mlflow=False, compute_shap=False,
    )
    bundle = joblib.load(tmp_path / "models" / "failure_model.joblib")
    assert bundle["feature_set"] in ("baseline", "engineered")
    assert "explainer_model" in bundle
    saved = json.loads((tmp_path / "models" / "failure_meta.json").read_text())
    assert saved["calibrated"] is True
    assert saved["thresholds"]["medium"] <= saved["thresholds"]["decision"]
    assert meta["model_name"] == "random_forest"  # only tree model among candidates
    assert (tmp_path / "artifacts" / "failure_model_comparison.csv").exists()
    # test metrics exist and are valid probabilities/rates
    assert 0.0 <= saved["test_metrics"]["recall"] <= 1.0
    assert 0.0 <= saved["test_metrics"]["pr_auc"] <= 1.0
    assert 0.0 <= saved["test_metrics"]["brier"] <= 1.0


def test_anomaly_training_isolation_forest(tmp_path):
    settings = get_settings()
    meta = train_anomaly(
        settings, tmp_path / "models", tmp_path / "artifacts",
        include_autoencoder=False, use_mlflow=False, cycles_override=400,
    )
    limits = meta["detectors"]["isolation_forest"]
    assert limits["threshold"] > limits["normal_median"]
    metrics = limits["test_metrics"]
    assert metrics["roc_auc"] > 0.6  # detector should beat chance on injected anomalies
    assert limits["episode_metrics"]["n_episodes"] >= 0
    assert (tmp_path / "models" / "anomaly_isolation_forest.joblib").exists()
    assert np.isfinite(metrics["pr_auc"])


@pytest.fixture
def trained_models(ai4i_frame, tmp_path):
    settings = get_settings()
    models = tmp_path / "models"
    train_failure(ai4i_frame, settings, models, tmp_path / "art",
                  model_names=("logistic_regression", "random_forest"),
                  use_mlflow=False, compute_shap=False)
    train_anomaly(settings, models, tmp_path / "art", include_autoencoder=False,
                  use_mlflow=False, cycles_override=400)
    return models


def _reading(**overrides):
    base = dict(machine_id="M001", cycle=1, product_type="M", air_temperature_k=300.0,
                process_temperature_k=310.0, rotational_speed_rpm=1500.0, torque_nm=40.0,
                tool_wear_min=50.0, vibration_mm_s=2.3, pressure_bar=6.0)
    base.update(overrides)
    return base


def test_service_assess_and_critical_anomaly(trained_models):
    from src.models.predict import PredictiveMaintenanceService

    service = PredictiveMaintenanceService(get_settings(), trained_models)
    for reading in simulated_readings(14):
        normal = service.assess(reading)
    assert normal["risk_level"] in ("Low", "Medium", "High")
    assert 0.0 <= normal["failure_probability"] <= 1.0
    assert normal["is_anomalous"] is False
    bad = service.assess({**simulated_readings(15)[-1], "vibration_mm_s": 9.0, "pressure_bar": 1.5})
    assert bad["is_anomalous"] is True
    assert bad["action"] == "Immediate Inspection"
    assert {s["sensor"] for s in bad["anomalous_sensors"]} & {"vibration_mm_s", "pressure_bar"}


def test_service_requires_models(tmp_path):
    from src.models.predict import ModelsNotAvailableError, PredictiveMaintenanceService

    with pytest.raises(ModelsNotAvailableError):
        PredictiveMaintenanceService(get_settings(), tmp_path)


def test_database_roundtrip_and_queries(trained_models, tmp_path):
    from database import repository
    from src.models.predict import PredictiveMaintenanceService

    service = PredictiveMaintenanceService(get_settings(), trained_models)
    db = tmp_path / "test.db"
    for reading in simulated_readings(19):
        repository.save_assessment(db, reading, service.assess(reading))
    for reading in simulated_readings(14, "M002", seed=2):
        service.assess(reading)
    spike = {**simulated_readings(15, "M002", seed=2)[-1], "vibration_mm_s": 9.0, "pressure_bar": 1.5}
    repository.save_assessment(db, spike, service.assess(spike))

    latest = repository.get_latest_status(db)
    assert {r["machine_id"] for r in latest} == {"M001", "M002"}
    assert len(repository.get_machine_history(db, "M001", 10)) == 10
    assert all(r["is_anomalous"] for r in repository.get_anomalies(db))
    queue = repository.get_maintenance_queue(db)
    assert queue and queue[0]["machine_id"] == "M002"
    assert len(repository.get_prediction_history(db, 5)) == 5
