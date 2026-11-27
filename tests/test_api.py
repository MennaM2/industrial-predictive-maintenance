import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from api.main import create_app  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.models.train_anomaly import run_training as train_anomaly  # noqa: E402
from src.models.train_failure import run_training as train_failure  # noqa: E402
from tests.conftest import simulated_readings  # noqa: E402
from tests.test_training_pipelines import _reading  # noqa: E402


@pytest.fixture
def client(ai4i_frame, tmp_path):
    settings = get_settings()
    models = tmp_path / "models"
    train_failure(ai4i_frame, settings, models, tmp_path / "art",
                  model_names=("logistic_regression", "random_forest"),
                  use_mlflow=False, compute_shap=False)
    train_anomaly(settings, models, tmp_path / "art", include_autoencoder=False,
                  use_mlflow=False, cycles_override=400)
    app = create_app(settings, db_path=tmp_path / "api.db", models_dir=models)
    return TestClient(app)


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["failure_model_available"]


def test_predict_store_and_query(client):
    readings = simulated_readings(12)
    for reading in readings[:11]:
        assert client.post("/predict", json=reading).status_code == 200
    spike = client.post("/predict", json={**readings[11], "vibration_mm_s": 9.0, "pressure_bar": 1.5})
    assert spike.json()["action"] == "Immediate Inspection"
    assert len(client.get("/machines").json()) == 1
    detail = client.get("/machines/M001").json()
    assert detail["latest"]["cycle"] == 12 and len(detail["history"]) == 12
    assert client.get("/machines/NOPE").status_code == 404
    assert len(client.get("/anomalies").json()) >= 1
    assert client.get("/maintenance").json()[0]["machine_id"] == "M001"
    assert len(client.get("/predictions", params={"limit": 5}).json()) == 5


def test_invalid_payload_is_rejected(client):
    assert client.post("/predict", json=_reading(air_temperature_k=999)).status_code == 422


def test_predict_without_models_returns_503(tmp_path):
    app = create_app(get_settings(), db_path=tmp_path / "x.db", models_dir=tmp_path / "none")
    response = TestClient(app).post("/predict", json=_reading())
    assert response.status_code == 503
