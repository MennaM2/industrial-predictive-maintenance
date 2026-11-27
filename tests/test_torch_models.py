import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.data.schema import ANOMALY_SENSORS  # noqa: E402
from src.data.synthetic_generator import generate_stream  # noqa: E402
from src.features.timeseries_features import build_anomaly_features  # noqa: E402
from src.models.anomaly_autoencoder import AutoencoderDetector  # noqa: E402
from src.models.rul_lstm import build_rul_network, fit_lstm, predict_lstm  # noqa: E402


def test_autoencoder_scores_anomalies_higher_and_roundtrips(tmp_path):
    normal = build_anomaly_features(generate_stream(3, 300, 1), ANOMALY_SENSORS, 10)
    val = build_anomaly_features(generate_stream(1, 300, 2), ANOMALY_SENSORS, 10)
    detector = AutoencoderDetector(seed=0).fit(normal, val, epochs=15, patience=5)
    corrupted = val.copy()
    corrupted["vibration_mm_s"] += 5.0
    assert detector.score(corrupted).mean() > detector.score(val).mean()
    detector.save(tmp_path)
    reloaded = AutoencoderDetector.load(tmp_path)
    np.testing.assert_allclose(detector.score(val), reloaded.score(val), rtol=1e-4)


def test_lstm_learns_a_simple_signal():
    rng = np.random.default_rng(0)
    x = rng.random((400, 10, 3)).astype(np.float32)
    y = x[:, -1, 0].astype(np.float32)  # target = last value of feature 0
    network = build_rul_network(3, 16, 1, 0.0)
    fit_lstm(network, x[:320], y[:320], x[320:], y[320:], epochs=25, batch_size=64,
             learning_rate=0.01, patience=10, device="cpu", seed=0)
    prediction = predict_lstm(network, x[320:], "cpu")
    assert np.mean(np.abs(prediction - y[320:])) < np.mean(np.abs(y[320:] - y[320:].mean()))
