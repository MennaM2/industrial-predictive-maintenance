"""Inference service: raw reading -> failure risk + anomaly status + recommendation.

One instance keeps a short rolling buffer per machine, so rolling/diff features are
computed from past + current readings exactly as during training.
"""
from __future__ import annotations

import json
import threading
from collections import deque
from pathlib import Path

import joblib
import pandas as pd

from src.config import Settings, get_settings
from src.data.schema import FAILURE_INPUT_COLUMNS
from src.evaluation.metrics import risk_level
from src.features.ai4i_features import build_failure_features
from src.features.timeseries_features import build_anomaly_features
from src.logging_setup import get_logger
from src.models.anomaly_isolation_forest import IsolationForestDetector
from src.models.anomaly_utils import compute_severity, sensor_contributions
from src.recommendations.rules import recommend

logger = get_logger(__name__)


class ModelsNotAvailableError(RuntimeError):
    """Raised when trained model files are missing."""


def models_available(models_dir: Path) -> dict[str, bool]:
    return {
        "failure_model": (models_dir / "failure_model.joblib").exists()
        and (models_dir / "failure_meta.json").exists(),
        "anomaly_model": (models_dir / "anomaly_isolation_forest.joblib").exists()
        and (models_dir / "anomaly_meta.json").exists(),
    }


class PredictiveMaintenanceService:
    def __init__(self, settings: Settings | None = None, models_dir: Path | None = None) -> None:
        self.settings = settings or get_settings()
        self.models_dir = models_dir or self.settings.paths.models
        status = models_available(self.models_dir)
        if not all(status.values()):
            raise ModelsNotAvailableError(
                f"Trained models missing in {self.models_dir}: {status}. "
                "Run `python -m src.models.train_failure` and `python -m src.models.train_anomaly`."
            )
        bundle = joblib.load(self.models_dir / "failure_model.joblib")
        self._failure_model = bundle["model"]
        self._feature_set: str = bundle["feature_set"]
        self._failure_meta = json.loads((self.models_dir / "failure_meta.json").read_text())
        self._thresholds = self._failure_meta["thresholds"]

        self._anomaly_meta = json.loads((self.models_dir / "anomaly_meta.json").read_text())
        self._sensors: list[str] = self._anomaly_meta["sensors"]
        self._window: int = self._anomaly_meta["rolling_window"]
        self._detectors = {
            "isolation_forest": IsolationForestDetector.load(
                self.models_dir / "anomaly_isolation_forest.joblib")
        }
        if (self.models_dir / "autoencoder_meta.json").exists():
            try:
                from src.models.anomaly_autoencoder import AutoencoderDetector

                self._detectors["autoencoder"] = AutoencoderDetector.load(self.models_dir)
            except ImportError:
                logger.info("PyTorch not installed: autoencoder disabled at inference.")
        primary = self._anomaly_meta["primary_detector"]
        self._primary = primary if primary in self._detectors else "isolation_forest"

        self._explainer = None
        try:
            from src.explainability.shap_explainer import FailureExplainer

            explainer_model = bundle.get(
                "explainer_model",
                getattr(self._failure_model, "base_estimator", self._failure_model),
            )
            self._explainer = FailureExplainer(explainer_model, bundle["feature_names"])
        except ImportError:
            logger.warning("shap not installed: predictions will have no explanations.")

        self._buffers: dict[str, deque] = {}
        self._lock = threading.Lock()

    @property
    def primary_detector(self) -> str:
        return self._primary

    def _failure_part(self, reading: dict) -> tuple[float, list[dict]]:
        row = pd.DataFrame([{c: reading[c] for c in FAILURE_INPUT_COLUMNS}])
        features = build_failure_features(row, self._feature_set)
        probability = float(self._failure_model.predict_proba(features)[0, 1])
        contributions = self._explainer.explain_row(features, top_k=5) if self._explainer else []
        return probability, contributions

    def _anomaly_part(self, reading: dict) -> dict:
        machine_id = reading["machine_id"]
        buffer = self._buffers.setdefault(machine_id, deque(maxlen=self._window))
        buffer.append({"machine_id": machine_id, **{s: reading[s] for s in self._sensors}})
        features = build_anomaly_features(pd.DataFrame(list(buffer)), self._sensors, self._window)
        last = features.iloc[[-1]]

        detector = self._detectors[self._primary]
        limits = self._anomaly_meta["detectors"][self._primary]
        score = float(detector.score(last)[0])
        severity = compute_severity(score, limits["threshold"], limits["normal_median"])
        is_anomalous = score >= limits["threshold"]
        sensors: list[dict] = []
        if is_anomalous:
            per_feature = detector.feature_scores(last).iloc[0].to_dict()
            sensors = sensor_contributions(per_feature, self._sensors, top_k=3)
        return {"score": score, "severity": severity, "is_anomalous": bool(is_anomalous),
                "sensors": sensors}

    def assess(self, reading: dict) -> dict:
        """Full assessment of one reading (thread-safe)."""
        with self._lock:
            probability, contributions = self._failure_part(reading)
            anomaly = self._anomaly_part(reading)
        level = risk_level(probability, self._thresholds)
        sensor_names = [s["sensor"] for s in anomaly["sensors"]]
        recommendation = recommend(
            level, probability, anomaly["is_anomalous"], anomaly["severity"], sensor_names,
            self._anomaly_meta["critical_severity"],
        )
        return {
            "failure_probability": probability,
            "failure_predicted": probability >= self._thresholds["decision"],
            "risk_level": level,
            "anomaly_score": anomaly["score"],
            "anomaly_severity": anomaly["severity"],
            "is_anomalous": anomaly["is_anomalous"],
            "anomaly_detector": self._primary,
            "anomalous_sensors": anomaly["sensors"],
            "shap_contributions": contributions,
            "action": recommendation.action,
            "priority": recommendation.priority,
            "health_status": recommendation.health_status,
            "rationale": recommendation.rationale,
        }
