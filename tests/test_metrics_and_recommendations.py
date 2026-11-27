import numpy as np
import pytest

from src.evaluation.metrics import (
    brier_score,
    choose_risk_thresholds,
    classification_metrics,
    regression_metrics,
    risk_level,
    select_recall_threshold,
)
from src.models.anomaly_utils import compute_severity, sensor_contributions
from src.recommendations.rules import recommend


def test_classification_metrics_confusion_counts():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.6, 0.4, 0.9]
    m = classification_metrics(y, scores, 0.5)
    assert (m["tn"], m["fp"], m["fn"], m["tp"]) == (1, 1, 1, 1)
    assert m["recall"] == 0.5 and m["precision"] == 0.5
    assert brier_score([0, 1], [0.1, 0.9]) == pytest.approx(0.01)


def test_thresholds_ordering_and_risk_levels():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(300), np.ones(30)].astype(int)
    p = np.r_[rng.beta(2, 8, 300), rng.beta(6, 3, 30)]
    thresholds = choose_risk_thresholds(y, p, beta=2.0, medium_recall_target=0.95)
    assert thresholds["medium"] <= thresholds["decision"]
    assert risk_level(0.0, thresholds) == "Low"
    assert risk_level(thresholds["decision"] + 1e-9, thresholds) == "High"
    recall_thr = select_recall_threshold(y, p, 0.9)
    assert classification_metrics(y, p, recall_thr)["recall"] >= 0.9


def test_regression_metrics():
    m = regression_metrics([10, 20], [12, 18])
    assert m["mae"] == 2.0 and m["rmse"] == pytest.approx(2.0)
    late = regression_metrics([10], [20])["nasa_score"]
    early = regression_metrics([10], [0])["nasa_score"]
    assert late > early  # late predictions are penalised more


@pytest.mark.parametrize(
    "risk,anomalous,severity,expected",
    [
        ("Low", False, 0.0, "Continue Monitoring"),
        ("Medium", False, 0.0, "Schedule Inspection"),
        ("High", False, 0.0, "Prioritize Maintenance"),
        ("Low", True, 1.2, "Schedule Inspection"),
        ("Low", True, 2.5, "Immediate Inspection"),
        ("High", True, 3.0, "Immediate Inspection"),
    ],
)
def test_recommendation_rules(risk, anomalous, severity, expected):
    result = recommend(risk, 0.2, anomalous, severity, ["vibration_mm_s"], critical_severity=2.0)
    assert result.action == expected


def test_anomaly_is_never_called_a_confirmed_failure():
    text = recommend("Low", 0.01, True, 3.0, ["torque_nm"]).rationale.lower()
    assert "does not by itself confirm" in text


def test_severity_and_sensor_attribution():
    assert compute_severity(0.5, threshold=0.5, normal_median=0.3) == pytest.approx(1.0)
    assert compute_severity(0.7, 0.5, 0.3) == pytest.approx(2.0)
    contributions = sensor_contributions(
        {"vibration_mm_s": 1.0, "vibration_mm_s_roll_mean_10": 6.0, "torque_nm": 2.0,
         "rotational_speed_rpm_diff_1": 0.5},
        ["vibration_mm_s", "torque_nm", "rotational_speed_rpm"], top_k=2,
    )
    assert [c["sensor"] for c in contributions] == ["vibration_mm_s", "torque_nm"]
