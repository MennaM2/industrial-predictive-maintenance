"""Transparent, rule-based maintenance recommendations.

Rules (first match wins):
  1. Anomalous AND severity >= critical_severity      -> Immediate Inspection   (priority 1)
  2. Failure risk High                                -> Prioritize Maintenance (priority 2)
  3. Failure risk Medium OR any anomaly               -> Schedule Inspection    (priority 3)
  4. otherwise                                        -> Continue Monitoring    (priority 4)

An anomaly is NOT a confirmed failure: it only means "behaving unlike the normal data
the detector saw", so the action for an anomaly is an *inspection*, never a repair order.
"""
from __future__ import annotations

from dataclasses import dataclass

HEALTH_BY_PRIORITY = {1: "Critical", 2: "Critical", 3: "Warning", 4: "Healthy"}


@dataclass(frozen=True)
class Recommendation:
    action: str
    priority: int
    health_status: str
    rationale: str


def recommend(
    risk_level: str,
    failure_probability: float,
    is_anomalous: bool,
    anomaly_severity: float,
    anomalous_sensors: list[str] | None = None,
    critical_severity: float = 1.5,
) -> Recommendation:
    sensors = ", ".join(anomalous_sensors or []) or "unspecified sensors"

    if is_anomalous and anomaly_severity >= critical_severity:
        action, priority = "Immediate Inspection", 1
        rationale = (
            f"Critical anomaly (severity {anomaly_severity:.1f}, where 1.0 = detection threshold) on {sensors}. "
            "Inspect the machine now; the anomaly does not by itself confirm a failure."
        )
    elif risk_level == "High":
        action, priority = "Prioritize Maintenance", 2
        rationale = f"High failure risk ({failure_probability:.1%}). Prioritise maintenance."
    elif risk_level == "Medium" or is_anomalous:
        action, priority = "Schedule Inspection", 3
        reasons = []
        if risk_level == "Medium":
            reasons.append(f"medium failure risk ({failure_probability:.1%})")
        if is_anomalous:
            reasons.append(f"anomalous behaviour on {sensors}")
        rationale = "Schedule an inspection: " + " and ".join(reasons) + "."
    else:
        action, priority = "Continue Monitoring", 4
        rationale = f"Low failure risk ({failure_probability:.1%}) and normal behaviour."
    return Recommendation(action, priority, HEALTH_BY_PRIORITY[priority], rationale)
