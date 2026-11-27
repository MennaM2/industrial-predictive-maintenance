"""All SQL lives here. Other modules never write SQL."""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from database.connection import get_connection, init_db

READING_COLUMNS = [
    "machine_id", "timestamp", "cycle", "product_type", "air_temperature_k",
    "process_temperature_k", "rotational_speed_rpm", "torque_nm", "tool_wear_min",
    "vibration_mm_s", "pressure_bar",
]
SENSOR_COLUMNS = [
    "air_temperature_k", "process_temperature_k", "rotational_speed_rpm", "torque_nm",
    "tool_wear_min", "vibration_mm_s", "pressure_bar",
]
JSON_COLUMNS = ("anomalous_sensors", "shap_contributions")

_JOINED_SELECT = (
    "SELECT p.*, r.product_type, "
    + ", ".join(f"r.{c}" for c in SENSOR_COLUMNS)
    + " FROM predictions p JOIN readings r ON r.id = p.reading_id"
)


def _to_dict(row: sqlite3.Row) -> dict:
    data = dict(row)
    for column in JSON_COLUMNS:
        if column in data:
            data[column] = json.loads(data[column])
    for column in ("failure_predicted", "is_anomalous"):
        if column in data:
            data[column] = bool(data[column])
    return data


def save_assessment(db_path: Path, reading: dict, assessment: dict, source: str = "api") -> int:
    """Insert a reading and its prediction atomically. Returns the prediction id."""
    init_db(db_path)
    timestamp = reading.get("timestamp") or datetime.now(timezone.utc).isoformat()
    if isinstance(timestamp, datetime):
        timestamp = timestamp.isoformat()
    values = {**reading, "timestamp": timestamp}
    with get_connection(db_path) as connection:
        cursor = connection.execute(
            f"INSERT INTO readings ({', '.join(READING_COLUMNS)}, source) "
            f"VALUES ({', '.join('?' for _ in READING_COLUMNS)}, ?)",
            [values[c] for c in READING_COLUMNS] + [source],
        )
        reading_id = cursor.lastrowid
        cursor = connection.execute(
            """INSERT INTO predictions (reading_id, machine_id, timestamp, cycle,
                failure_probability, failure_predicted, risk_level, anomaly_score,
                anomaly_severity, is_anomalous, anomaly_detector, anomalous_sensors,
                shap_contributions, action, priority, health_status, rationale)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (
                reading_id, values["machine_id"], timestamp, values["cycle"],
                assessment["failure_probability"], int(assessment["failure_predicted"]),
                assessment["risk_level"], assessment["anomaly_score"],
                assessment["anomaly_severity"], int(assessment["is_anomalous"]),
                assessment["anomaly_detector"], json.dumps(assessment["anomalous_sensors"]),
                json.dumps(assessment["shap_contributions"]), assessment["action"],
                assessment["priority"], assessment["health_status"], assessment["rationale"],
            ),
        )
        return int(cursor.lastrowid)


def _query(db_path: Path, sql: str, params: tuple = ()) -> list[dict]:
    init_db(db_path)
    with get_connection(db_path) as connection:
        return [_to_dict(row) for row in connection.execute(sql, params).fetchall()]


def get_latest_status(db_path: Path) -> list[dict]:
    """Most recent prediction (joined with its reading) for every machine."""
    return _query(
        db_path,
        _JOINED_SELECT
        + " WHERE p.id IN (SELECT MAX(id) FROM predictions GROUP BY machine_id)"
        " ORDER BY p.machine_id",
    )


def get_machine_history(db_path: Path, machine_id: str, limit: int = 300) -> list[dict]:
    """Most recent ``limit`` predictions (with sensors) of one machine, oldest first."""
    rows = _query(
        db_path, _JOINED_SELECT + " WHERE p.machine_id = ? ORDER BY p.id DESC LIMIT ?",
        (machine_id, limit),
    )
    return rows[::-1]


def get_prediction_history(
    db_path: Path, limit: int = 200, machine_id: str | None = None
) -> list[dict]:
    if machine_id:
        return _query(
            db_path, _JOINED_SELECT + " WHERE p.machine_id = ? ORDER BY p.id DESC LIMIT ?",
            (machine_id, limit),
        )
    return _query(db_path, _JOINED_SELECT + " ORDER BY p.id DESC LIMIT ?", (limit,))


def get_anomalies(db_path: Path, limit: int = 100, machine_id: str | None = None) -> list[dict]:
    where = "WHERE p.is_anomalous = 1" + (" AND p.machine_id = ?" if machine_id else "")
    params = (machine_id, limit) if machine_id else (limit,)
    return _query(db_path, f"{_JOINED_SELECT} {where} ORDER BY p.id DESC LIMIT ?", params)


def get_maintenance_queue(db_path: Path) -> list[dict]:
    """Machines whose latest status needs action (priority < 4), most urgent first."""
    rows = get_latest_status(db_path)
    queue = [r for r in rows if r["priority"] < 4]
    return sorted(queue, key=lambda r: (r["priority"], -r["failure_probability"]))
