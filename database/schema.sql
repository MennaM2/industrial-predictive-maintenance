CREATE TABLE IF NOT EXISTS readings (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    machine_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    cycle INTEGER NOT NULL,
    product_type TEXT NOT NULL,
    air_temperature_k REAL NOT NULL,
    process_temperature_k REAL NOT NULL,
    rotational_speed_rpm REAL NOT NULL,
    torque_nm REAL NOT NULL,
    tool_wear_min REAL NOT NULL,
    vibration_mm_s REAL NOT NULL,
    pressure_bar REAL NOT NULL,
    source TEXT NOT NULL DEFAULT 'api'
);

CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    reading_id INTEGER NOT NULL REFERENCES readings(id),
    machine_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    cycle INTEGER NOT NULL,
    failure_probability REAL NOT NULL,
    failure_predicted INTEGER NOT NULL,
    risk_level TEXT NOT NULL,
    anomaly_score REAL NOT NULL,
    anomaly_severity REAL NOT NULL,
    is_anomalous INTEGER NOT NULL,
    anomaly_detector TEXT NOT NULL,
    anomalous_sensors TEXT NOT NULL DEFAULT '[]',
    shap_contributions TEXT NOT NULL DEFAULT '[]',
    action TEXT NOT NULL,
    priority INTEGER NOT NULL,
    health_status TEXT NOT NULL,
    rationale TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_readings_machine ON readings(machine_id, id);
CREATE INDEX IF NOT EXISTS idx_predictions_machine ON predictions(machine_id, id);
CREATE INDEX IF NOT EXISTS idx_predictions_anomaly ON predictions(is_anomalous, id);
