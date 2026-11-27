import { assessReading, type Assessment, type SensorReading } from "@/lib/maintenance-logic";

// When PM_API_URL is set (for example http://127.0.0.1:8000), every reading is scored by the
// trained models served by the Python FastAPI service (POST /predict). Without it, the
// dashboard falls back to the transparent rule-based screening in maintenance-logic.ts.

export type ScoringSource = "trained-models" | "rule-screening";

function modelApiUrl(): string | undefined {
  const value = process.env["PM_API_URL"]?.trim();
  return value ? value.replace(/\/+$/, "") : undefined;
}

export function scoringSource(): ScoringSource {
  return modelApiUrl() ? "trained-models" : "rule-screening";
}

type ModelApiResponse = Omit<Assessment, "anomaly_severity" | "anomaly_score" | "failure_probability"> & {
  anomaly_severity: number;
  anomaly_score: number;
  failure_probability: number;
};

function clampUnit(value: number): number {
  return Math.min(1, Math.max(0, value));
}

export async function assessWithModels(reading: SensorReading): Promise<Assessment> {
  const baseUrl = modelApiUrl();
  if (!baseUrl) return assessReading(reading);

  let response: Response;
  try {
    response = await fetch(`${baseUrl}/predict`, {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(reading),
    });
  } catch {
    throw new Error(
      `The model API at ${baseUrl} is not reachable. Start it with: python -m uvicorn api.main:create_app --factory`,
    );
  }
  if (!response.ok) {
    throw new Error(`The model API rejected the reading (HTTP ${response.status}).`);
  }

  const body = (await response.json()) as ModelApiResponse;
  return {
    failure_probability: clampUnit(body.failure_probability),
    failure_predicted: body.failure_predicted,
    risk_level: body.risk_level,
    anomaly_score: clampUnit(body.anomaly_score),
    // Severity can be below zero for readings more normal than the typical normal score;
    // the database column only allows values >= 0.
    anomaly_severity: Math.max(0, body.anomaly_severity),
    is_anomalous: body.is_anomalous,
    anomaly_detector: body.anomaly_detector,
    anomalous_sensors: body.anomalous_sensors,
    shap_contributions: body.shap_contributions,
    action: body.action,
    priority: body.priority,
    health_status: body.health_status,
    rationale: body.rationale,
  };
}
