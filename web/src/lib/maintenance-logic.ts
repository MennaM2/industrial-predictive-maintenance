import { z } from "zod";

export const riskThresholds = {
  medium: 0.07881207716353957,
  decision: 0.18964964131414058,
} as const;

export const anomalyThreshold = 0.5339817006798926;

export const sensorReadingSchema = z.object({
  machine_id: z.string().min(1).max(32).regex(/^[A-Za-z0-9_-]+$/),
  cycle: z.number().int().min(0),
  timestamp: z.string().datetime({ offset: true }).optional(),
  product_type: z.enum(["L", "M", "H"]),
  air_temperature_k: z.number().min(250).max(350),
  process_temperature_k: z.number().min(250).max(400),
  rotational_speed_rpm: z.number().min(0).max(10000),
  torque_nm: z.number().min(0).max(500),
  tool_wear_min: z.number().min(0).max(1000),
  vibration_mm_s: z.number().min(0).max(100),
  pressure_bar: z.number().min(0).max(100),
});

export const simulationRequestSchema = z.object({
  cycles: z.number().int().min(1).max(50),
});

export type SensorReading = z.infer<typeof sensorReadingSchema>;
export type SimulationRequest = z.infer<typeof simulationRequestSchema>;

export type Assessment = {
  failure_probability: number;
  failure_predicted: boolean;
  risk_level: "Low" | "Medium" | "High";
  anomaly_score: number;
  anomaly_severity: number;
  is_anomalous: boolean;
  anomaly_detector: string;
  anomalous_sensors: Array<{ sensor: string; contribution: number }>;
  shap_contributions: Array<{
    feature: string;
    value: number;
    shap_value: number;
    direction: string;
  }>;
  action: string;
  priority: number;
  health_status: "Healthy" | "Warning" | "Critical";
  rationale: string;
};

export const machineIds = ["M001", "M002", "M003", "M004", "M005", "M006"] as const;

const productTypes = ["L", "L", "M", "L", "M", "H"] as const;

const clamp = (value: number, minimum: number, maximum: number) =>
  Math.min(maximum, Math.max(minimum, value));

export function classifyRisk(probability: number): Assessment["risk_level"] {
  if (probability >= riskThresholds.decision) return "High";
  if (probability >= riskThresholds.medium) return "Medium";
  return "Low";
}

export function assessReading(reading: SensorReading): Assessment {
  const wearStress = clamp(reading.tool_wear_min / 900, 0, 1);
  const temperatureStress = clamp(
    (reading.process_temperature_k - reading.air_temperature_k - 13) / 45,
    0,
    1,
  );
  const torqueStress = clamp((reading.torque_nm - 40) / 120, 0, 1);
  const speedStress = clamp(Math.abs(reading.rotational_speed_rpm - 1800) / 3500, 0, 1);
  const probability = clamp(
    0.012 + wearStress * 0.22 + temperatureStress * 0.12 + torqueStress * 0.12 + speedStress * 0.04,
    0.005,
    0.98,
  );
  const riskLevel = classifyRisk(probability);

  const deviations = [
    {
      sensor: "process_temperature_k",
      feature: "process_temperature_k",
      value: reading.process_temperature_k,
      deviation: Math.abs(reading.process_temperature_k - reading.air_temperature_k - 10) / 25,
    },
    {
      sensor: "vibration_mm_s",
      feature: "vibration_mm_s",
      value: reading.vibration_mm_s,
      deviation: Math.abs(reading.vibration_mm_s - 2.5) / 6.5,
    },
    {
      sensor: "pressure_bar",
      feature: "pressure_bar",
      value: reading.pressure_bar,
      deviation: Math.abs(reading.pressure_bar - 1.55) / 1.2,
    },
    {
      sensor: "rotational_speed_rpm",
      feature: "rotational_speed_rpm",
      value: reading.rotational_speed_rpm,
      deviation: Math.abs(reading.rotational_speed_rpm - 1800) / 1200,
    },
    {
      sensor: "torque_nm",
      feature: "torque_nm",
      value: reading.torque_nm,
      deviation: Math.abs(reading.torque_nm - 42) / 60,
    },
  ];
  const averageDeviation = deviations.reduce((sum, item) => sum + item.deviation, 0) / deviations.length;
  const strongestDeviation = Math.max(...deviations.map((item) => item.deviation));
  const anomalyScore = clamp(strongestDeviation * 0.58 + averageDeviation * 0.27, 0, 1);
  const isAnomalous = anomalyScore >= anomalyThreshold;
  const anomalySeverity = isAnomalous ? Math.max(1, (anomalyScore - 0.42) / 0.21) : 0;
  const topDeviations = [...deviations]
    .sort((left, right) => right.deviation - left.deviation)
    .slice(0, 3);
  const anomalousSensors = isAnomalous
    ? topDeviations.map((item) => ({ sensor: item.sensor, contribution: item.deviation }))
    : [];

  const drivers = [
    { feature: "tool_wear_min", value: reading.tool_wear_min, weight: wearStress * 0.22 },
    {
      feature: "temperature_difference_k",
      value: reading.process_temperature_k - reading.air_temperature_k,
      weight: temperatureStress * 0.12,
    },
    { feature: "torque_nm", value: reading.torque_nm, weight: torqueStress * 0.12 },
    { feature: "rotational_speed_rpm", value: reading.rotational_speed_rpm, weight: speedStress * 0.04 },
  ]
    .sort((left, right) => right.weight - left.weight)
    .slice(0, 4);
  const shapContributions = drivers.map((driver) => ({
    feature: driver.feature,
    value: driver.value,
    shap_value: driver.weight,
    direction: "increases screening score",
  }));

  let action = "Continue Monitoring";
  let priority = 4;
  let healthStatus: Assessment["health_status"] = "Healthy";
  let rationale = `Low rule-based screening score (${(probability * 100).toFixed(1)}%) and normal sensor spread.`;

  if (isAnomalous && anomalySeverity >= 1.5) {
    action = "Immediate Inspection";
    priority = 1;
    healthStatus = "Critical";
    rationale = "A severe synthetic sensor deviation needs inspection; it does not confirm a failure.";
  } else if (riskLevel === "High") {
    action = "Prioritize Maintenance";
    priority = 2;
    healthStatus = "Critical";
    rationale = `High rule-based screening score (${(probability * 100).toFixed(1)}%). Prioritize maintenance review.`;
  } else if (riskLevel === "Medium" || isAnomalous) {
    action = "Schedule Inspection";
    priority = 3;
    healthStatus = "Warning";
    rationale = isAnomalous
      ? "Sensor behavior differs from its synthetic baseline; schedule an inspection, not a repair order."
      : `Medium rule-based screening score (${(probability * 100).toFixed(1)}%); schedule an inspection.`;
  }

  return {
    failure_probability: probability,
    failure_predicted: probability >= riskThresholds.decision,
    risk_level: riskLevel,
    anomaly_score: anomalyScore,
    anomaly_severity: anomalySeverity,
    is_anomalous: isAnomalous,
    anomaly_detector: "rule-screen",
    anomalous_sensors: anomalousSensors,
    shap_contributions: shapContributions,
    action,
    priority,
    health_status: healthStatus,
    rationale,
  };
}

export function generateSyntheticReadings(
  latestCycles: number[],
  cycleCount: number,
  startedAt = Date.now(),
): SensorReading[] {
  return machineIds.flatMap((machineId, machineIndex) => {
    const lastCycle = latestCycles[machineIndex] ?? 0;
    const productType = productTypes[machineIndex] ?? "M";
    return Array.from({ length: cycleCount }, (_, step) => {
      const cycle = lastCycle + step + 1;
      const phase = cycle * 0.43 + machineIndex * 1.6;
      const airTemperature = 298 + Math.sin(phase) * 1.8;
      const isInjectedAnomaly = machineIndex === 1 && cycle % 12 === 0;
      const reading = {
        machine_id: machineId,
        cycle,
        timestamp: new Date(startedAt + step * 2000).toISOString(),
        product_type: productType,
        air_temperature_k: airTemperature,
        process_temperature_k:
          airTemperature + 10 + Math.cos(phase * 0.7) * 2 + (isInjectedAnomaly ? 24 : 0),
        rotational_speed_rpm: isInjectedAnomaly
          ? 560
          : 1650 + Math.sin(phase * 1.2) * 180,
        torque_nm: isInjectedAnomaly ? 145 : 42 + Math.cos(phase * 0.9) * 10,
        tool_wear_min: Math.min(1000, (cycle * 4.2 + machineIndex * 13) % 780),
        vibration_mm_s: isInjectedAnomaly ? 9.2 : 2.2 + Math.abs(Math.sin(phase)) * 0.9,
        pressure_bar: isInjectedAnomaly ? 0.55 : 1.55 + Math.cos(phase * 0.8) * 0.1,
      };
      return sensorReadingSchema.parse(reading);
    });
  });
}