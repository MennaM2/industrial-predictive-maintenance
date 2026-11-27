import type { SupabaseClient } from "@supabase/supabase-js";

import type { Database, Tables, TablesInsert } from "@/integrations/supabase/types";
import type { Assessment, SensorReading } from "@/lib/maintenance-logic";
import { assessWithModels, scoringSource, type ScoringSource } from "@/lib/model-api";

type MonitoringClient = SupabaseClient<Database>;
type ReadingRow = Tables<"readings">;
type PredictionRow = Tables<"predictions">;
type ReadingInsert = TablesInsert<"readings">;

export type SensorContribution = { sensor: string; contribution: number };
export type ScreeningDriver = {
  feature: string;
  value: number;
  shap_value: number;
  direction: string;
};

export type MachinePrediction = Omit<PredictionRow, "anomalous_sensors" | "shap_contributions"> &
  Omit<ReadingRow, "id"> & {
    anomalous_sensors: SensorContribution[];
    shap_contributions: ScreeningDriver[];
  };

export type MonitoringSnapshot = {
  latest: MachinePrediction[];
  anomalies: MachinePrediction[];
  maintenance: MachinePrediction[];
  history: MachinePrediction[];
  scoring: ScoringSource;
};

const pageSize = 1000;

export type PredictionFilters = {
  machineId?: string;
  anomalous?: boolean;
};

function toSensorContributions(value: PredictionRow["anomalous_sensors"]): SensorContribution[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    if (item == null || typeof item !== "object" || Array.isArray(item)) return [];
    const sensor = item["sensor"];
    const contribution = item["contribution"];
    return typeof sensor === "string" && typeof contribution === "number"
      ? [{ sensor, contribution }]
      : [];
  });
}

function toScreeningDrivers(value: PredictionRow["shap_contributions"]): ScreeningDriver[] {
  if (!Array.isArray(value)) return [];
  return value.flatMap((item) => {
    if (item == null || typeof item !== "object" || Array.isArray(item)) return [];
    const feature = item["feature"];
    const driverValue = item["value"];
    const shapValue = item["shap_value"];
    const direction = item["direction"];
    return typeof feature === "string" &&
      typeof driverValue === "number" &&
      typeof shapValue === "number" &&
      typeof direction === "string"
      ? [{ feature, value: driverValue, shap_value: shapValue, direction }]
      : [];
  });
}

function combinePredictionAndReading(
  prediction: PredictionRow,
  reading: ReadingRow,
): MachinePrediction {
  const { id: _readingId, ...readingFields } = reading;
  return {
    ...prediction,
    ...readingFields,
    anomalous_sensors: toSensorContributions(prediction.anomalous_sensors),
    shap_contributions: toScreeningDrivers(prediction.shap_contributions),
  };
}

export async function listPredictions(
  client: MonitoringClient,
  limit = 500,
  filters: PredictionFilters = {},
): Promise<MachinePrediction[]> {
  const requestedLimit = Math.min(5000, Math.max(1, Math.trunc(limit)));
  const predictions: PredictionRow[] = [];

  for (let offset = 0; offset < requestedLimit; offset += pageSize) {
    const end = Math.min(offset + pageSize, requestedLimit) - 1;
    let query = client.from("predictions").select("*");
    if (filters.machineId) query = query.eq("machine_id", filters.machineId);
    if (filters.anomalous !== undefined) {
      query = query.eq("is_anomalous", filters.anomalous);
    }
    const result = await query.order("id", { ascending: false }).range(offset, end);

    if (result.error) throw new Error("Unable to load prediction history.");
    predictions.push(...(result.data ?? []));
    if ((result.data?.length ?? 0) < end - offset + 1) break;
  }

  const readings: ReadingRow[] = [];
  for (let start = 0; start < predictions.length; start += 500) {
    const chunk = predictions.slice(start, start + 500);
    const ids = chunk.map((prediction) => prediction.reading_id);
    if (ids.length === 0) continue;
    const result = await client.from("readings").select("*").in("id", ids);
    if (result.error) throw new Error("Unable to load sensor readings.");
    readings.push(...(result.data ?? []));
  }

  const readingsById = new Map(readings.map((reading) => [reading.id, reading]));
  return predictions.flatMap((prediction) => {
    const reading = readingsById.get(prediction.reading_id);
    return reading ? [combinePredictionAndReading(prediction, reading)] : [];
  });
}

export async function latestMachineStatus(
  client: MonitoringClient,
  limit = 5000,
): Promise<MachinePrediction[]> {
  const history = await listPredictions(client, limit);
  const latestByMachine = new Map<string, MachinePrediction>();
  for (const record of history) {
    if (!latestByMachine.has(record.machine_id)) latestByMachine.set(record.machine_id, record);
  }
  return [...latestByMachine.values()].sort((left, right) =>
    left.machine_id.localeCompare(right.machine_id),
  );
}

export async function dashboardSnapshot(client: MonitoringClient): Promise<MonitoringSnapshot> {
  const history = await listPredictions(client, 1000);
  const latestByMachine = new Map<string, MachinePrediction>();
  for (const record of history) {
    if (!latestByMachine.has(record.machine_id)) latestByMachine.set(record.machine_id, record);
  }
  const latest = [...latestByMachine.values()].sort((left, right) =>
    left.machine_id.localeCompare(right.machine_id),
  );
  const maintenance = latest
    .filter((record) => record.priority < 4)
    .sort(
      (left, right) =>
        left.priority - right.priority || right.failure_probability - left.failure_probability,
    );

  return {
    latest,
    anomalies: history.filter((record) => record.is_anomalous).slice(0, 200),
    maintenance,
    history: history.slice(0, 500),
    scoring: scoringSource(),
  };
}

export async function machineHistory(
  client: MonitoringClient,
  machineId: string,
  limit = 300,
): Promise<MachinePrediction[]> {
  const records = await listPredictions(client, limit, { machineId });
  return records.reverse();
}

export async function saveAssessments(
  client: MonitoringClient,
  readings: SensorReading[],
  source: ReadingInsert["source"] = "api",
): Promise<MachinePrediction[]> {
  if (readings.length === 0) return [];
  const inserts: ReadingInsert[] = readings.map((reading) => ({
    ...reading,
    timestamp: reading.timestamp ?? new Date().toISOString(),
    source,
  }));
  // Score every reading BEFORE saving anything, in order (the model service keeps a short
  // per-machine history), so a failed model call never leaves readings without results.
  const assessments: Assessment[] = [];
  for (const [index, original] of readings.entries()) {
    const timestamp = inserts[index]?.timestamp ?? new Date().toISOString();
    assessments.push(await assessWithModels({ ...original, timestamp }));
  }
  const { data: savedReadings, error: readingError } = await client
    .from("readings")
    .insert(inserts)
    .select("*");
  if (readingError || !savedReadings) throw new Error("Unable to save the sensor readings.");

  const readingsByMachineCycle = new Map(
    savedReadings.map((reading) => [`${reading.machine_id}:${reading.cycle}`, reading]),
  );
  const predictionsToInsert: TablesInsert<"predictions">[] = [];
  for (const [index, original] of readings.entries()) {
    const savedReading = readingsByMachineCycle.get(`${original.machine_id}:${original.cycle}`);
    const assessment = assessments[index];
    if (!savedReading || !assessment) continue;
    predictionsToInsert.push({
      ...assessment,
      reading_id: savedReading.id,
      machine_id: savedReading.machine_id,
      timestamp: savedReading.timestamp,
      cycle: savedReading.cycle,
    });
  }
  if (predictionsToInsert.length !== savedReadings.length) {
    throw new Error("Unable to pair a saved reading with its screening result.");
  }

  const { data: savedPredictions, error: predictionError } = await client
    .from("predictions")
    .insert(predictionsToInsert)
    .select("*");
  if (predictionError || !savedPredictions) {
    throw new Error("The readings were saved, but their screening results were not.");
  }

  const readingsById = new Map(savedReadings.map((reading) => [reading.id, reading]));
  return savedPredictions.flatMap((prediction) => {
    const reading = readingsById.get(prediction.reading_id);
    return reading ? [combinePredictionAndReading(prediction, reading)] : [];
  });
}

export async function checkDatabase(client: MonitoringClient): Promise<boolean> {
  const { error } = await client.from("readings").select("id").limit(1);
  return error == null;
}