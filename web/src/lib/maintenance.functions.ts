import { createServerFn } from "@tanstack/react-start";

import { createPublicDataClient } from "@/lib/public-data-client";
import {
  dashboardSnapshot,
  latestMachineStatus,
  saveAssessments,
} from "@/lib/maintenance-data";
import {
  generateSyntheticReadings,
  machineIds,
  sensorReadingSchema,
  simulationRequestSchema,
} from "@/lib/maintenance-logic";

function createRequestClient() {
  const url = process.env["SUPABASE_URL"];
  const key = process.env["SUPABASE_PUBLISHABLE_KEY"];
  if (!url || !key) throw new Error("The monitoring database is not configured.");
  return createPublicDataClient(url, key);
}

export const getMonitoringSnapshot = createServerFn({ method: "GET" }).handler(async () => {
  return dashboardSnapshot(createRequestClient());
});

export const recordSensorReading = createServerFn({ method: "POST" })
  .validator((input: unknown) => sensorReadingSchema.parse(input))
  .handler(async ({ data }) => {
    const records = await saveAssessments(createRequestClient(), [data], "api");
    const firstRecord = records[0];
    if (!firstRecord) throw new Error("The reading could not be recorded.");
    return firstRecord;
  });

export const runFleetSimulation = createServerFn({ method: "POST" })
  .validator((input: unknown) => simulationRequestSchema.parse(input))
  .handler(async ({ data }) => {
    const client = createRequestClient();
    const latest = await latestMachineStatus(client);
    const latestCycles = machineIds.map((machineId) => {
      const record = latest.find((item) => item.machine_id === machineId);
      return record?.cycle ?? 0;
    });
    const readings = generateSyntheticReadings(latestCycles, data.cycles);
    const saved = await saveAssessments(client, readings, "simulator");
    return { created: saved.length, cycles: data.cycles };
  });