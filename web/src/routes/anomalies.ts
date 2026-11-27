import { createFileRoute } from "@tanstack/react-router";

import { listPredictions } from "@/lib/maintenance-data";
import { badLimitResponse, createApiClient, parseLimit, serviceUnavailableResponse } from "@/lib/maintenance-api";

export const Route = createFileRoute("/anomalies")({
  server: {
    handlers: {
      GET: async ({ request }) => {
        const limit = parseLimit(request, 100, 2000);
        if (limit === null) return badLimitResponse(2000);
        const machineId = new URL(request.url).searchParams.get("machine_id");
        const client = createApiClient(
          process.env["SUPABASE_URL"],
          process.env["SUPABASE_PUBLISHABLE_KEY"],
        );
        if (!client) return serviceUnavailableResponse();
        try {
          const filters = machineId ? { machineId, anomalous: true } : { anomalous: true };
          return Response.json(await listPredictions(client, limit, filters));
        } catch {
          return serviceUnavailableResponse();
        }
      },
    },
  },
});