import { createFileRoute } from "@tanstack/react-router";

import { listPredictions } from "@/lib/maintenance-data";
import { badLimitResponse, createApiClient, parseLimit, serviceUnavailableResponse } from "@/lib/maintenance-api";

export const Route = createFileRoute("/predictions")({
  server: {
    handlers: {
      GET: async ({ request }) => {
        const limit = parseLimit(request, 200, 5000);
        if (limit === null) return badLimitResponse(5000);
        const machineId = new URL(request.url).searchParams.get("machine_id");
        const client = createApiClient(
          process.env["SUPABASE_URL"],
          process.env["SUPABASE_PUBLISHABLE_KEY"],
        );
        if (!client) return serviceUnavailableResponse();
        try {
          const filters = machineId ? { machineId } : {};
          return Response.json(await listPredictions(client, limit, filters));
        } catch {
          return serviceUnavailableResponse();
        }
      },
    },
  },
});