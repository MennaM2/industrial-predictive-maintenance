import { createFileRoute } from "@tanstack/react-router";

import { machineHistory } from "@/lib/maintenance-data";
import { badLimitResponse, createApiClient, parseLimit, serviceUnavailableResponse } from "@/lib/maintenance-api";

export const Route = createFileRoute("/machines/$machine_id")({
  server: {
    handlers: {
      GET: async ({ request, params }) => {
        const limit = parseLimit(request, 300, 5000);
        if (limit === null) return badLimitResponse(5000);
        const client = createApiClient(
          process.env["SUPABASE_URL"],
          process.env["SUPABASE_PUBLISHABLE_KEY"],
        );
        if (!client) return serviceUnavailableResponse();
        try {
          const history = await machineHistory(client, params.machine_id, limit);
          const latest = history.at(-1);
          if (!latest) {
            return Response.json({ detail: `Machine '${params.machine_id}' not found.` }, { status: 404 });
          }
          return Response.json({ machine_id: params.machine_id, latest, history });
        } catch {
          return serviceUnavailableResponse();
        }
      },
    },
  },
});