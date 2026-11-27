import { createFileRoute } from "@tanstack/react-router";

import { dashboardSnapshot } from "@/lib/maintenance-data";
import { createApiClient, serviceUnavailableResponse } from "@/lib/maintenance-api";

export const Route = createFileRoute("/maintenance")({
  server: {
    handlers: {
      GET: async () => {
        const client = createApiClient(
          process.env["SUPABASE_URL"],
          process.env["SUPABASE_PUBLISHABLE_KEY"],
        );
        if (!client) return serviceUnavailableResponse();
        try {
          return Response.json((await dashboardSnapshot(client)).maintenance);
        } catch {
          return serviceUnavailableResponse();
        }
      },
    },
  },
});