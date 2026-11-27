import { createFileRoute } from "@tanstack/react-router";

import { checkDatabase } from "@/lib/maintenance-data";
import { createApiClient, serviceUnavailableResponse } from "@/lib/maintenance-api";

export const Route = createFileRoute("/health")({
  server: {
    handlers: {
      GET: async () => {
        const client = createApiClient(
          process.env["SUPABASE_URL"],
          process.env["SUPABASE_PUBLISHABLE_KEY"],
        );
        if (!client) return serviceUnavailableResponse();
        try {
          const database = await checkDatabase(client);
          return Response.json({
            status: database ? "ok" : "degraded",
            database,
            failure_model_available: false,
            anomaly_model_available: false,
            scoring_method: "rule-based screening",
            version: "1.0.0",
          });
        } catch {
          return serviceUnavailableResponse();
        }
      },
    },
  },
});