import { createFileRoute } from "@tanstack/react-router";

import { saveAssessments } from "@/lib/maintenance-data";
import {
  createApiClient,
  invalidPayloadResponse,
  sameOriginWriteAllowed,
  serviceUnavailableResponse,
} from "@/lib/maintenance-api";
import { sensorReadingSchema } from "@/lib/maintenance-logic";

export const Route = createFileRoute("/predict")({
  server: {
    handlers: {
      POST: async ({ request }) => {
        if (!sameOriginWriteAllowed(request)) {
          return Response.json(
            { detail: "Prediction submissions must come from this app's own page." },
            { status: 403 },
          );
        }
        let body: unknown;
        try {
          body = await request.json();
        } catch {
          return invalidPayloadResponse();
        }
        const parsed = sensorReadingSchema.safeParse(body);
        if (!parsed.success) return invalidPayloadResponse();
        const client = createApiClient(
          process.env["SUPABASE_URL"],
          process.env["SUPABASE_PUBLISHABLE_KEY"],
        );
        if (!client) return serviceUnavailableResponse();
        try {
          const [record] = await saveAssessments(client, [parsed.data], "api");
          if (!record) return serviceUnavailableResponse();
          return Response.json({ ...record, prediction_id: record.id, scoring_method: "rule-based screening" });
        } catch {
          return serviceUnavailableResponse();
        }
      },
    },
  },
});