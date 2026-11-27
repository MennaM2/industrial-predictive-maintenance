import type { SupabaseClient } from "@supabase/supabase-js";

import type { Database } from "@/integrations/supabase/types";
import { createPublicDataClient } from "@/lib/public-data-client";

type MonitoringClient = SupabaseClient<Database>;

export function createApiClient(url: string | undefined, key: string | undefined) {
  if (!url || !key) return null;
  return createPublicDataClient(url, key);
}

export function parseLimit(request: Request, fallback: number, maximum: number): number | null {
  const raw = new URL(request.url).searchParams.get("limit");
  if (raw == null) return fallback;
  const value = Number(raw);
  return Number.isInteger(value) && value >= 1 && value <= maximum ? value : null;
}

export function sameOriginWriteAllowed(request: Request): boolean {
  const origin = request.headers.get("origin");
  const fetchSite = request.headers.get("sec-fetch-site");
  if (!origin || fetchSite === "cross-site") return false;
  try {
    return new URL(origin).origin === new URL(request.url).origin;
  } catch {
    return false;
  }
}

export function badLimitResponse(maximum: number): Response {
  return Response.json(
    { detail: `limit must be a whole number between 1 and ${maximum}.` },
    { status: 422 },
  );
}

export function serviceUnavailableResponse(): Response {
  return Response.json({ detail: "Monitoring data is temporarily unavailable." }, { status: 503 });
}

export function invalidPayloadResponse(): Response {
  return Response.json({ detail: "The sensor reading is invalid or outside its allowed range." }, {
    status: 422,
  });
}

export function clientForHealth(
  client: MonitoringClient | null,
): client is MonitoringClient {
  return client !== null;
}