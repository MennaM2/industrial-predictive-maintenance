import { queryOptions, useSuspenseQuery } from "@tanstack/react-query";
import { createFileRoute } from "@tanstack/react-router";

import { MaintenanceDashboard } from "@/components/maintenance-dashboard";
import { getMonitoringSnapshot } from "@/lib/maintenance.functions";

const monitoringQuery = queryOptions({
  queryKey: ["machine-monitoring", "snapshot"],
  queryFn: () => getMonitoringSnapshot(),
  staleTime: 15_000,
});

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Industrial Predictive Maintenance | Machine Health" },
      {
        name: "description",
        content:
          "Monitor a synthetic industrial fleet with machine health, anomaly screening, maintenance recommendations, explanations, and prediction history.",
      },
      { property: "og:title", content: "Industrial Predictive Maintenance | Machine Health" },
      {
        property: "og:description",
        content:
          "A machine health dashboard for synthetic sensor readings, screening scores, anomalies, and maintenance review.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  loader: ({ context }) => context.queryClient.ensureQueryData(monitoringQuery),
  component: Index,
});

function Index() {
  const { data } = useSuspenseQuery(monitoringQuery);
  return <MaintenanceDashboard snapshot={data} />;
}
