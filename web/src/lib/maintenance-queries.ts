import { queryOptions } from "@tanstack/react-query";

import { getMonitoringSnapshot } from "@/lib/maintenance.functions";

export const monitoringSnapshotQuery = queryOptions({
  queryKey: ["machine-monitoring", "snapshot"],
  queryFn: () => getMonitoringSnapshot(),
  staleTime: 15_000,
});