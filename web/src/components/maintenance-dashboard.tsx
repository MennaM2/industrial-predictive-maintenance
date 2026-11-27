import { useEffect, useMemo, useState, type ReactNode } from "react";
import { useQueryClient } from "@tanstack/react-query";
import { useServerFn } from "@tanstack/react-start";
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  ArrowDownToLine,
  ArrowUpRight,
  BarChart3,
  BellRing,
  Check,
  ChevronRight,
  Factory,
  Gauge,
  History,
  RefreshCw,
  ShieldCheck,
  Wrench,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip as ChartTooltip,
  XAxis,
  YAxis,
} from "recharts";

import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from "@/components/ui/tooltip";
import { cn } from "@/lib/utils";
import type { MachinePrediction, MonitoringSnapshot } from "@/lib/maintenance-data";
import { monitoringSnapshotQuery } from "@/lib/maintenance-queries";
import { runFleetSimulation } from "@/lib/maintenance.functions";
import { anomalyThreshold, riskThresholds } from "@/lib/maintenance-logic";

type ViewKey = "overview" | "fleet" | "anomalies" | "maintenance" | "rul" | "explainability" | "history";

const navItems = [
  { id: "overview", label: "Overview", icon: Activity },
  { id: "fleet", label: "Machine detail", icon: Factory },
  { id: "anomalies", label: "Anomalies", icon: AlertTriangle },
  { id: "maintenance", label: "Maintenance", icon: Wrench },
  { id: "rul", label: "RUL replay", icon: Gauge },
  { id: "explainability", label: "Explainability", icon: BarChart3 },
  { id: "history", label: "History", icon: History },
] satisfies Array<{ id: ViewKey; label: string; icon: typeof Activity }>;

const archivedModelImportance = [
  { feature: "Rotational speed", importance: 0.10177923438722519 },
  { feature: "Mechanical power", importance: 0.09178058915875477 },
  { feature: "Torque", importance: 0.07776809471059354 },
  { feature: "Tool wear", importance: 0.07147337943099555 },
  { feature: "Torque × wear", importance: 0.06311772456670843 },
  { feature: "Temperature difference", importance: 0.06251193017397895 },
  { feature: "Air temperature", importance: 0.02998353091207082 },
  { feature: "Process temperature", importance: 0.012501065073415921 },
  { feature: "Product type", importance: 0.0047468774619924626 },
];

function formatTimestamp(value: string): string {
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "—";
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
    timeZone: "UTC",
  }).format(date);
}

function statusClass(status: MachinePrediction["health_status"]): string {
  if (status === "Critical") return "border-status-critical/40 bg-status-critical/10 text-status-critical";
  if (status === "Warning") return "border-status-warning/40 bg-status-warning/10 text-status-warning";
  return "border-status-healthy/35 bg-status-healthy/10 text-status-healthy";
}

function StatusBadge({ status }: { status: MachinePrediction["health_status"] }) {
  const dotClass = status === "Critical"
    ? "bg-status-critical"
    : status === "Warning"
      ? "bg-status-warning"
      : "bg-status-healthy";
  return (
    <Badge variant="outline" className={cn("gap-2 whitespace-nowrap", statusClass(status))}>
      <span aria-hidden="true" className={cn("size-1.5 rounded-full", dotClass)} />
      {status}
    </Badge>
  );
}

function RiskValue({ value }: { value: number }) {
  const tone = value >= riskThresholds.decision
    ? "text-status-critical"
    : value >= riskThresholds.medium
      ? "text-status-warning"
      : "text-status-healthy";
  return <span className={cn("font-mono tabular-nums", tone)}>{(value * 100).toFixed(1)}%</span>;
}

function SectionHeading({
  eyebrow,
  title,
  detail,
  action,
}: {
  eyebrow: string;
  title: string;
  detail?: string;
  action?: ReactNode;
}) {
  return (
    <div className="mb-4 flex flex-wrap items-end justify-between gap-3">
      <div>
        <p className="font-mono text-[11px] uppercase text-muted-foreground">{eyebrow}</p>
        <h2 className="mt-1 text-lg font-semibold text-foreground">{title}</h2>
        {detail ? <p className="mt-1 max-w-2xl text-sm text-muted-foreground">{detail}</p> : null}
      </div>
      {action}
    </div>
  );
}

function EmptyState({
  icon: Icon,
  title,
  detail,
  action,
}: {
  icon: typeof Activity;
  title: string;
  detail: string;
  action?: ReactNode;
}) {
  return (
    <div className="flex min-h-56 flex-col items-center justify-center border border-dashed border-border px-5 py-10 text-center">
      <div className="mb-4 grid size-11 place-items-center border border-border bg-secondary/60 text-muted-foreground">
        <Icon className="size-5" aria-hidden="true" />
      </div>
      <h3 className="text-base font-semibold text-foreground">{title}</h3>
      <p className="mt-2 max-w-lg text-sm leading-6 text-muted-foreground">{detail}</p>
      {action ? <div className="mt-5">{action}</div> : null}
    </div>
  );
}

function MachineTable({
  records,
  onSelect,
  selectedMachine,
}: {
  records: MachinePrediction[];
  onSelect?: (machineId: string) => void;
  selectedMachine?: string | undefined;
}) {
  if (records.length === 0) {
    return (
      <EmptyState
        icon={Factory}
        title="No readings yet"
        detail="The source project starts empty until its simulator runs. Generate a synthetic batch to populate the machine list."
      />
    );
  }

  return (
    <div className="overflow-hidden border-y border-border">
      <Table>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead>Machine</TableHead>
            <TableHead>Status</TableHead>
            <TableHead>Risk score</TableHead>
            <TableHead>Cycle</TableHead>
            <TableHead>Signal</TableHead>
            <TableHead className="min-w-52">Recommended action</TableHead>
            {onSelect ? <TableHead className="w-12" /> : null}
          </TableRow>
        </TableHeader>
        <TableBody>
          {records.map((record) => (
            <TableRow
              key={`${record.machine_id}-${record.id}`}
              className={cn(selectedMachine === record.machine_id && "bg-accent/45")}
            >
              <TableCell className="font-mono font-semibold text-foreground">
                {record.machine_id}
              </TableCell>
              <TableCell><StatusBadge status={record.health_status} /></TableCell>
              <TableCell><RiskValue value={record.failure_probability} /></TableCell>
              <TableCell className="font-mono text-muted-foreground">{record.cycle}</TableCell>
              <TableCell>
                {record.is_anomalous ? (
                  <Badge variant="outline" className="border-status-warning/40 bg-status-warning/10 text-status-warning">
                    Unusual
                  </Badge>
                ) : (
                  <span className="text-xs text-muted-foreground">Normal</span>
                )}
              </TableCell>
              <TableCell className="text-sm text-foreground">{record.action}</TableCell>
              {onSelect ? (
                <TableCell>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    aria-label={`View ${record.machine_id} detail`}
                    onClick={() => onSelect(record.machine_id)}
                  >
                    <ChevronRight />
                  </Button>
                </TableCell>
              ) : null}
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function PredictionTable({ records }: { records: MachinePrediction[] }) {
  if (records.length === 0) {
    return (
      <EmptyState
        icon={BellRing}
        title="Nothing to review"
        detail="No records match this view yet. New synthetic readings will appear here when a cycle is generated."
      />
    );
  }

  return (
    <div className="overflow-hidden border-y border-border">
      <Table>
        <TableHeader>
          <TableRow className="hover:bg-transparent">
            <TableHead>UTC time</TableHead>
            <TableHead>Machine</TableHead>
            <TableHead>Cycle</TableHead>
            <TableHead>Screen score</TableHead>
            <TableHead>Condition</TableHead>
            <TableHead>Signal</TableHead>
            <TableHead className="min-w-52">Recommended action</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {records.map((record) => (
            <TableRow key={record.id}>
              <TableCell className="whitespace-nowrap font-mono text-xs text-muted-foreground">
                {formatTimestamp(record.timestamp)}
              </TableCell>
              <TableCell className="font-mono font-semibold">{record.machine_id}</TableCell>
              <TableCell className="font-mono text-muted-foreground">{record.cycle}</TableCell>
              <TableCell><RiskValue value={record.failure_probability} /></TableCell>
              <TableCell><StatusBadge status={record.health_status} /></TableCell>
              <TableCell>
                {record.is_anomalous ? (
                  <span className="text-xs font-medium text-status-warning">Unusual</span>
                ) : (
                  <span className="text-xs text-muted-foreground">Normal</span>
                )}
              </TableCell>
              <TableCell className="text-sm">{record.action}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </div>
  );
}

function ScreeningTrend({ records }: { records: MachinePrediction[] }) {
  const data = useMemo(() => {
    const cycles = new Map<number, { total: number; count: number }>();
    for (const record of records) {
      const entry = cycles.get(record.cycle) ?? { total: 0, count: 0 };
      entry.total += record.failure_probability;
      entry.count += 1;
      cycles.set(record.cycle, entry);
    }
    return [...cycles.entries()]
      .map(([cycle, value]) => ({ cycle, score: value.total / value.count }))
      .sort((left, right) => left.cycle - right.cycle)
      .slice(-48);
  }, [records]);

  if (data.length === 0) {
    return (
      <EmptyState
        icon={Activity}
        title="Waiting for the first cycle"
        detail="Risk scores will be plotted here after synthetic readings are recorded."
      />
    );
  }

  return (
    <div className="h-64 w-full" role="img" aria-label="Risk score by cycle">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 12, bottom: 0, left: -18 }}>
          <CartesianGrid stroke="var(--color-grid-line)" vertical={false} />
          <XAxis
            dataKey="cycle"
            tickLine={false}
            axisLine={false}
            minTickGap={24}
            tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
          />
          <YAxis
            domain={[0, 1]}
            tickLine={false}
            axisLine={false}
            tickFormatter={(value: number) => `${Math.round(value * 100)}%`}
            tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
          />
          <ChartTooltip
            contentStyle={{
              background: "var(--color-popover)",
              border: "1px solid var(--color-border)",
              borderRadius: 4,
              color: "var(--color-foreground)",
            }}
            formatter={(value) => [`${(Number(value) * 100).toFixed(1)}%`, "Risk score"]}
            labelFormatter={(label) => `Cycle ${label}`}
          />
          <ReferenceLine y={riskThresholds.medium} stroke="var(--color-status-warning)" strokeDasharray="4 4" />
          <ReferenceLine y={riskThresholds.decision} stroke="var(--color-status-critical)" strokeDasharray="4 4" />
          <Line
            type="monotone"
            dataKey="score"
            stroke="var(--color-chart-1)"
            strokeWidth={2}
            dot={false}
            activeDot={{ r: 4, fill: "var(--color-chart-1)" }}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function SensorHistoryChart({ records }: { records: MachinePrediction[] }) {
  if (records.length === 0) {
    return <p className="py-8 text-sm text-muted-foreground">No machine history is available yet.</p>;
  }
  const data = records.slice(-80).map((record) => ({
    cycle: record.cycle,
    vibration: record.vibration_mm_s,
    processTemperature: record.process_temperature_k,
  }));
  return (
    <div className="h-64 w-full" role="img" aria-label="Selected machine sensor history">
      <ResponsiveContainer width="100%" height="100%">
        <LineChart data={data} margin={{ top: 12, right: 12, bottom: 0, left: -18 }}>
          <CartesianGrid stroke="var(--color-grid-line)" vertical={false} />
          <XAxis
            dataKey="cycle"
            tickLine={false}
            axisLine={false}
            minTickGap={24}
            tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
          />
          <YAxis
            yAxisId="vibration"
            tickLine={false}
            axisLine={false}
            tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
          />
          <YAxis
            yAxisId="temperature"
            orientation="right"
            tickLine={false}
            axisLine={false}
            tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
          />
          <ChartTooltip
            contentStyle={{
              background: "var(--color-popover)",
              border: "1px solid var(--color-border)",
              borderRadius: 4,
              color: "var(--color-foreground)",
            }}
          />
          <Line
            yAxisId="vibration"
            type="monotone"
            dataKey="vibration"
            name="Vibration (mm/s)"
            stroke="var(--color-chart-2)"
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
          />
          <Line
            yAxisId="temperature"
            type="monotone"
            dataKey="processTemperature"
            name="Process temperature (K)"
            stroke="var(--color-chart-3)"
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}

function AnomalySensors({ record }: { record: MachinePrediction }) {
  const sensors = record.anomalous_sensors.map((item) => item.sensor.replaceAll("_", " "));
  return <span>{sensors.length > 0 ? sensors.join(", ") : "No unusual sensors"}</span>;
}

function saveHistoryCsv(records: MachinePrediction[]) {
  const fields = [
    "timestamp",
    "machine_id",
    "cycle",
    "failure_probability",
    "risk_level",
    "is_anomalous",
    "action",
    "health_status",
    "process_temperature_k",
    "vibration_mm_s",
    "pressure_bar",
  ] as const;
  const csv = [
    fields.join(","),
    ...records.map((record) =>
      fields
        .map((field) => {
          const value = String(record[field] ?? "");
          return `"${value.replaceAll('"', '""')}"`;
        })
        .join(","),
    ),
  ].join("\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv;charset=utf-8" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "machine-prediction-history.csv";
  anchor.click();
  URL.revokeObjectURL(url);
}

function OverviewView({
  snapshot,
  onOpenFleet,
  onOpenAnomalies,
  onOpenMaintenance,
}: {
  snapshot: MonitoringSnapshot;
  onOpenFleet: () => void;
  onOpenAnomalies: () => void;
  onOpenMaintenance: () => void;
}) {
  const counts = {
    healthy: snapshot.latest.filter((record) => record.health_status === "Healthy").length,
    warning: snapshot.latest.filter((record) => record.health_status === "Warning").length,
    critical: snapshot.latest.filter((record) => record.health_status === "Critical").length,
  };
  const metrics = [
    { label: "Monitored machines", value: snapshot.latest.length, icon: Factory, tone: "text-foreground" },
    { label: "Healthy", value: counts.healthy, icon: ShieldCheck, tone: "text-status-healthy" },
    { label: "Warning", value: counts.warning, icon: AlertTriangle, tone: "text-status-warning" },
    { label: "Critical", value: counts.critical, icon: AlertOctagon, tone: "text-status-critical" },
  ];

  return (
    <div className="space-y-8">
      <div className="grid grid-cols-2 gap-px overflow-hidden border border-border bg-border xl:grid-cols-4">
        {metrics.map(({ label, value, icon: Icon, tone }, index) => (
          <div
            key={label}
            className={cn(
              "min-w-0 bg-panel px-4 py-4 sm:px-5",
            )}
          >
            <div className="flex items-center justify-between gap-3">
              <p className="text-xs font-medium uppercase text-muted-foreground">{label}</p>
              <Icon className={cn("size-4 shrink-0", tone)} aria-hidden="true" />
            </div>
            <p className={cn("mt-2 font-mono text-3xl font-semibold tabular-nums", tone)}>{value}</p>
          </div>
        ))}
      </div>

      <div className="grid gap-8 xl:grid-cols-[minmax(0,1.55fr)_minmax(280px,0.85fr)]">
        <section className="min-w-0" aria-label="Screening trend">
          <SectionHeading
            eyebrow="Fleet trend"
            title="Fleet risk score"
            detail="Per-cycle average across the most recent records. Reference lines show the source project's review bands."
          />
          <ScreeningTrend records={snapshot.history} />
        </section>

        <section className="min-w-0 border-t border-border pt-6 xl:border-l xl:border-t-0 xl:pl-7 xl:pt-0" aria-label="Maintenance queue preview">
          <SectionHeading
            eyebrow="Action queue"
            title="Needs review"
            action={(
              <Button type="button" variant="ghost" size="sm" onClick={onOpenMaintenance}>
                View queue <ArrowUpRight aria-hidden="true" />
              </Button>
            )}
          />
          {snapshot.maintenance.length === 0 ? (
            <div className="flex min-h-40 items-center gap-3 border-y border-border py-5 text-sm text-muted-foreground">
              <Check className="size-4 shrink-0 text-status-healthy" aria-hidden="true" />
              No machine currently needs action.
            </div>
          ) : (
            <div className="divide-y divide-border border-y border-border">
              {snapshot.maintenance.slice(0, 5).map((record) => (
                <div key={record.id} className="flex items-start justify-between gap-4 py-4">
                  <div className="min-w-0">
                    <div className="flex flex-wrap items-center gap-2">
                      <span className="font-mono font-semibold text-foreground">{record.machine_id}</span>
                      <StatusBadge status={record.health_status} />
                    </div>
                    <p className="mt-1 truncate text-sm text-muted-foreground">{record.action}</p>
                  </div>
                  <RiskValue value={record.failure_probability} />
                </div>
              ))}
            </div>
          )}
        </section>
      </div>

      <section className="border-t border-border pt-6" aria-label="Machine fleet">
        <SectionHeading
          eyebrow="Current fleet"
          title="Machine status"
          action={(
            <Button type="button" variant="ghost" size="sm" onClick={onOpenFleet}>
              Machine detail <ArrowUpRight aria-hidden="true" />
            </Button>
          )}
        />
        <MachineTable records={snapshot.latest} />
      </section>

      <section className="border-t border-border pt-6" aria-label="Recent anomalies">
        <SectionHeading
          eyebrow="Signal watch"
          title="Recent unusual readings"
          detail="An anomaly is a departure from a synthetic baseline, not a confirmed machine failure."
          action={(
            <Button type="button" variant="ghost" size="sm" onClick={onOpenAnomalies}>
              All anomalies <ArrowUpRight aria-hidden="true" />
            </Button>
          )}
        />
        {snapshot.anomalies.length > 0 ? (
          <PredictionTable records={snapshot.anomalies.slice(0, 5)} />
        ) : (
          <div className="border-y border-border py-5 text-sm text-muted-foreground">
            No unusual readings recorded.
          </div>
        )}
      </section>
    </div>
  );
}

function FleetView({
  snapshot,
  selectedMachine,
  onSelectMachine,
}: {
  snapshot: MonitoringSnapshot;
  selectedMachine: string | undefined;
  onSelectMachine: (machineId: string) => void;
}) {
  const currentMachine = selectedMachine ?? snapshot.latest[0]?.machine_id;
  const selectedRecord = snapshot.latest.find((record) => record.machine_id === currentMachine);
  const machineReadings = snapshot.history
    .filter((record) => record.machine_id === currentMachine)
    .sort((left, right) => left.cycle - right.cycle);

  return (
    <div className="space-y-8">
      <section aria-label="Machine status">
        <SectionHeading
          eyebrow="Fleet register"
          title="Latest machine status"
          detail="Select a machine to inspect its recent sensor behavior and recommendation rationale."
        />
        <MachineTable
          records={snapshot.latest}
          selectedMachine={currentMachine}
          onSelect={onSelectMachine}
        />
      </section>

      <section className="border-t border-border pt-6" aria-label="Machine detail">
        <SectionHeading
          eyebrow="Machine detail"
          title={currentMachine ?? "No machine selected"}
          detail={selectedRecord?.rationale ?? "Run the simulator to create machine history."}
          action={selectedRecord ? <StatusBadge status={selectedRecord.health_status} /> : undefined}
        />
        {selectedRecord ? (
          <>
            <div className="grid grid-cols-2 border-y border-border md:grid-cols-4">
              <SensorMetric label="Risk score" value={`${(selectedRecord.failure_probability * 100).toFixed(1)}%`} />
              <SensorMetric label="Cycle" value={String(selectedRecord.cycle)} />
              <SensorMetric label="Vibration" value={`${selectedRecord.vibration_mm_s.toFixed(2)} mm/s`} />
              <SensorMetric label="Pressure" value={`${selectedRecord.pressure_bar.toFixed(2)} bar`} />
            </div>
            <div className="mt-6">
              <SectionHeading
                eyebrow="Recent history"
                title="Vibration and process temperature"
                detail="Vibration and pressure are synthetic signals; no equipment is connected."
              />
              <SensorHistoryChart records={machineReadings} />
            </div>
          </>
        ) : (
          <EmptyState
            icon={Factory}
            title="No machine readings yet"
            detail="Generate a synthetic cycle to create the first fleet records."
          />
        )}
      </section>
    </div>
  );
}

function SensorMetric({ label, value }: { label: string; value: string }) {
  return (
    <div className="min-w-0 border-b border-border px-4 py-4 first:pl-0 md:border-b-0 md:border-r md:last:border-r-0">
      <p className="text-xs text-muted-foreground">{label}</p>
      <p className="mt-2 break-words font-mono text-lg font-semibold tabular-nums text-foreground">{value}</p>
    </div>
  );
}

function AnomaliesView({ snapshot }: { snapshot: MonitoringSnapshot }) {
  return (
    <section>
      <SectionHeading
        eyebrow="Signal watch"
        title="Anomaly register"
        detail={`Rule screen threshold ${anomalyThreshold.toFixed(3)}. Unusual behavior triggers inspection, never an automatic repair order.`}
      />
      {snapshot.anomalies.length > 0 ? (
        <div className="overflow-hidden border-y border-border">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>UTC time</TableHead>
                <TableHead>Machine</TableHead>
                <TableHead>Cycle</TableHead>
                <TableHead>Signal score</TableHead>
                <TableHead>Severity</TableHead>
                <TableHead className="min-w-52">Unusual sensors</TableHead>
                <TableHead>Action</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {snapshot.anomalies.map((record) => (
                <TableRow key={record.id}>
                  <TableCell className="whitespace-nowrap font-mono text-xs text-muted-foreground">
                    {formatTimestamp(record.timestamp)}
                  </TableCell>
                  <TableCell className="font-mono font-semibold">{record.machine_id}</TableCell>
                  <TableCell className="font-mono text-muted-foreground">{record.cycle}</TableCell>
                  <TableCell className="font-mono text-status-warning">{record.anomaly_score.toFixed(3)}</TableCell>
                  <TableCell className="font-mono">{record.anomaly_severity.toFixed(2)}</TableCell>
                  <TableCell className="text-sm text-muted-foreground"><AnomalySensors record={record} /></TableCell>
                  <TableCell className="text-sm">{record.action}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : (
        <EmptyState
          icon={AlertTriangle}
          title="No unusual readings"
          detail="The source simulator injects synthetic signal spikes for inspection workflows. No reading is treated as a confirmed failure."
        />
      )}
    </section>
  );
}

function MaintenanceView({ snapshot }: { snapshot: MonitoringSnapshot }) {
  return (
    <section>
      <SectionHeading
        eyebrow="Worklist"
        title="Maintenance queue"
        detail="Priority 1 is most urgent. Anomaly findings create inspection recommendations, not repair orders."
      />
      {snapshot.maintenance.length > 0 ? (
        <div className="overflow-hidden border-y border-border">
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead>Priority</TableHead>
                <TableHead>Machine</TableHead>
                <TableHead>Condition</TableHead>
                <TableHead>Risk score</TableHead>
                <TableHead>Action</TableHead>
                <TableHead className="min-w-60">Rationale</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {snapshot.maintenance.map((record) => (
                <TableRow key={record.id}>
                  <TableCell className="font-mono font-semibold text-status-critical">P{record.priority}</TableCell>
                  <TableCell className="font-mono font-semibold">{record.machine_id}</TableCell>
                  <TableCell><StatusBadge status={record.health_status} /></TableCell>
                  <TableCell><RiskValue value={record.failure_probability} /></TableCell>
                  <TableCell className="font-medium">{record.action}</TableCell>
                  <TableCell className="max-w-sm text-sm text-muted-foreground">{record.rationale}</TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </div>
      ) : (
        <EmptyState
          icon={Wrench}
          title="No action required"
          detail="Machines enter this queue when the recommendation rules call for an inspection or maintenance review."
        />
      )}
    </section>
  );
}

type RulRow = { unit: number; cycle: number; true_rul: number; predicted_rul: number };

function parseRulCsv(text: string): RulRow[] {
  const lines = text.trim().split(/\r?\n/);
  const header = (lines[0] ?? "").split(",");
  const unitIndex = header.indexOf("unit");
  const cycleIndex = header.indexOf("cycle");
  const trueIndex = header.indexOf("true_rul");
  const predictedIndex = header.indexOf("predicted_rul");
  if ([unitIndex, cycleIndex, trueIndex, predictedIndex].some((index) => index < 0)) return [];
  return lines.slice(1).flatMap((line) => {
    const cells = line.split(",");
    const row = {
      unit: Number(cells[unitIndex]),
      cycle: Number(cells[cycleIndex]),
      true_rul: Number(cells[trueIndex]),
      predicted_rul: Number(cells[predictedIndex]),
    };
    return Object.values(row).every(Number.isFinite) ? [row] : [];
  });
}

function RulView() {
  const [rows, setRows] = useState<RulRow[] | null>(null);
  const [failed, setFailed] = useState(false);
  const [selected, setSelected] = useState<number | null>(null);

  useEffect(() => {
    let cancelled = false;
    fetch("/data/rul_trajectories.csv")
      .then((response) => {
        if (!response.ok) throw new Error("not found");
        return response.text();
      })
      .then((text) => {
        if (cancelled) return;
        const parsed = parseRulCsv(text);
        if (parsed.length === 0) setFailed(true);
        else setRows(parsed);
      })
      .catch(() => {
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const units = useMemo(
    () => (rows ? [...new Set(rows.map((row) => row.unit))].sort((a, b) => a - b) : []),
    [rows],
  );
  const unit = selected ?? units[0] ?? null;
  const engineRows = useMemo(
    () =>
      rows && unit !== null
        ? rows.filter((row) => row.unit === unit).sort((a, b) => a.cycle - b.cycle)
        : [],
    [rows, unit],
  );
  const finalRows = useMemo(() => {
    const lastByUnit = new Map<number, RulRow>();
    for (const row of rows ?? []) {
      const current = lastByUnit.get(row.unit);
      if (!current || row.cycle > current.cycle) lastByUnit.set(row.unit, row);
    }
    return [...lastByUnit.values()];
  }, [rows]);
  const errors = finalRows.map((row) => row.predicted_rul - row.true_rul);
  const mae = errors.length ? errors.reduce((sum, e) => sum + Math.abs(e), 0) / errors.length : 0;
  const rmse = errors.length
    ? Math.sqrt(errors.reduce((sum, e) => sum + e * e, 0) / errors.length)
    : 0;
  const lastOfSelected = engineRows[engineRows.length - 1];

  return (
    <section>
      <SectionHeading
        eyebrow="Turbofan replay"
        title="Remaining useful life"
        detail="Saved predictions of the LSTM trained in the Python project on NASA C-MAPSS FD001 test engines (true RUL clipped at 125 cycles). These are stored outputs, not live inference."
        action={
          units.length > 0 ? (
            <label className="flex items-center gap-2 text-xs text-muted-foreground">
              Engine
              <select
                className="h-9 rounded-md border border-input bg-background px-3 font-mono text-sm text-foreground"
                value={unit ?? ""}
                onChange={(event) => setSelected(Number(event.target.value))}
              >
                {units.map((value) => (
                  <option key={value} value={value}>
                    {value}
                  </option>
                ))}
              </select>
            </label>
          ) : null
        }
      />
      {failed ? (
        <EmptyState
          icon={Gauge}
          title="RUL file not found"
          detail="Copy artifacts/rul_trajectories.csv (created by python -m src.models.train_rul) to web/public/data/rul_trajectories.csv and reload."
        />
      ) : rows === null ? (
        <EmptyState icon={Gauge} title="Loading RUL replay" detail="Reading the saved trajectories…" />
      ) : (
        <div className="space-y-6">
          <div className="grid grid-cols-1 border-y border-border sm:grid-cols-4">
            <SensorMetric label="Test engines" value={String(finalRows.length)} />
            <SensorMetric label="MAE at last cycle" value={`${mae.toFixed(2)} cycles`} />
            <SensorMetric label="RMSE at last cycle" value={`${rmse.toFixed(2)} cycles`} />
            <SensorMetric
              label={`Engine ${unit ?? "-"}: true / predicted`}
              value={
                lastOfSelected
                  ? `${lastOfSelected.true_rul.toFixed(0)} / ${lastOfSelected.predicted_rul.toFixed(0)}`
                  : "-"
              }
            />
          </div>
          <div className="h-72 w-full" role="img" aria-label="True and predicted remaining useful life by cycle">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={engineRows} margin={{ top: 12, right: 12, bottom: 0, left: -10 }}>
                <CartesianGrid stroke="var(--color-grid-line)" vertical={false} />
                <XAxis
                  dataKey="cycle"
                  tickLine={false}
                  axisLine={false}
                  minTickGap={24}
                  tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
                />
                <YAxis
                  tickLine={false}
                  axisLine={false}
                  tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
                />
                <ChartTooltip
                  contentStyle={{
                    background: "var(--color-popover)",
                    border: "1px solid var(--color-border)",
                    borderRadius: 4,
                    color: "var(--color-foreground)",
                  }}
                  labelFormatter={(label) => `Cycle ${label}`}
                  formatter={(value, name) => [`${Number(value).toFixed(1)} cycles`, String(name)]}
                />
                <Line
                  type="monotone"
                  dataKey="true_rul"
                  name="True RUL (clipped)"
                  stroke="var(--color-chart-2)"
                  strokeWidth={2}
                  dot={false}
                />
                <Line
                  type="monotone"
                  dataKey="predicted_rul"
                  name="LSTM prediction"
                  stroke="var(--color-chart-1)"
                  strokeWidth={2}
                  dot={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      )}
    </section>
  );
}

function ExplainabilityView({ snapshot }: { snapshot: MonitoringSnapshot }) {
  const current = snapshot.latest[0];
  const modelScored = current != null && current.anomaly_detector !== "rule-screen";
  const maxImportance = archivedModelImportance[0]?.importance ?? 1;
  return (
    <div className="space-y-9">
      <section>
        <SectionHeading
          eyebrow="Archived benchmark"
          title="Original AI4I model evaluation"
          detail="Test-split results of the trained Random Forest from the Python project (AI4I 2020, a synthetic benchmark). Live readings are scored by this model only when the model API is connected."
        />
        <div className="grid grid-cols-1 border-y border-border sm:grid-cols-3">
          <SensorMetric label="Test PR-AUC" value="0.874" />
          <SensorMetric label="Test recall" value="85.3%" />
          <SensorMetric label="Test Brier score" value="0.0095" />
        </div>
      </section>

      <section className="border-t border-border pt-6">
        <SectionHeading
          eyebrow="Source artifact"
          title="Global feature importance"
          detail="Mean absolute SHAP values of the trained Random Forest on its test split (from the Python project)."
        />
        <div className="h-[360px] w-full" role="img" aria-label="Archived model feature importance">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart
              data={archivedModelImportance}
              layout="vertical"
              margin={{ top: 8, right: 28, bottom: 8, left: 8 }}
            >
              <CartesianGrid stroke="var(--color-grid-line)" horizontal={false} />
              <XAxis
                type="number"
                domain={[0, maxImportance]}
                tickLine={false}
                axisLine={false}
                tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
              />
              <YAxis
                type="category"
                dataKey="feature"
                width={150}
                tickLine={false}
                axisLine={false}
                tick={{ fill: "var(--color-muted-foreground)", fontSize: 11 }}
              />
              <ChartTooltip
                contentStyle={{
                  background: "var(--color-popover)",
                  border: "1px solid var(--color-border)",
                  borderRadius: 4,
                  color: "var(--color-foreground)",
                }}
                formatter={(value) => [Number(value).toFixed(4), "Mean |SHAP|"]}
              />
              <Bar dataKey="importance" fill="var(--color-chart-2)" barSize={14} radius={[0, 2, 2, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      <section className="border-t border-border pt-6">
        <SectionHeading
          eyebrow={modelScored ? "Current prediction" : "Current screening"}
          title={current ? `${modelScored ? "SHAP drivers" : "Directional drivers"} · ${current.machine_id}` : "Drivers"}
          detail={
            modelScored
              ? "SHAP values from the trained Random Forest for this machine's latest reading. Positive values push the failure probability up."
              : "This record was scored by transparent sensor rules, not SHAP. These drivers are directional screening factors, not model explanations."
          }
        />
        {current?.shap_contributions.length ? (
          <div className="overflow-hidden border-y border-border">
            <Table>
              <TableHeader>
                <TableRow className="hover:bg-transparent">
                  <TableHead>Factor</TableHead>
                  <TableHead>Observed value</TableHead>
                  <TableHead>{modelScored ? "SHAP value" : "Relative contribution"}</TableHead>
                  <TableHead>Effect</TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                {current.shap_contributions.map((driver) => (
                  <TableRow key={driver.feature}>
                    <TableCell className="font-mono text-sm">{driver.feature.replaceAll("_", " ")}</TableCell>
                    <TableCell className="font-mono tabular-nums">{driver.value.toFixed(2)}</TableCell>
                    <TableCell className="font-mono tabular-nums text-status-info">{driver.shap_value.toFixed(3)}</TableCell>
                    <TableCell className="text-sm text-muted-foreground">{driver.direction}</TableCell>
                  </TableRow>
                ))}
              </TableBody>
            </Table>
          </div>
        ) : (
          <EmptyState
            icon={BarChart3}
            title="No current drivers"
            detail="Generate a synthetic reading to see which factors most influenced its score."
          />
        )}
      </section>
    </div>
  );
}

function HistoryView({ snapshot }: { snapshot: MonitoringSnapshot }) {
  return (
    <section>
      <SectionHeading
        eyebrow="Audit trail"
        title="Prediction history"
        detail={`${snapshot.history.length} most recent records from the current monitoring database.`}
        action={(
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={snapshot.history.length === 0}
            onClick={() => saveHistoryCsv(snapshot.history)}
          >
            <ArrowDownToLine aria-hidden="true" /> Export CSV
          </Button>
        )}
      />
      <PredictionTable records={snapshot.history} />
    </section>
  );
}

export function MaintenanceDashboard({ snapshot }: { snapshot: MonitoringSnapshot }) {
  const [activeView, setActiveView] = useState<ViewKey>("overview");
  const [selectedMachine, setSelectedMachine] = useState<string>();
  const [isRunning, setIsRunning] = useState(false);
  const [notice, setNotice] = useState<string>();
  const queryClient = useQueryClient();
  const simulate = useServerFn(runFleetSimulation);

  const generatedCount = useMemo(() => snapshot.history.length, [snapshot.history.length]);

  const runSimulation = async () => {
    setIsRunning(true);
    setNotice(undefined);
    try {
      const result = await simulate({ data: { cycles: 12 } });
      setNotice(`${result.created} fresh synthetic readings recorded across six machines.`);
      await queryClient.invalidateQueries({ queryKey: monitoringSnapshotQuery.queryKey });
    } catch {
      setNotice("The simulator could not save this batch. Check the database connection and try again.");
    } finally {
      setIsRunning(false);
    }
  };

  const currentView = navItems.find((item) => item.id === activeView);
  const ViewIcon = currentView?.icon ?? Activity;

  return (
    <TooltipProvider delayDuration={200}>
      <div className="min-h-screen bg-background text-foreground">
        <aside className="fixed inset-y-0 left-0 z-30 hidden w-60 flex-col border-r border-sidebar-border bg-sidebar lg:flex">
          <div className="flex h-20 items-center gap-3 border-b border-sidebar-border px-5">
            <div className="grid size-10 shrink-0 place-items-center border border-primary/45 bg-primary/10 text-primary">
              <Factory className="size-5" aria-hidden="true" />
            </div>
            <div className="min-w-0">
              <p className="font-mono text-xs font-semibold text-foreground">IPM / CONTROL</p>
              <p className="mt-1 truncate font-mono text-[10px] uppercase text-muted-foreground">Plant 01 · Monitoring</p>
            </div>
          </div>

          <nav className="space-y-1 px-3 py-5" aria-label="Monitoring views">
            {navItems.map(({ id, label, icon: Icon }) => (
              <Button
                key={id}
                type="button"
                variant="ghost"
                aria-current={activeView === id ? "page" : undefined}
                className={cn(
                  "h-10 w-full justify-start gap-3 rounded-sm border-l-2 border-transparent px-3 text-sm text-muted-foreground",
                  activeView === id && "border-l-primary bg-sidebar-accent text-foreground",
                )}
                onClick={() => setActiveView(id)}
              >
                <Icon className="size-4" aria-hidden="true" />
                {label}
              </Button>
            ))}
          </nav>

          <div className="mt-auto space-y-4 border-t border-sidebar-border px-5 py-5">
            <div>
              <p className="font-mono text-[11px] uppercase text-muted-foreground">Scoring</p>
              <div className="mt-2 flex items-center gap-2 text-sm text-foreground">
                <span aria-hidden="true" className="size-2 rounded-full bg-status-info" />
                {snapshot.scoring === "trained-models" ? "Trained models" : "Rule-based only"}
              </div>
            </div>
            <p className="text-xs leading-5 text-muted-foreground">Synthetic environment · no equipment connected</p>
          </div>
        </aside>

        <div className="min-h-screen lg:pl-60">
          <header className="sticky top-0 z-20 flex min-h-16 items-center justify-between gap-4 border-b border-border bg-background/95 px-4 backdrop-blur sm:px-6">
            <div className="flex min-w-0 items-center gap-3 lg:hidden">
              <div className="grid size-8 shrink-0 place-items-center border border-primary/45 bg-primary/10 text-primary">
                <Factory className="size-4" aria-hidden="true" />
              </div>
              <span className="truncate font-mono text-xs font-semibold">IPM / CONTROL</span>
            </div>
            <div className="hidden items-center gap-2 font-mono text-xs uppercase text-muted-foreground lg:flex">
              <span className="size-2 rounded-full bg-status-healthy" aria-hidden="true" />
              Database connected
            </div>
            <div className="ml-auto flex items-center gap-2">
              <div className="hidden items-center gap-2 text-xs text-muted-foreground sm:flex">
                <span className="size-2 rounded-full bg-status-info" aria-hidden="true" />
                {generatedCount} recent records
              </div>
              <Tooltip>
                <TooltipTrigger asChild>
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon"
                    aria-label="Refresh monitoring data"
                    onClick={() => queryClient.invalidateQueries({ queryKey: monitoringSnapshotQuery.queryKey })}
                  >
                    <RefreshCw aria-hidden="true" />
                  </Button>
                </TooltipTrigger>
                <TooltipContent>Refresh monitoring data</TooltipContent>
              </Tooltip>
              <Button type="button" size="sm" disabled={isRunning} onClick={runSimulation}>
                <Activity aria-hidden="true" />
                <span className="hidden sm:inline">{isRunning ? "Generating…" : "Generate 12 cycles"}</span>
                <span className="sm:hidden">{isRunning ? "Working…" : "Generate"}</span>
              </Button>
            </div>
          </header>

          <nav className="flex gap-1 overflow-x-auto border-b border-border bg-sidebar/70 px-3 py-2 lg:hidden" aria-label="Monitoring views">
            {navItems.map(({ id, label, icon: Icon }) => (
              <Button
                key={id}
                type="button"
                variant="ghost"
                size="sm"
                aria-current={activeView === id ? "page" : undefined}
                className={cn(
                  "shrink-0 gap-2 rounded-sm text-muted-foreground",
                  activeView === id && "bg-sidebar-accent text-foreground",
                )}
                onClick={() => setActiveView(id)}
              >
                <Icon aria-hidden="true" />
                {label}
              </Button>
            ))}
          </nav>

          <main className="mx-auto max-w-[1680px] px-4 pb-16 pt-5 sm:px-6 sm:pt-7">
            <section className="mb-5 flex flex-col gap-4 border-b border-border pb-5 sm:flex-row sm:items-end sm:justify-between">
              <div>
                <p className="font-mono text-[11px] font-semibold uppercase text-primary">Plant 01 · Operations</p>
                <div className="mt-2 flex items-center gap-3">
                  <ViewIcon className="size-5 text-primary" aria-hidden="true" />
                  <h1 className="text-2xl font-semibold text-foreground sm:text-3xl">Machine health</h1>
                </div>
                <p className="mt-2 max-w-2xl text-sm text-muted-foreground">
                  Predictive maintenance monitoring for a six-machine synthetic fleet.
                </p>
              </div>
              <div className="flex shrink-0 items-center gap-2 self-start border border-primary/30 bg-primary/5 px-3 py-2 sm:self-auto">
                <span className="size-2 rounded-full bg-status-info" aria-hidden="true" />
                <span className="font-mono text-xs font-semibold uppercase text-primary">Simulation / Active</span>
              </div>
            </section>

          

            {notice ? (
              <div role="status" className="mb-6 border border-border bg-secondary/50 px-4 py-3 text-sm text-foreground">
                {notice}
              </div>
            ) : null}

            <div className="mb-6 flex items-center justify-between gap-3 border-b border-border pb-4">
              <div>
                <p className="font-mono text-[11px] font-semibold uppercase text-primary">Operations view</p>
                <h2 className="mt-1 text-lg font-semibold text-foreground">{currentView?.label ?? "Overview"}</h2>
              </div>
              {snapshot.latest.length === 0 ? (
                <Button type="button" variant="outline" onClick={runSimulation} disabled={isRunning}>
                  <Activity aria-hidden="true" />
                  {isRunning ? "Generating…" : "Generate synthetic readings"}
                </Button>
              ) : null}
            </div>

            {activeView === "overview" ? (
              <OverviewView
                snapshot={snapshot}
                onOpenFleet={() => setActiveView("fleet")}
                onOpenAnomalies={() => setActiveView("anomalies")}
                onOpenMaintenance={() => setActiveView("maintenance")}
              />
            ) : null}
            {activeView === "fleet" ? (
              <FleetView
                snapshot={snapshot}
                selectedMachine={selectedMachine}
                onSelectMachine={setSelectedMachine}
              />
            ) : null}
            {activeView === "anomalies" ? <AnomaliesView snapshot={snapshot} /> : null}
            {activeView === "maintenance" ? <MaintenanceView snapshot={snapshot} /> : null}
            {activeView === "rul" ? <RulView /> : null}
            {activeView === "explainability" ? <ExplainabilityView snapshot={snapshot} /> : null}
            {activeView === "history" ? <HistoryView snapshot={snapshot} /> : null}
          </main>

          <footer className="border-t border-border px-4 py-4 text-xs text-muted-foreground sm:px-6">
            IPM · synthetic signals only
          </footer>
        </div>
      </div>
    </TooltipProvider>
  );
}