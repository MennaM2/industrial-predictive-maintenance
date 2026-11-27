import { describe, expect, it } from "vitest";

import { assessReading, classifyRisk, type SensorReading } from "@/lib/maintenance-logic";

const baselineReading: SensorReading = {
  machine_id: "M001",
  cycle: 1,
  product_type: "L",
  air_temperature_k: 298,
  process_temperature_k: 308,
  rotational_speed_rpm: 1650,
  torque_nm: 42,
  tool_wear_min: 45,
  vibration_mm_s: 2.5,
  pressure_bar: 1.55,
};

describe("predictive maintenance screening rules", () => {
  it("preserves the source risk thresholds", () => {
    expect(classifyRisk(0.07881207716353957)).toBe("Medium");
    expect(classifyRisk(0.18964964131414058)).toBe("High");
  });

  it("keeps ordinary readings healthy and free of anomaly alerts", () => {
    const result = assessReading(baselineReading);

    expect(result.risk_level).toBe("Low");
    expect(result.is_anomalous).toBe(false);
    expect(result.action).toBe("Continue Monitoring");
    expect(result.priority).toBe(4);
  });

  it("prioritizes maintenance for a high-risk sensor reading", () => {
    const result = assessReading({ ...baselineReading, tool_wear_min: 900 });

    expect(result.risk_level).toBe("High");
    expect(result.action).toBe("Prioritize Maintenance");
    expect(result.priority).toBe(2);
  });

  it("raises an immediate inspection for a severe anomaly without calling it a failure", () => {
    const result = assessReading({
      ...baselineReading,
      process_temperature_k: 370,
      rotational_speed_rpm: 560,
      torque_nm: 145,
      vibration_mm_s: 9.2,
      pressure_bar: 0.55,
    });

    expect(result.is_anomalous).toBe(true);
    expect(result.action).toBe("Immediate Inspection");
    expect(result.priority).toBe(1);
    expect(result.rationale).toContain("does not confirm a failure");
  });
});