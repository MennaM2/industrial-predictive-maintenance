CREATE TABLE public.readings (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  machine_id text NOT NULL CHECK (machine_id ~ '^[A-Za-z0-9_-]{1,32}$'),
  timestamp timestamptz NOT NULL DEFAULT now(),
  cycle integer NOT NULL CHECK (cycle >= 0),
  product_type text NOT NULL CHECK (product_type IN ('L', 'M', 'H')),
  air_temperature_k double precision NOT NULL CHECK (air_temperature_k BETWEEN 250 AND 350),
  process_temperature_k double precision NOT NULL CHECK (process_temperature_k BETWEEN 250 AND 400),
  rotational_speed_rpm double precision NOT NULL CHECK (rotational_speed_rpm BETWEEN 0 AND 10000),
  torque_nm double precision NOT NULL CHECK (torque_nm BETWEEN 0 AND 500),
  tool_wear_min double precision NOT NULL CHECK (tool_wear_min BETWEEN 0 AND 1000),
  vibration_mm_s double precision NOT NULL CHECK (vibration_mm_s BETWEEN 0 AND 100),
  pressure_bar double precision NOT NULL CHECK (pressure_bar BETWEEN 0 AND 100),
  source text NOT NULL DEFAULT 'api' CHECK (source IN ('api', 'simulator', 'direct', 'mqtt', 'modbus'))
);
GRANT SELECT, INSERT ON public.readings TO anon, authenticated;
GRANT ALL ON public.readings TO service_role;
ALTER TABLE public.readings ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Public can read synthetic readings" ON public.readings FOR SELECT TO anon, authenticated USING (true);
CREATE POLICY "Public can add bounded synthetic readings" ON public.readings FOR INSERT TO anon, authenticated WITH CHECK (true);

CREATE TABLE public.predictions (
  id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  reading_id bigint NOT NULL UNIQUE REFERENCES public.readings(id) ON DELETE CASCADE,
  machine_id text NOT NULL CHECK (machine_id ~ '^[A-Za-z0-9_-]{1,32}$'),
  timestamp timestamptz NOT NULL DEFAULT now(),
  cycle integer NOT NULL CHECK (cycle >= 0),
  failure_probability double precision NOT NULL CHECK (failure_probability BETWEEN 0 AND 1),
  failure_predicted boolean NOT NULL DEFAULT false,
  risk_level text NOT NULL CHECK (risk_level IN ('Low', 'Medium', 'High')),
  anomaly_score double precision NOT NULL CHECK (anomaly_score BETWEEN 0 AND 1),
  anomaly_severity double precision NOT NULL CHECK (anomaly_severity >= 0),
  is_anomalous boolean NOT NULL DEFAULT false,
  anomaly_detector text NOT NULL,
  anomalous_sensors jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(anomalous_sensors) = 'array'),
  shap_contributions jsonb NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(shap_contributions) = 'array'),
  action text NOT NULL CHECK (action IN ('Immediate Inspection', 'Prioritize Maintenance', 'Schedule Inspection', 'Continue Monitoring')),
  priority smallint NOT NULL CHECK (priority BETWEEN 1 AND 4),
  health_status text NOT NULL CHECK (health_status IN ('Healthy', 'Warning', 'Critical')),
  rationale text NOT NULL
);
GRANT SELECT, INSERT ON public.predictions TO anon, authenticated;
GRANT ALL ON public.predictions TO service_role;
ALTER TABLE public.predictions ENABLE ROW LEVEL SECURITY;
CREATE POLICY "Public can read synthetic predictions" ON public.predictions FOR SELECT TO anon, authenticated USING (true);
CREATE POLICY "Public can add bounded synthetic predictions" ON public.predictions FOR INSERT TO anon, authenticated WITH CHECK (true);

CREATE INDEX readings_machine_cycle_idx ON public.readings (machine_id, cycle DESC);
CREATE INDEX predictions_machine_cycle_idx ON public.predictions (machine_id, cycle DESC);
CREATE INDEX predictions_anomaly_idx ON public.predictions (is_anomalous, id DESC);
CREATE INDEX predictions_priority_idx ON public.predictions (priority, id DESC);