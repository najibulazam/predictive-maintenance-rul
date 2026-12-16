export type FleetRow = {
  engine_id: string;
  subset: string;
  unit: number;
  cycles: number;
  pred_rul: number;
  true_rul: number;
  failure_prob: number;
  health_score: number;
  anomaly: boolean;
  level: string;
};

export type ShapItem = { feature?: string; sensor?: string; label: string; value?: number; shap: number };
export type ShapPack = { base_value: number; top_features: ShapItem[]; by_sensor: ShapItem[] };

export type EngineDetail = {
  engine_id: string;
  subset: string;
  cycle: number;
  current: {
    pred_rul: number;
    true_rul: number;
    failure_prob: number;
    health_score: number;
    anomaly_score: number;
    anomaly: boolean;
    op_cond: number;
  };
  thresholds: { failure_prob: number; fail_horizon: number; rul_cap: number };
  recommendation: { level: string; title: string; action: string };
  history: {
    cycle: number[];
    pred_rul: number[];
    rul: number[];
    failure_prob: number[];
    health_score: number[];
    anomaly_norm: number[];
  };
  sensors: Record<string, { label: string; group: string; values: number[]; normalized: number[] }>;
  sensor_cycles: number[];
  explanation: { rul: ShapPack; failure: ShapPack };
  explain_latency_ms: number;
};

export type ImsSeries = {
  timestamp: string[];
  hours_to_end: number[];
  life_frac: number[];
  anomaly_score: number[];
  vib_rms: number[];
  vib_kurtosis: number[];
  vib_p2p: number[];
  vib_env_bpfo: number[];
  vib_env_bpfi: number[];
  vib_env_bsf: number[];
  vib_crest: number[];
  alarm: boolean[];
  threshold: number;
  failed: boolean;
  failure_mode: string;
};

async function get<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json();
}

export const api = {
  fleet: () => get<FleetRow[]>("/api/fleet"),
  engine: (id: string, cycle?: number) =>
    get<EngineDetail>(`/api/engines/${id}${cycle !== undefined ? `?cycle=${cycle}` : ""}`),
  metrics: () => get<any>("/api/metrics"),
  ims: (test: number, bearing: number) => get<ImsSeries>(`/api/ims/${test}/${bearing}`),
};
