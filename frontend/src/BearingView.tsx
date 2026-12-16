import { useEffect, useMemo, useState } from "react";
import { api, type ImsSeries } from "./api";
import Plot from "./Plot";
import type { Theme } from "./theme";

const BEARINGS: { test: number; bearing: number; note: string }[] = [
  { test: 1, bearing: 3, note: "Test 1 · Bearing 3 — inner-race failure" },
  { test: 1, bearing: 4, note: "Test 1 · Bearing 4 — roller-element failure" },
  { test: 2, bearing: 1, note: "Test 2 · Bearing 1 — outer-race failure" },
  { test: 3, bearing: 3, note: "Test 3 · Bearing 3 — outer-race failure" },
  { test: 1, bearing: 1, note: "Test 1 · Bearing 1 — survived" },
  { test: 2, bearing: 2, note: "Test 2 · Bearing 2 — survived" },
  { test: 3, bearing: 1, note: "Test 3 · Bearing 1 — survived" },
];

export default function BearingView({ theme, metrics }: { theme: Theme; metrics: any }) {
  const [sel, setSel] = useState(2);
  const [s, setS] = useState<ImsSeries>();
  const [err, setErr] = useState<string>();
  const b = BEARINGS[sel];
  useEffect(() => {
    setS(undefined);
    api.ims(b.test, b.bearing).then(setS).catch((e) => setErr(String(e)));
  }, [b.test, b.bearing]);

  const info = metrics?.ims?.bearings?.find((x: any) => x.test === b.test && x.bearing === b.bearing);
  const firstAlarm = useMemo(() => (s ? s.alarm.findIndex(Boolean) : -1), [s]);
  const x = s?.timestamp;
  const alarmShape = firstAlarm >= 0 && x ? [{ type: "line", x0: x[firstAlarm], x1: x[firstAlarm], yref: "paper", y0: 0, y1: 1,
    line: { color: theme.status.critical, width: 1.5, dash: "dot" } }] : [];
  const alarmNote = firstAlarm >= 0 && x ? [{ x: x[firstAlarm], yref: "paper", y: 1, text: "first persistent alarm",
    showarrow: false, xanchor: "right", yanchor: "bottom", font: { size: 11, color: theme.text2 } }] : [];

  return (
    <div className="stack">
      <div className="card">
        <div className="row-between">
          <div>
            <h2>Bearing run-to-failure monitoring (NASA IMS)</h2>
            <span className="muted">20 kHz vibration snapshots every 10 min · 2000 rpm · Isolation Forest trained on healthy early-life data only, never on the test being scored</span>
          </div>
          <select value={sel} onChange={(e) => setSel(Number(e.target.value))} aria-label="Bearing">
            {BEARINGS.map((bb, i) => <option key={i} value={i}>{bb.note}</option>)}
          </select>
        </div>
      </div>
      {err && <div className="card error">{err}</div>}
      {info && (
        <div className="kpis">
          <div className="kpi card"><div className="kpi-label">Run length</div><div className="kpi-value">{info.run_hours.toFixed(0)}<span className="kpi-unit"> h</span></div></div>
          <div className="kpi card"><div className="kpi-label">Outcome</div><div className="kpi-value kpi-text">{info.failed ? info.failure_mode : "no failure"}</div></div>
          <div className="kpi card"><div className="kpi-label">Early warning lead time</div>
            <div className="kpi-value">{info.first_alarm_hours_before_end != null ? info.first_alarm_hours_before_end.toFixed(0) : "—"}<span className="kpi-unit"> h</span></div>
            <div className="kpi-sub">before end of test</div></div>
          <div className="kpi card"><div className="kpi-label">False-alarm rate, first half of life</div>
            <div className="kpi-value">{(info.alarm_fraction_first_half * 100).toFixed(1)}<span className="kpi-unit">%</span></div></div>
        </div>
      )}
      {s && x && (
        <>
          <div className="card">
            <h3>Anomaly score (health indicator)</h3>
            <Plot theme={theme} height={260} data={[
              { x, y: s.anomaly_score, mode: "lines", name: "Anomaly score", line: { color: theme.series[0], width: 1.5 } },
            ]} layout={{
              shapes: [...alarmShape, { type: "line", xref: "paper", x0: 0, x1: 1, y0: s.threshold, y1: s.threshold,
                line: { color: theme.status.critical, width: 1, dash: "dash" } }] as any,
              annotations: [...alarmNote, { xref: "paper", x: 0, y: s.threshold, text: "alarm threshold", showarrow: false,
                xanchor: "left", yanchor: "bottom", font: { size: 11, color: theme.text2 } }] as any,
              yaxis: { title: { text: "Isolation Forest score" } },
            }} />
          </div>
          <div className="smalls smalls-3">
            {([
              ["vib_rms", "RMS (g)"], ["vib_kurtosis", "Kurtosis"], ["vib_p2p", "Peak-to-peak (g)"],
              ["vib_env_bpfo", "Envelope @ BPFO 236 Hz (log)"], ["vib_env_bpfi", "Envelope @ BPFI 297 Hz (log)"],
              ["vib_env_bsf", "Envelope @ BSF 280 Hz (log)"],
            ] as const).map(([k, label]) => (
              <div className="card" key={k}>
                <div className="small-title">{label}</div>
                <Plot theme={theme} height={180} data={[{ x, y: (s as any)[k], mode: "lines", name: label, line: { color: theme.series[0], width: 1.2 } }]}
                  layout={{ shapes: alarmShape as any, margin: { l: 48, r: 8, t: 8, b: 30 }, hovermode: "x" }} />
              </div>
            ))}
          </div>
        </>
      )}
      {metrics?.ims?.shap_failed_bearings && (
        <div className="card">
          <h3>What drove the alarm? (SHAP on the Isolation Forest, last 50 snapshots)</h3>
          <div className="grid4">
            {Object.entries(metrics.ims.shap_failed_bearings).map(([k, v]: any) => (
              <div key={k}>
                <div className="small-title">{k.replace("T", "Test ").replace("B", " · Bearing ")}</div>
                <ol className="shaplist">{v.map((f: any) => <li key={f.feature}><code>{f.feature.replace("vib_", "")}</code> <span className="muted">{f.contribution.toFixed(2)}</span></li>)}</ol>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
