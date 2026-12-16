import { useEffect, useMemo, useState } from "react";
import { api, type EngineDetail, type FleetRow, type ShapItem } from "./api";
import Plot from "./Plot";
import { LEVEL_ICON, LEVEL_LABEL, type Theme } from "./theme";

const GROUPS = ["temperature", "pressure", "speed", "flow"];

function StatusChip({ level }: { level: string }) {
  return (
    <span className={`chip chip-${level}`}>
      <span aria-hidden>{LEVEL_ICON[level]}</span> {LEVEL_LABEL[level]}
    </span>
  );
}

function Fleet({ rows, selected, onSelect }: { rows: FleetRow[]; selected?: string; onSelect: (id: string) => void }) {
  const [subset, setSubset] = useState("all");
  const [level, setLevel] = useState("all");
  const counts = useMemo(() => {
    const c: Record<string, number> = { critical: 0, warning: 0, watch: 0, healthy: 0 };
    rows.forEach((r) => (c[r.level] += 1));
    return c;
  }, [rows]);
  const shown = rows.filter((r) => (subset === "all" || r.subset === subset) && (level === "all" || r.level === level));
  return (
    <aside className="fleet card">
      <div className="fleet-head">
        <h2>Fleet</h2>
        <span className="muted">{rows.length} engines</span>
      </div>
      <div className="fleet-counts">
        {(["critical", "warning", "watch", "healthy"] as const).map((l) => (
          <button key={l} className={`count count-${l} ${level === l ? "on" : ""}`}
            onClick={() => setLevel(level === l ? "all" : l)}>
            <span className="count-n">{counts[l]}</span>
            <span className="count-l"><span aria-hidden>{LEVEL_ICON[l]}</span> {LEVEL_LABEL[l]}</span>
          </button>
        ))}
      </div>
      <select value={subset} onChange={(e) => setSubset(e.target.value)} aria-label="Fleet subset">
        <option value="all">All fleets (FD001–FD004)</option>
        <option value="FD001">FD001 · 1 condition, HPC fault</option>
        <option value="FD002">FD002 · 6 conditions, HPC fault</option>
        <option value="FD003">FD003 · 1 condition, HPC + fan</option>
        <option value="FD004">FD004 · 6 conditions, HPC + fan</option>
      </select>
      <div className="fleet-list" role="listbox">
        <div className="fleet-row fleet-row-head">
          <span>Engine</span><span>Health</span><span className="num">RUL</span>
        </div>
        {shown.map((r) => (
          <button key={r.engine_id} role="option" aria-selected={r.engine_id === selected}
            className={`fleet-row ${r.engine_id === selected ? "sel" : ""}`} onClick={() => onSelect(r.engine_id)}>
            <span className="eid"><span className={`dot dot-${r.level}`} aria-label={LEVEL_LABEL[r.level]} />{r.engine_id}</span>
            <span className="hbar"><span style={{ width: `${r.health_score}%` }} className={`hbar-fill fill-${r.level}`} />
              <span className="hbar-v">{r.health_score.toFixed(0)}</span></span>
            <span className="num">{r.pred_rul.toFixed(0)}</span>
          </button>
        ))}
      </div>
    </aside>
  );
}

function Kpi({ label, value, unit, sub, level }: { label: string; value: string; unit?: string; sub?: string; level?: string }) {
  return (
    <div className="kpi card">
      <div className="kpi-label">{label}</div>
      <div className="kpi-value">{value}<span className="kpi-unit">{unit}</span></div>
      {sub && <div className="kpi-sub">{level && <StatusChip level={level} />} {sub}</div>}
    </div>
  );
}

function ShapChart({ items, theme, positiveIsBad, title }: { items: ShapItem[]; theme: Theme; positiveIsBad: boolean; title: string }) {
  const it = [...items].reverse();
  const bad = theme.series[7], good = theme.series[0];
  return (
    <Plot theme={theme} height={Math.max(220, 26 * it.length + 70)}
      data={[{
        type: "bar", orientation: "h", x: it.map((d) => d.shap), y: it.map((d) => d.label),
        marker: { color: it.map((d) => ((d.shap > 0) === positiveIsBad ? bad : good)) },
        hovertemplate: "%{y}<br>SHAP %{x:+.3f}<extra></extra>",
      }]}
      layout={{
        title: { text: title, font: { size: 13 }, x: 0, xanchor: "left" }, hovermode: "closest",
        margin: { l: 200, r: 16, t: 34, b: 40 }, bargap: 0.35,
        xaxis: { title: { text: "SHAP contribution" }, zeroline: true },
      }} />
  );
}

export default function EngineView({ theme }: { theme: Theme }) {
  const [fleet, setFleet] = useState<FleetRow[]>([]);
  const [sel, setSel] = useState<string>();
  const [cycle, setCycle] = useState<number>();
  const [d, setD] = useState<EngineDetail>();
  const [group, setGroup] = useState("temperature");
  const [rawView, setRawView] = useState(false);
  const [shapTarget, setShapTarget] = useState<"failure" | "rul">("failure");
  const [err, setErr] = useState<string>();

  useEffect(() => {
    api.fleet().then((f) => { setFleet(f); setSel(f[0]?.engine_id); }).catch((e) => setErr(String(e)));
  }, []);
  useEffect(() => { setCycle(undefined); }, [sel]);
  useEffect(() => {
    if (!sel) return;
    const t = setTimeout(() => api.engine(sel, cycle).then(setD).catch((e) => setErr(String(e))), cycle === undefined ? 0 : 120);
    return () => clearTimeout(t);
  }, [sel, cycle]);

  const h = d?.history;
  const maxCycle = h ? h.cycle[h.cycle.length - 1] : 0;
  const cur = d?.cycle ?? maxCycle;
  const cursor = useMemo(() => [{ type: "line", x0: cur, x1: cur, yref: "paper", y0: 0, y1: 1,
    line: { color: theme.text2, width: 1, dash: "dot" } }], [cur, theme]) as any;

  if (err) return <div className="card error">Cannot reach the API: {err}. Start it with <code>uvicorn api.main:app</code>.</div>;
  if (!d || !h) return <div className="layout"><Fleet rows={fleet} selected={sel} onSelect={setSel} /><div className="card">Loading…</div></div>;

  const c = d.current;
  const sensorsInGroup = Object.entries(d.sensors).filter(([, s]) => s.group === group);
  const thr = d.thresholds.failure_prob;

  return (
    <div className="layout">
      <Fleet rows={fleet} selected={sel} onSelect={setSel} />
      <main className="detail">
        <div className="detail-head card">
          <div>
            <h2>Engine {d.engine_id}</h2>
            <span className="muted">Fleet {d.subset} · operating condition #{c.op_cond} · showing cycle {cur} of {maxCycle}</span>
          </div>
          <label className="slider">
            <span className="muted">Replay history</span>
            <input type="range" min={h.cycle[0]} max={maxCycle} value={cur}
              onChange={(e) => setCycle(Number(e.target.value))} aria-label="Cycle" />
          </label>
        </div>

        <div className="kpis">
          <Kpi label="Machine health score" value={c.health_score.toFixed(0)} unit="/100" sub="" level={d.recommendation.level} />
          <Kpi label={`Failure probability (≤${d.thresholds.fail_horizon} cycles)`} value={(c.failure_prob * 100).toFixed(1)} unit="%"
            sub={`alert threshold ${(thr * 100).toFixed(0)}%`} />
          <Kpi label="Estimated RUL" value={c.pred_rul.toFixed(0)} unit=" cycles" sub={`ground truth: ${c.true_rul} cycles`} />
          <Kpi label="Anomaly score" value={(c.anomaly_score * 100).toFixed(0)} unit="/100"
            sub={c.anomaly ? "⚠ outside healthy envelope" : "within healthy envelope"} />
        </div>

        <div className={`reco card reco-${d.recommendation.level}`}>
          <StatusChip level={d.recommendation.level} />
          <div><strong>{d.recommendation.title}.</strong> {d.recommendation.action}</div>
        </div>

        <div className="grid2">
          <div className="card">
            <h3>Remaining useful life</h3>
            <Plot theme={theme} data={[
              { x: h.cycle, y: h.pred_rul, name: "Predicted RUL", mode: "lines", line: { color: theme.series[0], width: 2 } },
              { x: h.cycle, y: h.rul.map((r) => Math.min(r, d.thresholds.rul_cap)), name: `Actual RUL (capped at ${d.thresholds.rul_cap})`,
                mode: "lines", line: { color: theme.series[1], width: 2, dash: "dash" } },
            ]} layout={{ shapes: cursor, xaxis: { title: { text: "Cycle" } }, yaxis: { title: { text: "Cycles to failure" }, rangemode: "tozero" } }} />
          </div>
          <div className="card">
            <h3>Failure probability &amp; health score</h3>
            <Plot theme={theme} data={[
              { x: h.cycle, y: h.failure_prob.map((p) => p * 100), name: "Failure probability %", mode: "lines", line: { color: theme.series[7], width: 2 } },
              { x: h.cycle, y: h.health_score, name: "Health score", mode: "lines", line: { color: theme.series[2], width: 2 } },
            ]} layout={{
              shapes: [...cursor, { type: "line", xref: "paper", x0: 0, x1: 1, y0: thr * 100, y1: thr * 100, line: { color: theme.status.critical, width: 1, dash: "dash" } }],
              annotations: [{ xref: "paper", x: 0, y: thr * 100, text: "alert threshold", showarrow: false, yanchor: "bottom", xanchor: "left", font: { color: theme.text2, size: 11 } }],
              xaxis: { title: { text: "Cycle" } }, yaxis: { title: { text: "0–100" }, range: [0, 102] },
            }} />
          </div>
        </div>

        <div className="card">
          <div className="row-between">
            <h3>Sensor trends</h3>
            <div className="seg" role="tablist" aria-label="Sensor scale">
              <button className={!rawView ? "on" : ""} onClick={() => setRawView(false)}>normalised</button>
              <button className={rawView ? "on" : ""} onClick={() => setRawView(true)}>raw</button>
            </div>
            <div className="seg" role="tablist">
              {GROUPS.map((g) => (
                <button key={g} role="tab" aria-selected={g === group} className={g === group ? "on" : ""} onClick={() => setGroup(g)}>{g}</button>
              ))}
            </div>
          </div>
          <div className="smalls">
            {sensorsInGroup.map(([k, s]) => (
              <div key={k}>
                <div className="small-title">{s.label}</div>
                <Plot theme={theme} height={170} data={[{ x: rawView ? d.sensor_cycles : h.cycle, y: rawView ? s.values : s.normalized, mode: "lines", name: s.label,
                  line: { color: theme.series[0], width: 1.5 } }]}
                  layout={{ shapes: cursor, margin: { l: 52, r: 8, t: 8, b: 30 }, hovermode: "x" }} />
              </div>
            ))}
          </div>
          <p className="muted small">{rawView
            ? "Raw sensor readings. In FD002/FD004 they jump between 6 flight conditions, which hides the degradation trend."
            : "Normalised: z-score within each flight condition, smoothed (EWM), in standard deviations. This is what the models see, and the degradation trend is visible."}</p>
        </div>

        <div className="card">
          <div className="row-between">
            <h3>Why? SHAP explanation at cycle {cur}</h3>
            <div className="seg" role="tablist">
              <button className={shapTarget === "failure" ? "on" : ""} onClick={() => setShapTarget("failure")}>Failure risk</button>
              <button className={shapTarget === "rul" ? "on" : ""} onClick={() => setShapTarget("rul")}>RUL</button>
            </div>
          </div>
          <p className="muted small">
            {shapTarget === "failure"
              ? <>Red bars push failure risk up, blue bars push it down (log-odds units).</>
              : <>Blue bars add remaining life, red bars take it away (cycles). Model baseline: {d.explanation.rul.base_value.toFixed(0)} cycles.</>}
            {" "}Explained in {d.explain_latency_ms.toFixed(0)} ms.
          </p>
          <div className="grid2">
            <ShapChart theme={theme} title="By sensor (all derived features summed)" items={d.explanation[shapTarget].by_sensor}
              positiveIsBad={shapTarget === "failure"} />
            <ShapChart theme={theme} title="Top individual features" items={d.explanation[shapTarget].top_features}
              positiveIsBad={shapTarget === "failure"} />
          </div>
        </div>
      </main>
    </div>
  );
}
