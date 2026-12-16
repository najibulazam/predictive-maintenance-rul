import Plot from "./Plot";
import type { Theme } from "./theme";

const f = (v: number | undefined | null, d = 2) => (v == null ? "—" : v.toFixed(d));
const pct = (v: number | undefined | null) => (v == null ? "—" : (v * 100).toFixed(1) + "%");

export default function ModelsView({ theme, m }: { theme: Theme; m: any }) {
  if (!m?.cmapss) return <div className="card">No metrics yet — run the training scripts.</div>;
  const cm = m.cmapss, sh = m.cmapss_shap, pb = m.paderborn, ims = m.ims, lstm = m.cmapss_lstm;
  const rulRows = Object.entries(cm.rul) as [string, any][];
  const groups = ["temperature", "pressure", "speed", "flow", "operating/time"];

  return (
    <div className="stack">
      <div className="card">
        <h2>Model performance — evaluated on unseen machines only</h2>
        <p className="muted">{cm.meta.split}. {cm.meta.n_train_engines} training engines, {cm.meta.n_test_engines} test engines,
          {" "}{cm.meta.n_features} features. RUL target capped at {cm.meta.rul_cap} cycles; "failure" = fails within {cm.meta.fail_horizon} cycles.</p>
      </div>

      <div className="card">
        <h3>RUL regression (C-MAPSS)</h3>
        <table className="tbl">
          <thead><tr><th>Model</th><th className="num">CV RMSE</th><th className="num">Test RMSE</th><th className="num">Test MAE</th>
            <th className="num">NASA score</th>{["FD001", "FD002", "FD003", "FD004"].map((s) => <th key={s} className="num">{s} RMSE</th>)}</tr></thead>
          <tbody>
            {rulRows.map(([name, r]) => (
              <tr key={name}><td>{name}</td><td className="num">{f(r.cv_rmse)}</td><td className="num">{f(r.test_last_cycle_rmse)}</td>
                <td className="num">{f(r.test_last_cycle_mae)}</td><td className="num">{f(r.test_last_cycle_nasa_score, 0)}</td>
                {["FD001", "FD002", "FD003", "FD004"].map((s) => <td key={s} className="num">{f(r.per_subset[s].rmse)}</td>)}</tr>
            ))}
            {lstm && (
              <tr><td>LSTM (sequence)</td><td className="num">{f(lstm.val_rmse_capped)}*</td><td className="num">{f(lstm.test_last_cycle_rmse)}</td>
                <td className="num">{f(lstm.test_last_cycle_mae)}</td><td className="num">{f(lstm.test_last_cycle_nasa_score, 0)}</td>
                {["FD001", "FD002", "FD003", "FD004"].map((s) => <td key={s} className="num">{f(lstm.per_subset[s].rmse)}</td>)}</tr>
            )}
          </tbody>
        </table>
        <p className="muted small">Test = last recorded cycle of each of the 707 NASA test engines vs. official true RUL. NASA score: asymmetric PHM08 penalty (late predictions cost more), lower is better.{lstm && " *LSTM: held-out-engine validation RMSE."}</p>
        {cm.rul.LightGBM?.test_all_cycles_by_true_rul && (
          <>
            <h3 style={{ marginTop: 14 }}>Where is the error? LightGBM, all test cycles, by true remaining life</h3>
            <table className="tbl">
              <thead><tr><th>True RUL (cycles)</th><th className="num">RMSE</th><th className="num">MAE</th><th className="num">Cycles</th></tr></thead>
              <tbody>
                {Object.entries(cm.rul.LightGBM.test_all_cycles_by_true_rul).map(([k, r]: any) => (
                  <tr key={k}><td>{k}</td><td className="num">{f(r.rmse)}</td><td className="num">{f(r.mae)}</td><td className="num">{r.n.toLocaleString()}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="muted small">The model is trained on RUL capped at {cm.meta.rul_cap}: early in life degradation is invisible, so engines with more than {cm.meta.rul_cap} cycles left are all reported as about {cm.meta.rul_cap}. The error that matters, close to failure, is much smaller.</p>
          </>
        )}
      </div>

      <div className="grid2">
        <div className="card">
          <h3>Failure classification (fails within {cm.meta.fail_horizon} cycles)</h3>
          <table className="tbl">
            <thead><tr><th>Model</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">F1</th><th className="num">ROC-AUC</th></tr></thead>
            <tbody>
              {Object.entries(cm.classification).map(([name, r]: any) => (
                <tr key={name}><td>{name}</td><td className="num">{pct(r.test.precision)}</td><td className="num">{pct(r.test.recall)}</td>
                  <td className="num">{pct(r.test.f1)}</td><td className="num">{f(r.test.roc_auc, 3)}</td></tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">All cycles of the test engines. Decision threshold chosen on cross-validation, not on test.</p>
        </div>
        <div className="card">
          <h3>Anomaly detection &amp; latency</h3>
          <table className="tbl">
            <thead><tr><th>Detector</th><th className="num">Precision</th><th className="num">Recall</th><th className="num">ROC-AUC</th></tr></thead>
            <tbody>
              <tr><td>Isolation Forest · C-MAPSS (≤{cm.meta.anomaly_horizon} cycles to failure)</td><td className="num">{pct(cm.anomaly.test.precision)}</td>
                <td className="num">{pct(cm.anomaly.test.recall)}</td><td className="num">{f(cm.anomaly.test.roc_auc, 3)}</td></tr>
              {ims && <tr><td>Isolation Forest · IMS bearings (final 10% of life)</td><td className="num">{pct(ims.precision)}</td>
                <td className="num">{pct(ims.recall)}</td><td className="num">{f(ims.roc_auc, 3)}</td></tr>}
              {pb?.anomaly && <tr><td>Isolation Forest · Paderborn (damaged vs healthy)</td><td className="num">{pct(pb.anomaly.precision)}</td>
                <td className="num">{pct(pb.anomaly.recall)}</td><td className="num">{f(pb.anomaly.roc_auc, 3)}</td></tr>}
            </tbody>
          </table>
          <table className="tbl" style={{ marginTop: 12 }}>
            <thead><tr><th>Inference (single sample, CPU)</th><th className="num">Median</th><th className="num">p95</th></tr></thead>
            <tbody>
              {Object.entries(cm.latency_ms).map(([k, v]: any) => (
                <tr key={k}><td>{k.replaceAll("_", " ")}</td><td className="num">{f(v.median)} ms</td><td className="num">{f(v.p95)} ms</td></tr>
              ))}
              {pb?.latency_ms && <tr><td>paderborn lightgbm single</td><td className="num">{f(pb.latency_ms.median)} ms</td><td className="num">{f(pb.latency_ms.p95)} ms</td></tr>}
            </tbody>
          </table>
        </div>
      </div>

      {sh && (
        <>
          <div className="grid2">
            <div className="card">
              <h3>Which sensors drive failure risk? (global SHAP)</h3>
              <Plot theme={theme} height={420} data={[{
                type: "bar", orientation: "h",
                x: sh.failure.by_sensor.slice(0, 14).reverse().map((d: any) => d.mean_abs_shap),
                y: sh.failure.by_sensor.slice(0, 14).reverse().map((d: any) => (d.name === d.description ? (d.name === "cycle" ? "Operating cycles so far" : d.name) : `${d.name} · ${d.description}`)),
                marker: { color: theme.series[0] }, hovertemplate: "%{y}<br>mean |SHAP| %{x:.3f}<extra></extra>",
              }]} layout={{ margin: { l: 230, r: 16, t: 10, b: 40 }, hovermode: "closest", bargap: 0.35, xaxis: { title: { text: "mean |SHAP| (log-odds)" } } }} />
            </div>
            <div className="card">
              <h3>Temperature, pressure, speed or flow? Contribution as failure approaches</h3>
              <Plot theme={theme} height={420} data={groups.filter((g) => g in sh.failure_shap_by_rul_bin[0]).map((g, i) => ({
                x: sh.failure_shap_by_rul_bin.map((r: any) => r.rul_bin).reverse(),
                y: sh.failure_shap_by_rul_bin.map((r: any) => r[g]).reverse(),
                name: g, mode: "lines+markers", line: { color: theme.series[i], width: 2 }, marker: { size: 8 },
              }))} layout={{ xaxis: { title: { text: "True remaining life (cycles)" } }, yaxis: { title: { text: "mean SHAP toward failure (log-odds)" } } }} />
              <p className="muted small">C-MAPSS turbofans have no vibration channel. Vibration-based evidence comes from the IMS and Paderborn bearing models.</p>
            </div>
          </div>
          <div className="card">
            <h3>Failure risk by operating condition</h3>
            <table className="tbl">
              <thead><tr><th>Condition</th><th className="num">Altitude (kft)</th><th className="num">Mach</th><th className="num">Throttle (TRA)</th>
                <th className="num">Mean predicted failure prob.</th><th className="num">Actual share of cycles ≤{cm.meta.fail_horizon} to failure</th><th className="num">Cycles</th></tr></thead>
              <tbody>
                {[...sh.operating_conditions].sort((a: any, b: any) => b.mean_failure_prob - a.mean_failure_prob).map((r: any) => (
                  <tr key={r.op_cond}><td>#{r.op_cond}</td><td className="num">{r.altitude_kft}</td><td className="num">{r.mach}</td><td className="num">{r.tra}</td>
                    <td className="num">{pct(r.mean_failure_prob)}</td><td className="num">{pct(r.actual_fail_rate)}</td><td className="num">{r.n.toLocaleString()}</td></tr>
                ))}
              </tbody>
            </table>
            <p className="muted small">The sea-level condition (altitude 0, TRA 100) also contains every cycle of FD001/FD003, so its numbers mix several fleets.</p>
          </div>
        </>
      )}

      {pb && (
        <>
          <div className="card">
            <h2>Bearing fault diagnosis (Paderborn, vibration + motor current)</h2>
            <p className="muted">{pb.n_bearings} physical bearings, {pb.n_segments.toLocaleString()} 0.5-s segments. Classes: {pb.labels.join(", ")}.
              {" "}Splits by <b>bearing</b>, never by segment, so the test bearings are always unseen.</p>
            {pb.split_comparison && (
              <div className="split-compare">
                <div className="split-box split-bad">
                  <div className="kpi-label">Random segment split ✕ leaky</div>
                  <div className="kpi-value">{pct(pb.split_comparison.random_segment_split_LEAKY.macro_f1)}</div>
                  <div className="kpi-sub">macro F1: segments of the same bearing on both sides, so the model memorises bearings</div>
                </div>
                <div className="split-box split-good">
                  <div className="kpi-label">Bearing-wise split ✓ honest</div>
                  <div className="kpi-value">{pct(pb.split_comparison.bearing_wise_split.macro_f1)}</div>
                  <div className="kpi-sub">macro F1 on bearings the model has never seen: the real-world number</div>
                </div>
              </div>
            )}
            {pb.task_variants && (
              <table className="tbl" style={{ marginTop: 12 }}>
                <thead><tr><th>Task (bearing-wise, LightGBM)</th><th className="num">Macro F1</th><th className="num">Accuracy</th><th className="num">Bearing-level acc.</th></tr></thead>
                <tbody>
                  <tr><td>4 classes: healthy / outer / inner / outer+inner</td><td className="num">{pct(pb.cv.LightGBM.macro_f1)}</td>
                    <td className="num">{pct(pb.cv.LightGBM.accuracy)}</td><td className="num">{pct(pb.cv.LightGBM.bearing_level_accuracy)}</td></tr>
                  {pb.task_variants["3class_no_KB"] && <tr><td>3 classes (without mixed outer+inner)</td>
                    <td className="num">{pct(pb.task_variants["3class_no_KB"].macro_f1)}</td><td className="num">{pct(pb.task_variants["3class_no_KB"].accuracy)}</td>
                    <td className="num">{pct(pb.task_variants["3class_no_KB"].bearing_level_accuracy)}</td></tr>}
                  {pb.task_variants.binary_healthy_vs_damaged && <tr><td>Healthy vs damaged</td>
                    <td className="num">{pct(pb.task_variants.binary_healthy_vs_damaged.macro_f1)}</td><td className="num">{pct(pb.task_variants.binary_healthy_vs_damaged.accuracy)}</td>
                    <td className="num">{pct(pb.task_variants.binary_healthy_vs_damaged.bearing_level_accuracy)}</td></tr>}
                </tbody>
              </table>
            )}
          </div>
          <div className="grid2">
            <div className="card">
              <h3>Leave-bearings-out CV</h3>
              <table className="tbl">
                <thead><tr><th>Model</th><th className="num">Macro P</th><th className="num">Macro R</th><th className="num">Macro F1</th><th className="num">Bearing-level acc.</th></tr></thead>
                <tbody>
                  {Object.entries(pb.cv).map(([k, r]: any) => (
                    <tr key={k}><td>{k}</td><td className="num">{pct(r.macro_precision)}</td><td className="num">{pct(r.macro_recall)}</td>
                      <td className="num">{pct(r.macro_f1)}</td><td className="num">{pct(r.bearing_level_accuracy)}</td></tr>
                  ))}
                </tbody>
              </table>
              <h3 style={{ marginTop: 16 }}>Harder: train on artificial damage → test on real damage</h3>
              <table className="tbl">
                <thead><tr><th>Model</th><th className="num">Macro F1</th><th className="num">Accuracy</th></tr></thead>
                <tbody>
                  {Object.entries(pb.artificial_to_real).map(([k, r]: any) => (
                    <tr key={k}><td>{k}</td><td className="num">{pct(r.macro_f1)}</td><td className="num">{pct(r.accuracy)}</td></tr>
                  ))}
                </tbody>
              </table>
              <h3 style={{ marginTop: 16 }}>Sensor ablation (LightGBM)</h3>
              <table className="tbl">
                <thead><tr><th>Inputs</th><th className="num">Macro F1</th><th className="num">Accuracy</th></tr></thead>
                <tbody>
                  {Object.entries(pb.ablation).map(([k, r]: any) => (
                    <tr key={k}><td>{k}</td><td className="num">{pct(r.macro_f1)}</td><td className="num">{pct(r.accuracy)}</td></tr>
                  ))}
                </tbody>
              </table>
            </div>
            <div className="card">
              <h3>Confusion matrix — LightGBM, leave-bearings-out</h3>
              {(() => {
                const z = pb.cv.LightGBM.confusion_matrix as number[][];
                const rowPct = z.map((r) => { const s = r.reduce((a, b) => a + b, 0); return r.map((v) => (s ? v / s : 0)); });
                return (
                  <Plot theme={theme} height={360} data={[{
                    type: "heatmap", z: rowPct, x: pb.labels, y: pb.labels, zmin: 0, zmax: 1, showscale: false,
                    colorscale: [[0, theme.mode === "light" ? "#f4f8fe" : "#1f2733"], [1, theme.mode === "light" ? "#1757ac" : "#6aabf1"]],
                    text: rowPct.map((r, i) => r.map((v, j) => `${(v * 100).toFixed(0)}%<br>(${z[i][j]})`)) as any,
                    texttemplate: "%{text}", hovertemplate: "true %{y}<br>predicted %{x}<br>%{text}<extra></extra>",
                    textfont: { color: theme.text },
                    xgap: 2, ygap: 2,
                  } as any]} layout={{ hovermode: "closest", xaxis: { title: { text: "Predicted" } }, yaxis: { title: { text: "True" }, autorange: "reversed" }, margin: { l: 100, r: 16, t: 10, b: 50 } }} />
                );
              })()}
              <h3>Vibration vs motor current — SHAP share</h3>
              <Plot theme={theme} height={170} data={[{
                type: "bar", orientation: "h", y: Object.keys(pb.shap_by_sensor), x: Object.values(pb.shap_by_sensor) as number[],
                marker: { color: theme.series[0] }, hovertemplate: "%{y}: %{x:.2f}<extra></extra>",
              }]} layout={{ margin: { l: 110, r: 16, t: 4, b: 36 }, hovermode: "closest", bargap: 0.4, xaxis: { title: { text: "summed mean |SHAP|" } } }} />
            </div>
          </div>
        </>
      )}
    </div>
  );
}
