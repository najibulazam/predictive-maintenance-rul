"""FastAPI backend for the predictive-maintenance dashboard.

Run:  .venv\\Scripts\\python -m uvicorn api.main:app --port 8010
"""
from __future__ import annotations

import json
import sys
import time
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pm import ARTIFACTS  # noqa: E402
from pm import cmapss as C  # noqa: E402

app = FastAPI(title="Predictive Maintenance & RUL API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

CM = ARTIFACTS / "cmapss"


def _json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


class State:
    def __init__(self):
        b = joblib.load(CM / "bundle.joblib")
        self.b = b
        self.feats = b["features"]
        self.expl_rul = shap.TreeExplainer(b["rul_model"])
        self.expl_cls = shap.TreeExplainer(b["cls_model"])
        self.raw = pd.read_parquet(CM / "test_raw.parquet")
        F = pd.read_parquet(CM / "test_features.parquet")
        self.F = F
        preds = self._predict(F)
        self.pred = pd.concat([F[["subset", "engine_id", "unit", "cycle", "rul", "op_cond"]].reset_index(drop=True),
                               preds], axis=1)

    def _predict(self, F: pd.DataFrame) -> pd.DataFrame:
        b = self.b
        rul = np.clip(b["rul_model"].predict(F[self.feats]), 0, None)
        p = b["cls_model"].predict_proba(F[self.feats])[:, 1]
        a = -b["iso"].score_samples(F[b["anom_features"]])
        lo, hi = b["anom_score_range"]
        a_norm = np.clip((a - lo) / (hi - lo), 0, 1)
        health = 100 * (0.6 * np.minimum(rul, C.RUL_CAP) / C.RUL_CAP + 0.25 * (1 - p) + 0.15 * (1 - a_norm))
        return pd.DataFrame({"pred_rul": rul, "failure_prob": p, "anomaly_score": a,
                             "anomaly_norm": a_norm, "anomaly": a >= b["anom_threshold"],
                             "health_score": health})

    def explain(self, row: pd.DataFrame) -> dict:
        X = row[self.feats]
        sv_r = self.expl_rul.shap_values(X)[0]
        sv_c = self.expl_cls.shap_values(X)
        sv_c = (sv_c[1] if isinstance(sv_c, list) else sv_c)[0]
        base_c = self.expl_cls.expected_value
        base_c = float(base_c[1] if np.ndim(base_c) else base_c)

        def pack(sv, base):
            s = pd.Series(sv, index=self.feats)
            top = s.reindex(s.abs().sort_values(ascending=False).index).head(12)
            by_sensor = s.groupby([C.sensor_of(f) for f in s.index]).sum()
            by_sensor = by_sensor.reindex(by_sensor.abs().sort_values(ascending=False).index).head(10)
            return {
                "base_value": float(base),
                "top_features": [{"feature": f, "label": _label(f), "value": float(X.iloc[0][f]),
                                  "shap": float(v)} for f, v in top.items()],
                "by_sensor": [{"sensor": k, "label": _sensor_label(k), "shap": float(v)} for k, v in by_sensor.items()],
            }

        return {"rul": pack(sv_r, float(np.ravel(self.expl_rul.expected_value)[0])),
                "failure": pack(sv_c, base_c), "failure_logodds_note":
                "failure SHAP values are in log-odds units (positive = raises failure risk)"}


def _sensor_label(s: str) -> str:
    if s in C.SENSOR_INFO:
        tag, desc, grp = C.SENSOR_INFO[s]
        return f"{tag} ({desc})"
    return {"cycle": "Operating cycles so far", "op_cond": "Operating condition",
            "n_conditions": "Fleet: # operating regimes", "n_faults": "Fleet: # fault modes"}.get(s, s)


def _label(f: str) -> str:
    s = C.sensor_of(f)
    if s not in C.SENSOR_INFO:
        return _sensor_label(f)
    suffix = f[len(s):].lstrip("_") or "value"
    return f"{C.SENSOR_INFO[s][0]} · {suffix}"


def recommendation(pred_rul: float, p_fail: float, anomaly: bool, thr: float, drivers: list[str]) -> dict:
    drv = ", ".join(drivers[:3])
    if p_fail >= thr or pred_rul <= 15:
        return {"level": "critical", "title": "Immediate maintenance",
                "action": f"Failure expected within ~{max(pred_rul, 0):.0f} cycles. Remove from service at the next "
                          f"opportunity and inspect the HPC / fan module. Main drivers: {drv}."}
    if pred_rul <= 40 or p_fail >= 0.5 * thr:
        return {"level": "warning", "title": "Schedule maintenance",
                "action": f"Plan maintenance within the next {max(pred_rul - 10, 5):.0f} cycles and order spare parts. "
                          f"Watch {drv}."}
    if anomaly or pred_rul <= 80:
        return {"level": "watch", "title": "Increase monitoring",
                "action": f"Degradation has started. Increase inspection frequency and trend {drv}."}
    return {"level": "healthy", "title": "Normal operation",
            "action": f"No action needed. Next review in ~{min(pred_rul - 60, 50):.0f} cycles."}


@lru_cache(maxsize=1)
def state() -> State:
    return State()


@app.get("/api/status")
def status():
    s = state()
    return {"ok": True, "engines": int(s.pred.engine_id.nunique()), "features": len(s.feats)}


@app.get("/api/fleet")
def fleet():
    s = state()
    last = s.pred.groupby("engine_id").tail(1)
    out = []
    for r in last.itertuples():
        rec = recommendation(r.pred_rul, r.failure_prob, bool(r.anomaly), s.b["cls_threshold"], [])
        out.append({"engine_id": r.engine_id, "subset": r.subset, "unit": int(r.unit), "cycles": int(r.cycle),
                    "pred_rul": round(float(r.pred_rul), 1), "true_rul": int(r.rul),
                    "failure_prob": round(float(r.failure_prob), 4), "health_score": round(float(r.health_score), 1),
                    "anomaly": bool(r.anomaly), "level": rec["level"]})
    return sorted(out, key=lambda d: d["health_score"])


@app.get("/api/engines/{engine_id}")
def engine(engine_id: str, cycle: int | None = None):
    s = state()
    p = s.pred[s.pred.engine_id == engine_id]
    if p.empty:
        raise HTTPException(404, "unknown engine")
    subset, unit = engine_id.split("_")
    raw = s.raw[(s.raw.subset == subset) & (s.raw.unit == int(unit))].sort_values("cycle")
    cyc = int(cycle) if cycle is not None else int(p.cycle.max())
    idx = p.index[p.cycle == cyc]
    if len(idx) == 0:
        raise HTTPException(404, "cycle out of range")
    t0 = time.perf_counter()
    row = s.F.loc[idx]
    ex = s.explain(row)
    latency = (time.perf_counter() - t0) * 1000
    cur = p.loc[idx[0]]
    drivers = [d["label"] for d in ex["failure"]["by_sensor"] if d["sensor"] in C.SENSOR_INFO]
    return {
        "engine_id": engine_id, "subset": subset, "cycle": cyc,
        "current": {"pred_rul": float(cur.pred_rul), "true_rul": int(cur.rul),
                    "failure_prob": float(cur.failure_prob), "health_score": float(cur.health_score),
                    "anomaly_score": float(cur.anomaly_norm), "anomaly": bool(cur.anomaly),
                    "op_cond": int(cur.op_cond)},
        "thresholds": {"failure_prob": s.b["cls_threshold"], "fail_horizon": C.FAIL_HORIZON, "rul_cap": C.RUL_CAP},
        "recommendation": recommendation(float(cur.pred_rul), float(cur.failure_prob), bool(cur.anomaly),
                                         s.b["cls_threshold"], drivers),
        "history": {k: p[k].round(4).tolist() for k in
                    ("cycle", "pred_rul", "rul", "failure_prob", "health_score", "anomaly_norm")},
        "sensors": {sn: {"label": _sensor_label(sn), "group": C.SENSOR_INFO[sn][2],
                         "values": raw[sn].round(4).tolist(),
                         # condition-normalised + smoothed (what the model sees): z-score units
                         "normalized": s.F.loc[p.index, f"{sn}_ewm"].round(4).tolist()} for sn in C.SENSORS},
        "sensor_cycles": raw.cycle.tolist(),
        "explanation": ex,
        "explain_latency_ms": round(latency, 2),
    }


class CycleRow(BaseModel):
    cycle: int
    setting1: float
    setting2: float
    setting3: float
    s1: float = 0; s2: float; s3: float; s4: float; s5: float = 0; s6: float = 0; s7: float; s8: float
    s9: float; s10: float = 0; s11: float; s12: float; s13: float; s14: float; s15: float
    s16: float = 0; s17: float; s18: float = 0; s19: float = 0; s20: float; s21: float


class PredictRequest(BaseModel):
    subset: str = Field("FD001", description="Fleet type: FD001..FD004 (sets #conditions / #fault modes)")
    engine_id: str = "live_engine"
    cycles: list[CycleRow] = Field(..., min_length=1, description="Full sensor history, oldest first")


@app.post("/api/predict")
def predict(req: PredictRequest):
    """Score a live engine from its raw sensor history (latest cycle is predicted)."""
    s = state()
    t0 = time.perf_counter()
    df = pd.DataFrame([c.model_dump() for c in req.cycles])
    df["subset"], df["unit"], df["engine_id"] = req.subset, 0, req.engine_id
    df["n_conditions"], df["n_faults"] = C.SUBSET_META.get(req.subset, (1, 1))
    F = C.engineer_features(s.b["normalizer"].transform(df))
    out = s._predict(F.tail(1)).iloc[0]
    t_pred = (time.perf_counter() - t0) * 1000
    ex = s.explain(F.tail(1))
    drivers = [d["label"] for d in ex["failure"]["by_sensor"] if d["sensor"] in C.SENSOR_INFO]
    return {"pred_rul": float(out.pred_rul), "failure_prob": float(out.failure_prob),
            "health_score": float(out.health_score), "anomaly": bool(out.anomaly),
            "recommendation": recommendation(float(out.pred_rul), float(out.failure_prob), bool(out.anomaly),
                                             s.b["cls_threshold"], drivers),
            "explanation": ex, "latency_ms": {"features_and_prediction": round(t_pred, 2),
                                              "total": round((time.perf_counter() - t0) * 1000, 2)}}


@app.get("/api/metrics")
def metrics():
    return {"cmapss": _json(CM / "metrics.json"), "cmapss_shap": _json(CM / "shap_summary.json"),
            "cmapss_lstm": _json(CM / "lstm_metrics.json"),
            "ims": _json(ARTIFACTS / "ims" / "metrics.json"),
            "paderborn": _json(ARTIFACTS / "paderborn" / "metrics.json")}


@lru_cache(maxsize=1)
def _ims() -> pd.DataFrame | None:
    p = ARTIFACTS / "ims" / "ims_series.parquet"
    return pd.read_parquet(p) if p.exists() else None


@app.get("/api/ims/{test}/{bearing}")
def ims_series(test: int, bearing: int, max_points: int = 1500):
    df = _ims()
    if df is None:
        raise HTTPException(404, "IMS artefacts not built")
    sub = df[(df.test == test) & (df.bearing == bearing)]
    if sub.empty:
        raise HTTPException(404, "unknown bearing")
    step = max(1, len(sub) // max_points)
    sub = sub.iloc[::step]
    cols = ["hours_to_end", "life_frac", "anomaly_score", "vib_rms", "vib_kurtosis", "vib_p2p",
            "vib_env_bpfo", "vib_env_bpfi", "vib_env_bsf", "vib_crest"]
    out = {c: sub[c].round(5).tolist() for c in cols}
    out["timestamp"] = sub.timestamp.dt.strftime("%Y-%m-%d %H:%M").tolist()
    out["alarm"] = sub.alarm.astype(bool).tolist()
    out["threshold"] = float(sub.threshold.iloc[0])
    out["failed"] = bool(sub.failed.iloc[0])
    out["failure_mode"] = sub.failure_mode.iloc[0]
    return out


# Serve the built React app (frontend/dist) if present
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}")
    def spa(path: str):
        return FileResponse(DIST / "index.html")
