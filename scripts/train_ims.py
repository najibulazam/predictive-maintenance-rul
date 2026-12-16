"""IMS bearing anomaly detection + health index.

* Each bearing's features are normalised against its own early-life baseline
  (first 15 % of its SNAPSHOTS) -> machine-independent deviation features.
  Snapshot count, not wall-clock time: test 1 has recording gaps of up to 148 h and the
  rig's vibration level shifts after a restart, so a time-based baseline would only see
  the pre-gap regime.
* Isolation Forest is trained on healthy data only (first 30 % of every bearing's snapshots).
* Evaluation is bearing-wise (leave-one-test-out: the model never sees the test it scores).
  Positives  = failed bearings in the final 10 % of their run.
  Negatives  = every bearing in the first 50 % of life + non-failed bearings all the way through.
  The ambiguous middle part of a failing bearing is not scored.
* Per-bearing threshold = max(global threshold, 99.5th pct of the bearing's own start-up scores).
* Early-warning lead time: first persistent alarm (10 consecutive snapshots) before failure.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pm import ARTIFACTS, N_JOBS  # noqa: E402

OUT = ARTIFACTS / "ims"
SEED = 42
PERSIST = 10  # ~100 min of consecutive alarms
BASELINE_FRAC = 0.15
HEALTHY_FRAC = 0.30


def normalise(df: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    out = df.copy()
    for _, idx in df.groupby(["test", "bearing"]).groups.items():
        sub = df.loc[idx]
        base = sub[sub.idx_frac <= BASELINE_FRAC][feats]
        med = base.median()
        iqr = (base.quantile(0.75) - base.quantile(0.25)).replace(0, np.nan)
        scale = iqr.fillna(base.std()).replace(0, 1.0)
        out.loc[idx, feats] = (sub[feats] - med) / scale
    return out


def alarm_series(score: pd.Series, thr: float) -> pd.Series:
    sm = score.rolling(5, min_periods=1).median()
    above = (sm >= thr).astype(int)
    persistent = above.rolling(PERSIST, min_periods=PERSIST).sum() == PERSIST
    return persistent


def main():
    df = pd.read_parquet(OUT / "ims_features.parquet")
    feats = [c for c in df.columns if c.startswith("vib_")]
    df["idx_frac"] = df.groupby(["test", "bearing"]).cumcount() / df.groupby(["test", "bearing"]).timestamp.transform("size")
    dn = normalise(df, feats)
    dn[feats] = dn[feats].clip(-50, 50)

    eval_mask = ((dn.failed == 1) & (dn.life_frac >= 0.90)) | (dn.life_frac <= 0.50) | (dn.failed == 0)
    label = ((dn.failed == 1) & (dn.life_frac >= 0.90)).astype(int)

    dn["anomaly_score"] = np.nan
    dn["threshold"] = np.nan
    for t in sorted(dn.test.unique()):  # leave-one-test-out
        tr = dn[(dn.test != t) & (dn.idx_frac <= HEALTHY_FRAC)]
        iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(tr[feats])
        thr = float(np.quantile(-iso.score_samples(tr[feats]), 0.995))
        m = dn.test == t
        dn.loc[m, "anomaly_score"] = -iso.score_samples(dn.loc[m, feats])
        dn.loc[m, "threshold"] = thr
        # commissioning calibration: a new machine's own healthy start-up period
        # (the same baseline window used for normalisation) can only raise its threshold
        for b in dn.loc[m, "bearing"].unique():
            mb = m & (dn.bearing == b)
            own = dn.loc[mb & (dn.idx_frac <= BASELINE_FRAC), "anomaly_score"]
            dn.loc[mb, "threshold"] = max(thr, float(np.quantile(own, 0.995)))

    dn["alarm"] = False
    for _, idx in dn.groupby(["test", "bearing"]).groups.items():
        sub = dn.loc[idx]
        dn.loc[idx, "alarm"] = alarm_series(sub.anomaly_score, sub.threshold.iloc[0]).to_numpy()

    e = dn[eval_mask]
    metrics = {
        "definition": __doc__.strip(),
        "precision": float(precision_score(label[eval_mask], e.alarm)),
        "recall": float(recall_score(label[eval_mask], e.alarm)),
        "f1": float(f1_score(label[eval_mask], e.alarm)),
        "roc_auc": float(roc_auc_score(label[eval_mask], e.anomaly_score)),
        "bearings": [],
    }
    for (t, b), sub in dn.groupby(["test", "bearing"]):
        alarms = sub[sub.alarm]
        first = alarms.iloc[0] if len(alarms) else None
        metrics["bearings"].append({
            "test": int(t), "bearing": int(b), "failed": bool(sub.failed.iloc[0]),
            "failure_mode": sub.failure_mode.iloc[0],
            "run_hours": float(sub.hours_to_end.max()),
            "first_alarm_hours_before_end": float(first.hours_to_end) if first is not None else None,
            "first_alarm_life_frac": float(first.life_frac) if first is not None else None,
            "alarm_fraction_first_half": float(sub[sub.life_frac <= 0.5].alarm.mean()),
        })
    print(json.dumps(metrics, indent=1, default=str)[:3000])

    # Final model on all healthy data, + SHAP on the Isolation Forest
    healthy = dn[dn.idx_frac <= HEALTHY_FRAC]
    iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(healthy[feats])
    thr = float(np.quantile(-iso.score_samples(healthy[feats]), 0.995))
    expl = shap.TreeExplainer(iso)
    fail_late = dn[(dn.failed == 1) & (dn.life_frac >= 0.9)]
    sv = expl.shap_values(fail_late[feats].sample(min(800, len(fail_late)), random_state=SEED))
    # IsolationForest SHAP explains the path length (higher = more normal) -> negate for anomaly
    imp = pd.Series(np.abs(sv).mean(0), index=feats).sort_values(ascending=False)
    metrics["shap_top_features"] = [{"feature": f, "mean_abs_shap": float(v)} for f, v in imp.head(15).items()]
    per_bearing = {}
    for (t, b), sub in fail_late.groupby(["test", "bearing"]):
        s = expl.shap_values(sub[feats].tail(50))
        top = pd.Series(-s.mean(0), index=feats).sort_values(ascending=False).head(6)
        per_bearing[f"T{t}B{b}"] = [{"feature": f, "contribution": float(v)} for f, v in top.items()]
    metrics["shap_failed_bearings"] = per_bearing

    joblib.dump({"iso": iso, "threshold": thr, "features": feats}, OUT / "ims_model.joblib")
    keep = ["test", "bearing", "timestamp", "failed", "failure_mode", "hours_to_end", "life_frac",
            "anomaly_score", "threshold", "alarm"]
    raw_keep = ["vib_rms", "vib_kurtosis", "vib_p2p", "vib_env_bpfo", "vib_env_bpfi", "vib_env_bsf", "vib_crest"]
    series = pd.concat([dn[keep], df[raw_keep]], axis=1)
    series.to_parquet(OUT / "ims_series.parquet")
    with open(OUT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1, default=str)


if __name__ == "__main__":
    main()
