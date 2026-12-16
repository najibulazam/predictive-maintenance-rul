"""Paderborn bearing fault diagnosis (healthy / outer race / inner race / outer+inner).

Splits are by *bearing* (never by segment) so the model is always evaluated on
physical bearings it has never seen:
  1. GroupKFold over bearings (leave-bearings-out CV)
  2. Harder transfer test: train on healthy + artificially damaged bearings,
     test on held-out healthy + bearings with REAL (accelerated life-test) damage.
Sensor ablation: vibration only vs motor current only vs both.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pm import ARTIFACTS, N_JOBS  # noqa: E402

OUT = ARTIFACTS / "paderborn"
SEED = 42


def models(n_cls):
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features="sqrt",
                                               class_weight="balanced", n_jobs=N_JOBS, random_state=SEED),
        "XGBoost": xgb.XGBClassifier(n_estimators=400, learning_rate=0.05, max_depth=5, subsample=0.8,
                                     colsample_bytree=0.6, n_jobs=N_JOBS, random_state=SEED),
        "LightGBM": lgb.LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.6, class_weight="balanced",
                                       random_state=SEED, verbose=-1, n_jobs=N_JOBS),
    }


def summarise(y, yhat, labels):
    return {
        "macro_precision": float(precision_score(y, yhat, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y, yhat, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y, yhat, average="macro", zero_division=0)),
        "accuracy": float(np.mean(y == yhat)),
        "confusion_matrix": confusion_matrix(y, yhat, labels=range(len(labels))).tolist(),
        "report": classification_report(y, yhat, labels=range(len(labels)), target_names=labels,
                                        output_dict=True, zero_division=0),
    }


def main():
    df = pd.read_parquet(OUT / "paderborn_features.parquet")
    vib = [c for c in df.columns if c.startswith("vib_")]
    cur = [c for c in df.columns if c.startswith("cur")]
    op = ["rpm", "torque_nm", "radial_force_n"]
    feature_sets = {"vibration": vib + op, "current": cur + op, "vibration+current": vib + cur + op}
    le = LabelEncoder().fit(df.fault)
    labels = list(le.classes_)
    y = le.transform(df.fault)
    groups = df.bearing.to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = list(sgkf.split(df, y, groups))
    for tr, va in folds:
        assert not set(groups[tr]) & set(groups[va])

    metrics = {"labels": labels, "n_bearings": int(df.bearing.nunique()), "n_segments": len(df),
               "cv": {}, "artificial_to_real": {}, "ablation": {}}

    # 1) bearing-wise CV, all models, full feature set
    X = df[feature_sets["vibration+current"]]
    for name, mdl in models(len(labels)).items():
        oof = np.zeros(len(df), dtype=int)
        for tr, va in folds:
            m = type(mdl)(**mdl.get_params()).fit(X.iloc[tr], y[tr])
            oof[va] = m.predict(X.iloc[va]).ravel()
        metrics["cv"][name] = summarise(y, oof, labels)
        # bearing-level majority vote
        vote = pd.DataFrame({"b": groups, "p": oof, "y": y}).groupby("b").agg(
            p=("p", lambda s: s.mode().iloc[0]), y=("y", "first"))
        metrics["cv"][name]["bearing_level_accuracy"] = float((vote.p == vote.y).mean())
        print(name, {k: round(v, 3) for k, v in metrics["cv"][name].items() if isinstance(v, float)}, flush=True)

    # 2) sensor ablation with LightGBM (bearing-wise CV)
    for fs_name, cols in feature_sets.items():
        oof = np.zeros(len(df), dtype=int)
        for tr, va in folds:
            m = models(len(labels))["LightGBM"].fit(df[cols].iloc[tr], y[tr])
            oof[va] = m.predict(df[cols].iloc[va]).ravel()
        metrics["ablation"][fs_name] = {k: v for k, v in summarise(y, oof, labels).items()
                                        if k in ("macro_f1", "accuracy", "macro_precision", "macro_recall")}
        print("ablation", fs_name, metrics["ablation"][fs_name], flush=True)

    # 3) artificial -> real damage transfer (healthy / outer / inner only: there is no artificial KB)
    tr_m = (df.bearing.isin(["K001", "K002", "K003"]) | (df.damage == "artificial")).to_numpy()
    te_m = ((df.bearing.isin(["K004", "K005", "K006"]) | (df.damage == "real")) & (df.fault != "outer+inner")).to_numpy()
    le3 = LabelEncoder().fit(df.fault[tr_m])  # 3 classes, re-encoded 0..2
    labels3 = list(le3.classes_)
    y3_tr, y3_te = le3.transform(df.fault[tr_m]), le3.transform(df.fault[te_m])
    for name, mdl in models(len(labels3)).items():
        m = type(mdl)(**mdl.get_params()).fit(X[tr_m], y3_tr)
        p = m.predict(X[te_m]).ravel()
        metrics["artificial_to_real"][name] = {k: v for k, v in summarise(y3_te, p, labels3).items()
                                               if k != "report"}
        metrics["artificial_to_real"][name]["labels"] = labels3
        print("art->real", name, round(metrics["artificial_to_real"][name]["macro_f1"], 3), flush=True)

    # 3b) Why the split matters: the SAME model with a random segment-level split (leaky:
    #     segments of one bearing land on both sides, so it memorises bearings, not faults)
    oof = np.zeros(len(df), dtype=int)
    for tr, va in StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED).split(X, y):
        oof[va] = models(len(labels))["LightGBM"].fit(X.iloc[tr], y[tr]).predict(X.iloc[va]).ravel()
    leaky = summarise(y, oof, labels)
    metrics["split_comparison"] = {
        "random_segment_split_LEAKY": {k: leaky[k] for k in ("macro_f1", "accuracy")},
        "bearing_wise_split": {k: metrics["cv"]["LightGBM"][k] for k in ("macro_f1", "accuracy")},
    }
    print("split comparison", metrics["split_comparison"], flush=True)

    # 3c) easier task variants, bearing-wise: healthy vs damaged, and 3 classes without KB
    for task, ycol in (("binary_healthy_vs_damaged", np.where(df.fault == "healthy", "healthy", "damaged")),
                       ("3class_no_KB", df.fault.where(df.fault != "outer+inner"))):
        keep = np.asarray(pd.notna(ycol))
        yy = LabelEncoder().fit_transform(np.asarray(ycol)[keep])
        Xk, gk = X[keep], groups[keep]
        oof = np.zeros(len(yy), dtype=int)
        for tr, va in StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(Xk, yy, gk):
            oof[va] = models(2)["LightGBM"].fit(Xk.iloc[tr], yy[tr]).predict(Xk.iloc[va]).ravel()
        vote = pd.DataFrame({"b": gk, "p": oof, "y": yy}).groupby("b").agg(
            p=("p", lambda s: s.mode().iloc[0]), y=("y", "first"))
        metrics.setdefault("task_variants", {})[task] = {
            "macro_f1": float(f1_score(yy, oof, average="macro")), "accuracy": float(np.mean(yy == oof)),
            "bearing_level_accuracy": float((vote.p == vote.y).mean())}
        print(task, metrics["task_variants"][task], flush=True)

    # 4) Isolation Forest: trained on healthy bearings only, bearing-wise
    healthy_b = sorted(df[df.fault == "healthy"].bearing.unique())
    scores = np.zeros(len(df))
    for hb in healthy_b:  # leave-one-healthy-bearing-out so healthy test bearings are unseen
        trm = (df.fault == "healthy") & (df.bearing != hb)
        iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(X[trm])
        m = df.bearing == hb
        scores[m] = -iso.score_samples(X[m])
    iso = IsolationForest(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(X[df.fault == "healthy"])
    faulty = (df.fault != "healthy").to_numpy()
    scores[faulty] = -iso.score_samples(X[faulty])
    thr = float(np.quantile(-iso.score_samples(X[df.fault == "healthy"]), 0.99))
    yhat = scores >= thr
    metrics["anomaly"] = {"precision": float(precision_score(faulty, yhat)),
                          "recall": float(recall_score(faulty, yhat)),
                          "f1": float(f1_score(faulty, yhat)),
                          "roc_auc": float(roc_auc_score(faulty, scores))}
    print("anomaly", metrics["anomaly"])

    # final deployed model + SHAP + latency
    final = models(len(labels))["LightGBM"].fit(X, y)
    expl = shap.TreeExplainer(final)
    samp = X.sample(2000, random_state=SEED)
    sv = expl.shap_values(samp)
    sv = np.stack(sv, axis=-1) if isinstance(sv, list) else sv  # (n, f, classes)
    imp = pd.DataFrame(np.abs(sv).mean(0), index=X.columns, columns=labels)
    imp["total"] = imp.sum(1)
    imp = imp.sort_values("total", ascending=False)
    metrics["shap_top_features"] = imp.head(20).reset_index(names="feature").to_dict(orient="records")
    metrics["shap_by_sensor"] = {
        "vibration": float(imp.loc[[c for c in imp.index if c.startswith("vib_")], "total"].sum()),
        "motor_current": float(imp.loc[[c for c in imp.index if c.startswith("cur")], "total"].sum()),
        "operating": float(imp.loc[op, "total"].sum()),
    }
    row = X.iloc[[0]]
    final.predict_proba(row)
    ts = []
    for _ in range(50):
        a = time.perf_counter(); final.predict_proba(row); ts.append((time.perf_counter() - a) * 1000)
    metrics["latency_ms"] = {"median": float(np.median(ts)), "p95": float(np.percentile(ts, 95))}

    joblib.dump({"model": final, "labels": labels, "features": list(X.columns), "iso": iso,
                 "iso_threshold": thr}, OUT / "paderborn_model.joblib")
    with open(OUT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    print(json.dumps(metrics["shap_by_sensor"]))


if __name__ == "__main__":
    main()
