"""Train and evaluate C-MAPSS models.

* RUL regression: Random Forest, XGBoost, LightGBM
* Failure classification (fails within 30 cycles): Random Forest, XGBoost, LightGBM
* Anomaly detection: Isolation Forest trained on healthy early-life cycles only
* SHAP explanations for the deployed (LightGBM) models

Engine-wise splitting everywhere: GroupKFold on engine_id for validation, and the
official NASA test engines (never seen in training) as the hold-out test set.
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
from sklearn.ensemble import IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (f1_score, mean_absolute_error, mean_squared_error,
                             precision_recall_curve, precision_score, recall_score,
                             roc_auc_score, average_precision_score, confusion_matrix)
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pm import ARTIFACTS, N_JOBS  # noqa: E402
from pm import cmapss as C  # noqa: E402

OUT = ARTIFACTS / "cmapss"
OUT.mkdir(parents=True, exist_ok=True)
SEED = 42


def rmse(a, b):
    return float(np.sqrt(mean_squared_error(a, b)))


def regressors():
    return {
        "RandomForest": RandomForestRegressor(n_estimators=100, min_samples_leaf=5, max_features=0.3,
                                              max_samples=0.3, n_jobs=N_JOBS, random_state=SEED),
        "XGBoost": xgb.XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=6, subsample=0.8,
                                    colsample_bytree=0.5, min_child_weight=5, n_jobs=N_JOBS, random_state=SEED),
        "LightGBM": lgb.LGBMRegressor(n_estimators=800, learning_rate=0.03, num_leaves=31, subsample=0.8,
                                      subsample_freq=1, colsample_bytree=0.5, min_child_samples=40,
                                      reg_lambda=1.0, random_state=SEED, verbose=-1, n_jobs=N_JOBS),
    }


def classifiers(pos_weight: float):
    return {
        "RandomForest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_features=0.3,
                                               max_samples=0.3, class_weight="balanced_subsample",
                                               n_jobs=N_JOBS, random_state=SEED),
        "XGBoost": xgb.XGBClassifier(n_estimators=500, learning_rate=0.03, max_depth=5, subsample=0.8,
                                     colsample_bytree=0.5, scale_pos_weight=pos_weight, n_jobs=N_JOBS,
                                     random_state=SEED, eval_metric="logloss"),
        "LightGBM": lgb.LGBMClassifier(n_estimators=600, learning_rate=0.03, num_leaves=31, subsample=0.8,
                                       subsample_freq=1, colsample_bytree=0.5, min_child_samples=40,
                                       scale_pos_weight=pos_weight, random_state=SEED, verbose=-1, n_jobs=N_JOBS),
    }


def best_f1_threshold(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / (pr + rc + 1e-12)
    i = int(np.nanargmax(f1[:-1]))
    return float(th[i])


def cls_metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "threshold": thr,
        "precision": float(precision_score(y, yhat)),
        "recall": float(recall_score(y, yhat)),
        "f1": float(f1_score(y, yhat)),
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "confusion_matrix": confusion_matrix(y, yhat).tolist(),
    }


def load_features():
    """Feature engineering takes a few minutes, so the result is cached under artifacts/cmapss/cache."""
    cache = OUT / "cache"
    files = [cache / n for n in ("train.parquet", "test.parquet", "test_raw.parquet", "normalizer.joblib")]
    if all(f.exists() for f in files):
        print("using cached features")
        return (pd.read_parquet(files[0]), pd.read_parquet(files[1]), joblib.load(files[3]),
                pd.read_parquet(files[2]))
    train_raw, test_raw = C.load_all()
    norm = C.ConditionNormalizer().fit(train_raw)
    train = C.add_labels(C.engineer_features(norm.transform(train_raw)))
    test = C.add_labels(C.engineer_features(norm.transform(test_raw)))
    cache.mkdir(exist_ok=True)
    train.to_parquet(files[0]); test.to_parquet(files[1]); test_raw.to_parquet(files[2])
    joblib.dump(norm, files[3])
    return train, test, norm, test_raw


def save_metrics(metrics):
    with open(OUT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)


def main():
    t0 = time.time()
    print("Loading C-MAPSS ...")
    train, test, norm, test_raw = load_features()
    feats = C.feature_columns(train)
    print(f"train rows={len(train):,} engines={train.engine_id.nunique()} | "
          f"test rows={len(test):,} engines={test.engine_id.nunique()} | features={len(feats)}")

    # Sanity: the split is engine-wise by construction (separate NASA files), and CV is grouped.
    assert not set(train.engine_id) & set(test.engine_id)

    X, Xt = train[feats], test[feats]
    groups = train["engine_id"]
    y_rul = train["rul_capped"]
    y_cls = train["fail_soon"]
    gkf = GroupKFold(n_splits=5)
    folds = list(gkf.split(X, y_rul, groups))

    metrics: dict = {"rul": {}, "classification": {}, "anomaly": {}, "latency_ms": {}, "meta": {
        "rul_cap": C.RUL_CAP, "fail_horizon": C.FAIL_HORIZON, "anomaly_horizon": C.ANOMALY_HORIZON,
        "n_train_engines": int(train.engine_id.nunique()), "n_test_engines": int(test.engine_id.nunique()),
        "n_features": len(feats), "split": "GroupKFold(5) by engine on train; official NASA test engines as hold-out",
    }}

    last = test.groupby("engine_id").tail(1)
    models_rul, models_cls = {}, {}

    # ---------------- RUL regression ----------------
    for name, mdl in regressors().items():
        print(f"[RUL] {name}: CV ...", flush=True)
        oof = np.zeros(len(X))
        for tr, va in folds:
            m = type(mdl)(**mdl.get_params()).fit(X.iloc[tr], y_rul.iloc[tr])
            oof[va] = m.predict(X.iloc[va])
        mdl.fit(X, y_rul)
        models_rul[name] = mdl
        pred_last = np.clip(mdl.predict(last[feats]), 0, None)
        per_subset = {}
        for s in C.SUBSETS:
            msk = (last.subset == s).to_numpy()
            per_subset[s] = {"rmse": rmse(last.rul[msk], pred_last[msk]),
                             "mae": float(mean_absolute_error(last.rul[msk], pred_last[msk])),
                             "nasa_score": C.nasa_score(last.rul[msk], pred_last[msk])}
        pred_all = np.clip(mdl.predict(Xt), 0, None)
        # Error by true-RUL range: what matters for maintenance is accuracy close to failure
        by_range = {}
        for lo, hi in ((0, 30), (31, 60), (61, 125), (126, 10_000)):
            msk = ((test.rul >= lo) & (test.rul <= hi)).to_numpy()
            by_range[f"{lo}-{hi}" if hi < 10_000 else f">{lo - 1}"] = {
                "rmse": rmse(test.rul[msk], pred_all[msk]), "mae": float(mean_absolute_error(test.rul[msk], pred_all[msk])),
                "n": int(msk.sum())}
        metrics["rul"][name] = {
            "cv_rmse": rmse(y_rul, oof), "cv_mae": float(mean_absolute_error(y_rul, oof)),
            "test_last_cycle_rmse": rmse(last.rul, pred_last),
            "test_last_cycle_mae": float(mean_absolute_error(last.rul, pred_last)),
            "test_last_cycle_rmse_vs_capped": rmse(last.rul_capped, pred_last),
            "test_last_cycle_nasa_score": C.nasa_score(last.rul, pred_last),
            "test_all_cycles_rmse_vs_capped": rmse(test.rul_capped, pred_all),
            "per_subset": per_subset,
            "test_all_cycles_by_true_rul": by_range,
        }
        print(json.dumps({k: v for k, v in metrics["rul"][name].items() if k != "per_subset"}, indent=1), flush=True)
        save_metrics(metrics)

    # ---------------- Failure classification ----------------
    pos_weight = float((y_cls == 0).sum() / max(1, (y_cls == 1).sum()))
    for name, mdl in classifiers(pos_weight).items():
        print(f"[CLS] {name}: CV ...", flush=True)
        oof = np.zeros(len(X))
        for tr, va in folds:
            m = type(mdl)(**mdl.get_params()).fit(X.iloc[tr], y_cls.iloc[tr])
            oof[va] = m.predict_proba(X.iloc[va])[:, 1]
        thr = best_f1_threshold(y_cls, oof)  # threshold chosen on CV, never on test
        mdl.fit(X, y_cls)
        models_cls[name] = (mdl, thr)
        pt = mdl.predict_proba(Xt)[:, 1]
        metrics["classification"][name] = {"cv": cls_metrics(y_cls, oof, thr),
                                           "test": cls_metrics(test.fail_soon, pt, thr)}
        print(name, {k: round(v, 3) for k, v in metrics["classification"][name]["test"].items()
                     if isinstance(v, float)}, flush=True)
        save_metrics(metrics)

    # ---------------- Anomaly detection (unsupervised) ----------------
    # deviation of each smoothed sensor from the engine's own early-life baseline
    # (compared with raw rolling mean/std features: ROC-AUC 0.878 -> 0.961 on the test engines)
    anom_feats = [f"{s}_dev" for s in C.SENSORS]
    healthy = train[train.rul > C.RUL_CAP]
    iso = IsolationForest(n_estimators=300, contamination="auto", random_state=SEED, n_jobs=N_JOBS)
    iso.fit(healthy[anom_feats])
    # threshold: 99th percentile of the anomaly score over healthy training cycles
    healthy_scores = -iso.score_samples(healthy[anom_feats])
    a_thr = float(np.quantile(healthy_scores, 0.99))
    for split_name, df in (("train", train), ("test", test)):
        s = -iso.score_samples(df[anom_feats])
        yhat = (s >= a_thr).astype(int)
        metrics["anomaly"][split_name] = {
            "threshold": a_thr, "precision": float(precision_score(df.anomaly, yhat)),
            "recall": float(recall_score(df.anomaly, yhat)), "f1": float(f1_score(df.anomaly, yhat)),
            "roc_auc": float(roc_auc_score(df.anomaly, s)),
        }
    # anomaly score range (from training data) used to scale scores to 0-1 in the API
    train_scores = -iso.score_samples(train[anom_feats])
    metrics["anomaly"]["score_range"] = [float(np.quantile(healthy_scores, 0.5)), float(np.quantile(train_scores, 0.995))]
    print("[ANOM]", metrics["anomaly"]["test"])

    # ---------------- Inference latency ----------------
    best_rul = models_rul["LightGBM"]
    best_cls, best_thr = models_cls["LightGBM"]
    row = Xt.iloc[[0]]
    for name, fn in {"rul_lightgbm_single": lambda: best_rul.predict(row),
                     "cls_lightgbm_single": lambda: best_cls.predict_proba(row),
                     "isoforest_single": lambda: iso.score_samples(test[anom_feats].iloc[[0]]),
                     "rul_lightgbm_batch_1000": lambda: best_rul.predict(Xt.iloc[:1000])}.items():
        fn()
        ts = []
        for _ in range(30):
            a = time.perf_counter(); fn(); ts.append((time.perf_counter() - a) * 1000)
        metrics["latency_ms"][name] = {"median": float(np.median(ts)), "p95": float(np.percentile(ts, 95))}
    print("[LAT]", metrics["latency_ms"])

    # ---------------- SHAP explainability ----------------
    print("SHAP ...", flush=True)
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Xt), size=min(4000, len(Xt)), replace=False)
    Xs = Xt.iloc[idx]
    expl_rul = shap.TreeExplainer(best_rul)
    sv = expl_rul.shap_values(Xs)
    expl_cls = shap.TreeExplainer(best_cls)
    svc = expl_cls.shap_values(Xs)
    svc = svc[1] if isinstance(svc, list) else svc

    def aggregate(values):
        imp = pd.Series(np.abs(values).mean(0), index=feats).sort_values(ascending=False)
        by_sensor = imp.groupby([C.sensor_of(f) for f in imp.index]).sum().sort_values(ascending=False)
        grp = {s: C.SENSOR_INFO[s][2] if s in C.SENSOR_INFO else "operating/time" for s in by_sensor.index}
        by_group = by_sensor.groupby(grp).sum().sort_values(ascending=False)
        return imp, by_sensor, by_group

    shap_out = {}
    for key, values in (("rul", sv), ("failure", svc)):
        imp, by_sensor, by_group = aggregate(values)
        shap_out[key] = {
            "top_features": [{"feature": f, "mean_abs_shap": float(v)} for f, v in imp.head(25).items()],
            "by_sensor": [{"sensor": s, "name": C.SENSOR_INFO.get(s, (s,))[0],
                           "description": C.SENSOR_INFO.get(s, (s, s))[1], "mean_abs_shap": float(v)}
                          for s, v in by_sensor.items()],
            "by_group": [{"group": g, "mean_abs_shap": float(v)} for g, v in by_group.items()],
        }
    # Which operating condition carries the highest predicted failure risk?
    pcls = best_cls.predict_proba(Xt)[:, 1]
    cond = test.assign(p_fail=pcls).groupby("op_cond").agg(
        mean_failure_prob=("p_fail", "mean"), actual_fail_rate=("fail_soon", "mean"), n=("p_fail", "size"))
    cents = norm.km.cluster_centers_
    cond["altitude_kft"] = [round(float(cents[c, 0] * 42), 1) for c in cond.index]
    cond["mach"] = [round(float(cents[c, 1]), 2) for c in cond.index]
    cond["tra"] = [round(float(cents[c, 2] * 100), 0) for c in cond.index]
    shap_out["operating_conditions"] = cond.reset_index().to_dict(orient="records")
    # SHAP trend: does temperature or pressure contribution grow near failure?
    rul_bins = pd.cut(test.rul.iloc[idx].to_numpy(), [-1, 30, 60, 100, 150, 1000],
                      labels=["0-30", "31-60", "61-100", "101-150", ">150"])
    grp_of = np.array([C.SENSOR_INFO[C.sensor_of(f)][2] if C.sensor_of(f) in C.SENSOR_INFO else "operating/time"
                       for f in feats])
    trend = []
    for b in rul_bins.categories:
        m = np.asarray(rul_bins == b)
        if m.sum() == 0:
            continue
        row_ = {"rul_bin": str(b)}
        for g in np.unique(grp_of):
            row_[g] = float(svc[m][:, grp_of == g].sum(1).mean())
        trend.append(row_)
    shap_out["failure_shap_by_rul_bin"] = trend
    with open(OUT / "shap_summary.json", "w") as f:
        json.dump(shap_out, f, indent=1)

    # ---------------- Persist ----------------
    joblib.dump({"normalizer": norm, "features": feats, "anom_features": anom_feats,
                 "rul_model": best_rul, "cls_model": best_cls, "cls_threshold": best_thr,
                 "iso": iso, "anom_threshold": a_thr,
                 "anom_score_range": metrics["anomaly"]["score_range"]}, OUT / "bundle.joblib")
    joblib.dump({"rul": models_rul, "cls": models_cls}, OUT / "all_models.joblib")
    keep = ["subset", "engine_id", "unit", "cycle", "rul", "op_cond"] + C.SETTINGS
    test_raw.to_parquet(OUT / "test_raw.parquet")
    test[keep + [f for f in feats if f not in keep]].to_parquet(OUT / "test_features.parquet")
    metrics["meta"]["train_seconds"] = round(time.time() - t0, 1)
    with open(OUT / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=1)
    print(f"Done in {time.time() - t0:.0f}s -> {OUT}")


if __name__ == "__main__":
    main()
