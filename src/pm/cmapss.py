"""NASA C-MAPSS turbofan data loading, condition normalisation and feature engineering."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans

from . import DATA

CMAPSS_DIR = DATA / "CMAPSSData"
SUBSETS = ["FD001", "FD002", "FD003", "FD004"]
SUBSET_META = {  # (number of operating conditions, number of fault modes)
    "FD001": (1, 1), "FD002": (6, 1), "FD003": (1, 2), "FD004": (6, 2),
}
RUL_CAP = 125          # piece-wise linear RUL target (degradation not visible early in life)
FAIL_HORIZON = 30      # "failure soon" = fails within 30 cycles
ANOMALY_HORIZON = 60   # anomaly-detection positive label: within 60 cycles of failure

SETTINGS = ["setting1", "setting2", "setting3"]
RAW_SENSORS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle"] + SETTINGS + RAW_SENSORS

# Physical meaning of the 21 sensors (Saxena et al., 2008)
SENSOR_INFO = {
    "s1": ("T2", "Fan inlet temperature", "temperature"),
    "s2": ("T24", "LPC outlet temperature", "temperature"),
    "s3": ("T30", "HPC outlet temperature", "temperature"),
    "s4": ("T50", "LPT outlet temperature", "temperature"),
    "s5": ("P2", "Fan inlet pressure", "pressure"),
    "s6": ("P15", "Bypass-duct pressure", "pressure"),
    "s7": ("P30", "HPC outlet pressure", "pressure"),
    "s8": ("Nf", "Physical fan speed", "speed"),
    "s9": ("Nc", "Physical core speed", "speed"),
    "s10": ("epr", "Engine pressure ratio", "pressure"),
    "s11": ("Ps30", "HPC outlet static pressure", "pressure"),
    "s12": ("phi", "Fuel flow / Ps30 ratio", "flow"),
    "s13": ("NRf", "Corrected fan speed", "speed"),
    "s14": ("NRc", "Corrected core speed", "speed"),
    "s15": ("BPR", "Bypass ratio", "flow"),
    "s16": ("farB", "Burner fuel-air ratio", "flow"),
    "s17": ("htBleed", "Bleed enthalpy", "flow"),
    "s18": ("Nf_dmd", "Demanded fan speed", "speed"),
    "s19": ("PCNfR_dmd", "Demanded corrected fan speed", "speed"),
    "s20": ("W31", "HPT coolant bleed", "flow"),
    "s21": ("W32", "LPT coolant bleed", "flow"),
}
# Sensors that carry degradation information (others are constant or set-points)
SENSORS = ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s14", "s15", "s17", "s20", "s21"]


def _read(path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None)
    df = df.iloc[:, :26]
    df.columns = COLUMNS
    return df


def load_subset(subset: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (train, test) with an `rul` column on both (test RUL reconstructed
    from the official RUL_FDxxx.txt end-of-series values)."""
    train = _read(CMAPSS_DIR / f"train_{subset}.txt")
    test = _read(CMAPSS_DIR / f"test_{subset}.txt")
    end_rul = pd.read_csv(CMAPSS_DIR / f"RUL_{subset}.txt", header=None).iloc[:, 0].to_numpy()

    max_cycle = train.groupby("unit")["cycle"].transform("max")
    train["rul"] = max_cycle - train["cycle"]

    last = test.groupby("unit")["cycle"].transform("max")
    test["rul"] = end_rul[test["unit"].to_numpy() - 1] + (last - test["cycle"])

    for prefix, df in (("train-", train), ("", test)):
        df.insert(0, "subset", subset)
        df["n_conditions"], df["n_faults"] = SUBSET_META[subset]
        # train and test unit numbers both restart at 1 but are different physical engines
        df["engine_id"] = prefix + df["subset"] + "_" + df["unit"].astype(str).str.zfill(3)
    return train, test


def load_all() -> tuple[pd.DataFrame, pd.DataFrame]:
    tr, te = zip(*(load_subset(s) for s in SUBSETS))
    return pd.concat(tr, ignore_index=True), pd.concat(te, ignore_index=True)


class ConditionNormalizer:
    """Clusters the 3 operating settings into 6 flight conditions and z-scores
    every sensor within its condition (fit on training data only)."""

    def __init__(self, n_conditions: int = 6, seed: int = 0):
        self.km = KMeans(n_clusters=n_conditions, n_init=10, random_state=seed)
        self.stats: dict[int, tuple[pd.Series, pd.Series]] = {}

    def _settings(self, df):
        s = df[SETTINGS].to_numpy(dtype=float).copy()
        s[:, 0] /= 42.0   # altitude kft  -> ~[0,1]
        s[:, 2] /= 100.0  # throttle resolver angle
        return s

    def fit(self, df: pd.DataFrame):
        cond = self.km.fit_predict(self._settings(df))
        for c in np.unique(cond):
            sub = df.loc[cond == c, SENSORS]
            self.stats[int(c)] = (sub.mean(), sub.std().replace(0, 1.0))
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["op_cond"] = self.km.predict(self._settings(df))
        out = df[SENSORS].astype(float).copy()
        for c, (mu, sd) in self.stats.items():
            m = df["op_cond"] == c
            out.loc[m] = (df.loc[m, SENSORS] - mu) / sd
        df[SENSORS] = out
        return df


ROLL_WINDOWS = (5, 15, 30)


def _rolling_slope(s: pd.Series, w: int) -> pd.Series:
    t = pd.Series(np.arange(len(s), dtype=float), index=s.index)
    cov = s.rolling(w, min_periods=3).cov(t)
    var = t.rolling(w, min_periods=3).var()
    return (cov / var).fillna(0.0)


BASELINE = 20


def _causal_baseline(v: pd.Series) -> pd.Series:
    b = v.expanding().mean()
    if len(b) > BASELINE:
        b.iloc[BASELINE:] = b.iloc[BASELINE - 1]
    return b


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Causal per-engine rolling features (only past and current cycles are used)."""
    df = df.sort_values(["engine_id", "cycle"]).reset_index(drop=True)
    feats = {}
    g = df.groupby("engine_id", sort=False)
    for s in SENSORS:
        x = g[s]
        feats[f"{s}"] = df[s]
        for w in ROLL_WINDOWS:
            feats[f"{s}_mean{w}"] = x.transform(lambda v, w=w: v.rolling(w, min_periods=1).mean())
        for w in (15, 30):
            feats[f"{s}_std{w}"] = x.transform(lambda v, w=w: v.rolling(w, min_periods=2).std()).fillna(0)
            feats[f"{s}_slope{w}"] = x.transform(lambda v, w=w: _rolling_slope(v, w))
        feats[f"{s}_skew30"] = x.transform(lambda v: v.rolling(30, min_periods=4).skew()).fillna(0)
        feats[f"{s}_kurt30"] = x.transform(lambda v: v.rolling(30, min_periods=5).kurt()).fillna(0)
        feats[f"{s}_p2p30"] = x.transform(lambda v: v.rolling(30, min_periods=1).max() - v.rolling(30, min_periods=1).min())
        feats[f"{s}_ewm"] = x.transform(lambda v: v.ewm(alpha=0.1).mean())
        feats[f"{s}_delta"] = df[s] - feats[f"{s}_ewm"]  # deviation from smoothed trend
        # deviation from the engine's OWN early-life baseline (engines start with different
        # initial wear). Causal: baseline = expanding mean, frozen after the first BASELINE cycles.
        feats[f"{s}_dev"] = feats[f"{s}_ewm"] - x.transform(_causal_baseline)
    F = pd.DataFrame(feats)
    meta_cols = ["subset", "engine_id", "unit", "cycle", "rul", "op_cond", "n_conditions", "n_faults"] + SETTINGS
    meta = df[[c for c in meta_cols if c in df.columns]]
    return pd.concat([meta, F], axis=1)


def feature_columns(df: pd.DataFrame) -> list[str]:
    exclude = {"subset", "engine_id", "unit", "rul", "rul_capped", "fail_soon", "anomaly"}
    return [c for c in df.columns if c not in exclude]


def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    df["rul_capped"] = df["rul"].clip(upper=RUL_CAP)
    df["fail_soon"] = (df["rul"] <= FAIL_HORIZON).astype(int)
    df["anomaly"] = (df["rul"] <= ANOMALY_HORIZON).astype(int)
    return df


def sensor_of(feature: str) -> str:
    """Map an engineered feature name back to its source sensor (or itself)."""
    base = feature.split("_")[0]
    return base if base in SENSOR_INFO else feature


def nasa_score(y_true, y_pred) -> float:
    """PHM08 asymmetric scoring: late predictions are penalised more."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
