"""Extract vibration features from the NASA IMS bearing run-to-failure snapshots.

Each snapshot: 20,480 samples @ 20 kHz (~1 s). Shaft 2000 rpm, Rexnord ZA-2115 bearings.
Test 1: 8 channels (2 per bearing) -> we use the first channel of each bearing.
Test 2/3: 4 channels (1 per bearing).
"""
from __future__ import annotations

import sys
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pm import ARTIFACTS, DATA, N_JOBS  # noqa: E402
from pm.signal_features import defect_features, fft_features, time_features  # noqa: E402

FS = 20_000
# Defect frequencies for ZA-2115 at 2000 rpm (IMS readme / Qiu et al. 2006)
DEFECTS = {"bpfo": 236.4, "bpfi": 296.9, "bsf": 280.4, "ftf": 14.8}
ENV_BAND = (1000.0, 9000.0)
TESTS = {
    1: {"dir": "1st_test", "channels": {1: 0, 2: 2, 3: 4, 4: 6}},
    2: {"dir": "2nd_test", "channels": {1: 0, 2: 1, 3: 2, 4: 3}},
    3: {"dir": "4th_test", "channels": {1: 0, 2: 1, 3: 2, 4: 3}},  # 3rd_test.rar extracts to 4th_test/txt
}
# Known failures at the end of each test (IMS readme)
FAILURES = {(1, 3): "inner race", (1, 4): "roller element", (2, 1): "outer race", (3, 3): "outer race"}


def find_files(test: int) -> list[Path]:
    base = DATA / "extracted" / "IMS" / TESTS[test]["dir"]
    files = [p for p in base.rglob("*") if p.is_file() and p.name.count(".") == 5]
    return sorted(files, key=lambda p: p.name)


def process(args):
    test, path = args
    try:
        arr = pd.read_csv(path, sep="\t", header=None, dtype=np.float32).to_numpy()
    except Exception as e:  # corrupt snapshot
        return [{"error": str(e), "file": str(path)}]
    ts = datetime.strptime(path.name, "%Y.%m.%d.%H.%M.%S")
    rows = []
    for bearing, ch in TESTS[test]["channels"].items():
        x = arr[:, ch].astype(np.float64)
        r = {"test": test, "bearing": bearing, "timestamp": ts}
        r.update(time_features(x, "vib"))
        r.update(fft_features(x, FS, "vib", n_bands=8, fmax=10_000))
        r.update(defect_features(x, FS, "vib", DEFECTS, ENV_BAND))
        rows.append(r)
    return rows


def main():
    jobs = [(t, p) for t in TESTS for p in find_files(t)]
    print(f"{len(jobs)} snapshots")
    out = []
    with Pool(N_JOBS) as pool:
        for i, rows in enumerate(pool.imap(process, jobs, chunksize=16)):
            out.extend(r for r in rows if "error" not in r)
            if i % 1000 == 0:
                print(i, flush=True)
    df = pd.DataFrame(out).sort_values(["test", "bearing", "timestamp"]).reset_index(drop=True)
    df["failed"] = [int((t, b) in FAILURES) for t, b in zip(df.test, df.bearing)]
    df["failure_mode"] = [FAILURES.get((t, b), "none") for t, b in zip(df.test, df.bearing)]
    end = df.groupby("test")["timestamp"].transform("max")
    start = df.groupby("test")["timestamp"].transform("min")
    df["hours_to_end"] = (end - df.timestamp).dt.total_seconds() / 3600
    df["life_frac"] = (df.timestamp - start) / (end - start)
    dest = ARTIFACTS / "ims"
    dest.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest / "ims_features.parquet")
    print(df.groupby(["test", "bearing"]).size())


if __name__ == "__main__":
    main()
