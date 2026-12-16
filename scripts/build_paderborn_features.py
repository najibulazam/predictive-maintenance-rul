"""Feature extraction for the Paderborn (KAt) bearing dataset.

Each .mat file = one 4 s measurement: vibration (64 kHz), two motor phase currents
(64 kHz), plus slow channels (speed, torque, force, temperature).
File name encodes operating condition: N{rpm/100}_M{torque*10}_F{force/100}_{bearing}_{rep}.
Each measurement is split into 0.5 s segments.
"""
from __future__ import annotations

import re
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pm import ARTIFACTS, DATA, N_JOBS  # noqa: E402
from pm.signal_features import defect_features, fft_features, time_features  # noqa: E402

FS = 64_000
SEG = 32_000  # 0.5 s
N_SEG = 8
# Ball bearing 6203 defect-frequency multipliers of shaft frequency
DEFECT_MULT = {"bpfo": 3.05, "bpfi": 4.95, "bsf": 1.99, "ftf": 0.38}
ENV_BAND = (2000.0, 12000.0)
ARTIFICIAL = {"KA01", "KA03", "KA05", "KA06", "KA07", "KA08", "KA09",
              "KI01", "KI03", "KI05", "KI07", "KI08"}


def fault_class(code: str) -> str:
    return {"K0": "healthy", "KA": "outer_race", "KI": "inner_race", "KB": "outer+inner"}[code[:2]]


def damage_origin(code: str) -> str:
    if code.startswith("K0"):
        return "none"
    return "artificial" if code in ARTIFICIAL else "real"


def read_channels(path: Path) -> dict[str, np.ndarray]:
    m = loadmat(path, squeeze_me=True, struct_as_record=False)
    key = [k for k in m if not k.startswith("__")][0]
    rec = m[key]
    chans = {}
    for y in np.atleast_1d(rec.Y):
        chans[str(y.Name)] = np.asarray(y.Data, dtype=np.float64).ravel()
    return chans


def process(path: Path):
    mt = re.match(r"N(\d+)_M(\d+)_F(\d+)_(K[A-Z0-9]+)_(\d+)", path.stem)
    if not mt:
        return []
    rpm, torque, force = int(mt[1]) * 100, int(mt[2]) / 10, int(mt[3]) * 100
    bearing, rep = mt[4], int(mt[5])
    try:
        ch = read_channels(path)
    except Exception as e:
        print("ERR", path, e, flush=True)
        return []
    vib = ch.get("vibration_1")
    c1, c2 = ch.get("phase_current_1"), ch.get("phase_current_2")
    if vib is None or c1 is None or c2 is None:
        return []
    temp = float(np.mean(ch["temp_2_bearing_module"])) if "temp_2_bearing_module" in ch else np.nan
    fr = rpm / 60.0
    defects = {k: v * fr for k, v in DEFECT_MULT.items()}
    rows = []
    for s in range(N_SEG):
        a, b = s * SEG, (s + 1) * SEG
        if b > min(len(vib), len(c1), len(c2)):
            break
        r = {"bearing": bearing, "rep": rep, "segment": s, "rpm": rpm, "torque_nm": torque,
             "radial_force_n": force, "condition": f"N{mt[1]}_M{mt[2]}_F{mt[3]}",
             "fault": fault_class(bearing), "damage": damage_origin(bearing), "temp_c": temp}
        x = vib[a:b]
        r.update(time_features(x, "vib"))
        r.update(fft_features(x, FS, "vib", n_bands=8, fmax=16_000))
        r.update(defect_features(x, FS, "vib", defects, ENV_BAND))
        for name, c in (("cur1", c1[a:b]), ("cur2", c2[a:b])):
            r.update(time_features(c, name))
            r.update(fft_features(c, FS, name, n_bands=8, fmax=2_000))
        rows.append(r)
    return rows


def main():
    files = sorted((DATA / "extracted" / "paderborn").rglob("*.mat"))
    print(f"{len(files)} .mat files", flush=True)
    out = []
    with Pool(N_JOBS) as pool:
        for i, rows in enumerate(pool.imap_unordered(process, files, chunksize=4)):
            out.extend(rows)
            if i % 200 == 0:
                print(i, flush=True)
    df = pd.DataFrame(out).sort_values(["bearing", "condition", "rep", "segment"]).reset_index(drop=True)
    dest = ARTIFACTS / "paderborn"
    dest.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dest / "paderborn_features.parquet")
    print(df.groupby(["fault", "damage"]).bearing.nunique())
    print(df.shape)


if __name__ == "__main__":
    main()
