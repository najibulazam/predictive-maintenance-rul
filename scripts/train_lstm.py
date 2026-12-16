"""Optional: LSTM sequence model for C-MAPSS RUL (PyTorch, CPU-friendly).

Input: last 30 cycles of the 14 condition-normalised sensors (+ subset flags).
Validation: 15 % of TRAIN engines held out (engine-wise) for early stopping.
Test: last window of every official NASA test engine.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pm import ARTIFACTS  # noqa: E402
from pm import cmapss as C  # noqa: E402

WIN = 30
SEED = 42
OUT = ARTIFACTS / "cmapss"
torch.manual_seed(SEED)
torch.set_num_threads(int(__import__("os").environ.get("PM_N_JOBS", "4")))
np.random.seed(SEED)


def windows(df, last_only=False):
    cols = C.SENSORS
    Xs, ys, ids = [], [], []
    for eid, g in df.groupby("engine_id", sort=False):
        a = g.sort_values("cycle")[cols].to_numpy(np.float32)
        flags = np.array([g.n_conditions.iloc[0] == 6, g.n_faults.iloc[0] == 2], np.float32)
        a = np.hstack([a, np.tile(flags, (len(a), 1))])
        pad = np.vstack([np.repeat(a[:1], WIN - 1, 0), a])  # pad early cycles with the first reading
        y = np.minimum(g.sort_values("cycle").rul.to_numpy(np.float32), C.RUL_CAP)
        idx = [len(a) - 1] if last_only else range(len(a))
        for i in idx:
            Xs.append(pad[i:i + WIN]); ys.append(y[i]); ids.append(eid)
    return np.stack(Xs), np.array(ys), np.array(ids)


class Net(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.lstm = nn.LSTM(n_in, 64, num_layers=2, batch_first=True, dropout=0.2)
        self.head = nn.Sequential(nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        h, _ = self.lstm(x)
        return self.head(h[:, -1]).squeeze(-1)


def main():
    tr_raw, te_raw = C.load_all()
    norm = C.ConditionNormalizer().fit(tr_raw)
    tr, te = norm.transform(tr_raw), norm.transform(te_raw)
    engines = tr.engine_id.unique()
    rng = np.random.default_rng(SEED)
    val_e = set(rng.choice(engines, size=int(0.15 * len(engines)), replace=False))
    Xtr, ytr, _ = windows(tr[~tr.engine_id.isin(val_e)])
    Xva, yva, _ = windows(tr[tr.engine_id.isin(val_e)])
    Xte, yte_capped, ids = windows(te, last_only=True)
    true_last = te.groupby("engine_id").rul.last().reindex(ids).to_numpy()
    print(Xtr.shape, Xva.shape, Xte.shape, flush=True)

    model = Net(Xtr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    Xva_t = torch.from_numpy(Xva)
    best, best_state, bad = 1e9, None, 0
    for ep in range(40):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        for i in range(0, len(perm), 512):
            b = perm[i:i + 512]
            opt.zero_grad()
            loss = nn.functional.mse_loss(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            pv = model(Xva_t).numpy()
        v = float(np.sqrt(np.mean((pv - yva) ** 2)))
        sched.step(v)
        print(f"epoch {ep:2d} val_rmse={v:.2f}", flush=True)
        if v < best - 0.05:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
            if bad >= 6:
                break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        p = np.clip(model(torch.from_numpy(Xte)).numpy(), 0, None)
    res = {"val_rmse_capped": best,
           "test_last_cycle_rmse": float(np.sqrt(np.mean((p - true_last) ** 2))),
           "test_last_cycle_mae": float(np.mean(np.abs(p - true_last))),
           "test_last_cycle_nasa_score": C.nasa_score(true_last, p), "per_subset": {}}
    for s in C.SUBSETS:
        m = np.char.startswith(ids.astype(str), s)
        res["per_subset"][s] = {"rmse": float(np.sqrt(np.mean((p[m] - true_last[m]) ** 2))),
                                "mae": float(np.mean(np.abs(p[m] - true_last[m])))}
    print(json.dumps(res, indent=1))
    torch.save(model.state_dict(), OUT / "lstm.pt")
    (OUT / "lstm_metrics.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
