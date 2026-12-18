# Setup & usage

## 1. Data (not included, ~6 GB)

Download and place under `data/`:

- **NASA C-MAPSS**: unzip `CMAPSSData.zip` to `data/CMAPSSData/` (`train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt`).
  Source: [Zenodo record 15346912](https://zenodo.org/records/15346912).
- **NASA IMS Bearings**: extract the three test archives to `data/extracted/IMS/`.
  Source: [data.nasa.gov/dataset/ims-bearings](https://data.nasa.gov/dataset/ims-bearings).
- **Paderborn bearing data**: extract the 31 `.rar` files (K001–KI21) to `data/extracted/paderborn/`.
  Source: [Zenodo record 15845309](https://zenodo.org/records/15845309).

## 2. Python environment

```bash
uv venv .venv --python 3.12          # or: python -m venv .venv
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
```

## 3. Train

CPU use is capped at 4 threads by default. Set `PM_N_JOBS` to change it (e.g. `PM_N_JOBS=2` on a small laptop).
Run the scripts one after another. Times are for a Ryzen 5 5500U at 4 threads:

| Script | Does | Time |
|---|---|---|
| `scripts/train_cmapss.py` | RUL, failure and anomaly models, SHAP, latency | ~35 min |
| `scripts/train_lstm.py` | optional LSTM | ~6 min |
| `scripts/build_ims_features.py` | IMS vibration features | ~2 min |
| `scripts/train_ims.py` | IMS anomaly detection + lead time | ~1 min |
| `scripts/build_paderborn_features.py` | Paderborn vibration + current features | ~5 min |
| `scripts/train_paderborn.py` | fault diagnosis, split comparison, SHAP | ~4 min |

```bash
.venv/Scripts/python scripts/train_cmapss.py
```

## 4. Dashboard

Build the frontend once (and again after changing `frontend/src`):

```bash
cd frontend
npm install
node node_modules/vite/bin/vite.js build
cd ..
```

Start the server:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8010
```

Open http://127.0.0.1:8010 and stop with `Ctrl + C`.

For frontend development, run `node node_modules/vite/bin/vite.js` in `frontend/` (it proxies `/api` to port 8010).

## API

| Endpoint | Description |
|---|---|
| `GET /api/fleet` | latest status of every test engine |
| `GET /api/engines/{id}?cycle=N` | history, sensors, SHAP explanation and recommendation at any cycle |
| `POST /api/predict` | score a live engine from its raw sensor history |
| `GET /api/ims/{test}/{bearing}` | IMS bearing health-indicator series |
| `GET /api/metrics` | all evaluation results |

Interactive docs: http://127.0.0.1:8010/docs

## Troubleshooting

| Problem | Fix |
|---|---|
| `address already in use` | another server is on that port: stop it with `Ctrl + C`, or use `--port 8020` |
| Dashboard says "Cannot reach the API" | check that the uvicorn server is running |
| `npm run build` fails on Windows | npm scripts break when the folder path contains `&`; call `node node_modules/...` directly |
| Frontend changes don't show | rebuild (step 4), then refresh the browser |

## Project structure

```
src/pm/          library: data loading, features, signal processing
scripts/         training and feature-extraction scripts
api/main.py      FastAPI backend (also serves the built dashboard)
frontend/        React + TypeScript + Plotly dashboard (Vite)
artifacts/       metrics (JSON) and trained models (generated)
docs/            results, methods, setup
snaps/           dashboard screenshots used in the README
```
