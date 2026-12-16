# Predictive Maintenance & Remaining Useful Life (RUL) Prediction

**The problem:** factories maintain motors, bearings and turbines on a fixed schedule. Healthy parts get serviced too early,
while failing ones break down before their next check.

**The solution:** an AI system that reads sensor data and reports, for every machine, **how healthy it is, how long it will
keep running, whether it will fail soon, and why**. All of it appears on one dashboard with a maintenance recommendation.

![Dashboard](docs/screenshots/engine-health.png)

## Impact

Every number is measured on machines the models have **never seen**.

| | Result |
|---|---|
| **89 %** of imminent failures caught | failures within the next 30 cycles: 89.3 % recall at **90 %** precision (F1 89.4 %) |
| **~3 cycles** average error near failure | RUL prediction, MAE 3.2 cycles when < 30 cycles are left; 26 % lower error than the baseline features |
| **4 / 4** bearing failures warned **41–119 h** in advance | from raw 20 kHz vibration; no false alarms in the first half of life on 11 of 12 bearings |
| **90 %** of unseen bearings correctly flagged | healthy vs damaged, from vibration + motor current |
| **Why**, not just what | SHAP: HPC pressure (Ps30) and turbine temperatures (T50, T24, T30) drive failure risk |
| **~2 ms** per prediction | ~30 ms including the SHAP explanation, on a laptop CPU |

**An honest lesson learned:** splitting the bearing data randomly gives **99.9 %** accuracy, because the model memorises
individual bearings. Splitting by bearing gives the real number: **45.6 %**. Every result above uses the honest split.

## How it works

1. **Signal processing:** RMS, kurtosis, FFT bands and envelope spectra at the bearing defect frequencies (BPFO / BPFI).
2. **Machine learning:** XGBoost, LightGBM and Random Forest for RUL and failure risk, Isolation Forest for anomalies, an LSTM for sequences.
3. **Explainable AI:** a SHAP explanation for every prediction.
4. **Application:** FastAPI backend + React / Plotly dashboard.

**Data:** NASA C-MAPSS (707 test engines) · NASA IMS bearings · Paderborn bearings (31 bearings).

**Stack:** Python · NumPy · Pandas · SciPy · scikit-learn · XGBoost · LightGBM · PyTorch · SHAP · FastAPI · React · Plotly

## Quick start

```powershell
uv venv .venv --python 3.12; uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.\.venv\Scripts\python.exe scripts/train_cmapss.py
.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8010    # → http://127.0.0.1:8010
```

## More

- [Results](docs/RESULTS.md): every metric, model comparison, limitations
- [Methods](docs/METHODS.md): features, models, leakage control
- [Setup](docs/SETUP.md): data download, training, dashboard, API
