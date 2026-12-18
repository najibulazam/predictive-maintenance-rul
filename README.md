# Predictive Maintenance & Remaining Useful Life (RUL) Prediction

**The problem:** factories maintain motors, bearings and turbines on a fixed schedule. Healthy parts get serviced too early,
while failing ones break down before their next check.

**The solution:** an AI system that reads sensor data and reports, for every machine, **how healthy it is, how long it will
keep running, whether it will fail soon, and why**. All of it appears on one dashboard with a maintenance recommendation.

![Engine health and RUL](snaps/engine-health-%26-RUL.png)

## Impact

Every number is measured on machines the models have **never seen**.

| | Result |
| --- | --- |
| **89 %** of imminent failures caught | failures within the next 30 cycles: 89.3 % recall at **90 %** precision (F1 89.4 %) |
| **~3 cycles** average error near failure | RUL prediction, MAE 3.2 cycles when < 30 cycles are left; 26 % lower error than the baseline features |
| **4 / 4** bearing failures warned **41–119 h** in advance | from raw 20 kHz vibration; no false alarms in the first half of life on 11 of 12 bearings |
| **90 %** of unseen bearings correctly flagged | healthy vs damaged, from vibration + motor current |
| **Why**, not just what | SHAP: HPC pressure (Ps30) and turbine temperatures (T50, T24, T30) drive failure risk |
| **~2 ms** per prediction | ~30 ms including the SHAP explanation, on a laptop CPU |

**An honest lesson learned:** splitting the bearing data randomly gives **99.9 %** accuracy, because the model memorises
individual bearings. Splitting by bearing gives the real number: **45.6 %**. Every result above uses the honest split.

## Methods

- **Leakage control:** engines and bearings are split by unit, never by random row. C-MAPSS uses 5-fold GroupKFold by
  engine plus the official NASA test engines as hold-out; IMS uses leave-one-test-out; Paderborn uses folds grouped by bearing.
- **C-MAPSS features:** operating conditions found with KMeans (6 clusters) and normalized per condition; causal rolling
  mean / std / slope / skewness / kurtosis / peak-to-peak; each engine's deviation from its own early-life baseline.
  RUL is capped at 125 cycles.
- **Vibration features (IMS, Paderborn):** RMS, kurtosis, crest factor, FFT band energies, and envelope spectra at the
  bearing defect frequencies (BPFO, BPFI, BSF, FTF).
- **Models:** LightGBM, XGBoost and Random Forest for RUL and 30-cycle failure risk; Isolation Forest for anomalies;
  a 2-layer LSTM as a sequence baseline.
- **Explainability:** SHAP TreeExplainer on every prediction, both per engine and over the whole fleet.

Details: [docs/METHODS.md](docs/METHODS.md)

## Results

| Task | Best model | Result on unseen data |
| --- | --- | --- |
| RUL, C-MAPSS (last cycle, 707 engines) | LightGBM / XGBoost | RMSE 20.5, MAE 13.1 cycles |
| RUL, < 30 cycles left | LightGBM | RMSE 4.8, MAE 3.2 cycles |
| Failure within 30 cycles | LightGBM | P 0.90, R 0.89, F1 0.89, AUC 0.999 |
| Anomaly detection, C-MAPSS | Isolation Forest | AUC 0.963, F1 0.64 |
| Bearing degradation, IMS | Isolation Forest | AUC 0.952, F1 0.57, warning 41–119 h ahead |
| Healthy vs damaged, Paderborn | LightGBM | F1 0.82, bearing-level accuracy 90 % |
| Fault type (3 classes), Paderborn | LightGBM | F1 0.59 |

Random Forest (RMSE 21.4) and the LSTM (RMSE 23.3) came in behind the boosted trees. The results per subset (FD001–FD004),
the limitations and the full model comparison are in [docs/RESULTS.md](docs/RESULTS.md).

![Model performance and SHAP](snaps/model-performance-%26-XAI.png)

![Bearing monitoring](snaps/bearing-monitoring.png)

## Stack

Python · NumPy · Pandas · SciPy · scikit-learn · XGBoost · LightGBM · PyTorch · SHAP · FastAPI · React · Plotly

## Quick start

```powershell
uv venv .venv --python 3.12; uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.\.venv\Scripts\python.exe scripts/train_cmapss.py
.\.venv\Scripts\python.exe -m uvicorn api.main:app --port 8010    # → http://127.0.0.1:8010
```

Data download, training of every model, frontend build and the API: [docs/SETUP.md](docs/SETUP.md)

## References

1. NASA Ames Prognostics Center of Excellence. *PCoE Turbofan Engine Degradation Simulation (C-MAPSS)*. Zenodo.
   <https://zenodo.org/records/15346912>
2. NASA. *IMS Bearings*. data.nasa.gov. <https://data.nasa.gov/dataset/ims-bearings>
3. van den Hoogen, J. *Paderborn Bearing Dataset*. Zenodo, 2025. <https://zenodo.org/records/15845309>
