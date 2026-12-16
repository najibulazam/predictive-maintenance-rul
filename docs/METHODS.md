# Methods

## Datasets

| Dataset | Content | Used for |
|---|---|---|
| NASA C-MAPSS | 21 sensors, run-to-failure turbofan simulations: 709 train / 707 test engines, 4 sub-datasets (1 or 6 flight conditions, 1 or 2 fault modes) | RUL regression, failure classification, anomaly detection |
| NASA IMS Bearings | 20 kHz vibration snapshots every 10 min, 3 run-to-failure tests, 4 failed bearings | Signal processing, anomaly detection, early-warning lead time |
| Paderborn KAt | 64 kHz vibration + 2 motor phase currents, 31 bearings, artificial and real damage | Fault-type classification |

## Signal processing (`src/pm/signal_features.py`)

- **Time domain:** RMS, standard deviation, peak-to-peak, kurtosis, skewness, crest / shape / impulse factor.
- **Frequency domain:** FFT band energies, spectral centroid, dominant frequency.
- **Envelope analysis:** band-pass filter → Hilbert envelope → FFT, read at the bearing defect frequencies
  (BPFO, BPFI, BSF, FTF) and their 2× harmonics.
  - IMS (Rexnord ZA-2115, 2000 rpm): BPFO 236.4 Hz, BPFI 296.9 Hz, BSF 280.4 Hz, FTF 14.8 Hz.
  - Paderborn (6203): BPFO 3.05×, BPFI 4.95×, BSF 1.99×, FTF 0.38× the shaft frequency.

## C-MAPSS features (`src/pm/cmapss.py`)

- The 3 operating settings are clustered (k-means) into 6 flight conditions, and every sensor is z-scored within its
  condition (statistics from training data only).
- Causal rolling features per engine, using only current and past cycles: mean (5/15/30), std, slope, skew, kurtosis,
  peak-to-peak, EWM, deviation from trend, and the **deviation from the engine's own early-life baseline**
  (expanding mean frozen after 20 cycles). Engines start with different initial wear, so this was the biggest single improvement.
- The RUL target is piece-wise linear, capped at 125 cycles. "Failure" = fails within 30 cycles.

## Models

| Model | Task |
|---|---|
| Random Forest, XGBoost, LightGBM | RUL regression, failure classification, fault diagnosis |
| Isolation Forest | Unsupervised anomaly detection, trained on healthy data only |
| LSTM (2 layers, 64 units, 30-cycle window) | Sequential RUL model |
| SHAP TreeExplainer | Global and per-prediction explanations |

## Leakage control

- **C-MAPSS:** `GroupKFold` by engine for CV; the official NASA test engines serve as the hold-out set.
  An assertion checks that no engine appears on both sides.
- **Paderborn:** `StratifiedGroupKFold` by bearing, plus a transfer test from artificial to real damage.
  A random-split run is reported for comparison only, to show the leakage.
- **IMS:** leave-one-test-out. Normalisation and thresholds use only each bearing's own start-up period, as when a new
  machine is commissioned. The baseline window is counted in snapshots, not hours, because test 1 has recording gaps of up to 148 h.
- Classification and anomaly thresholds are always picked on training or CV data, never on test data.

## Health score & recommendation

- Health score = 100 × (0.60 · RUL/125 + 0.25 · (1 − failure probability) + 0.15 · (1 − anomaly)).
- Recommendation levels:
  - **Critical:** failure probability above the alert threshold, or RUL ≤ 15.
  - **Warning:** RUL ≤ 40, or failure probability above half the threshold.
  - **Watch:** anomaly, or RUL ≤ 80.
  - **Healthy:** everything else.
  Each recommendation names the top SHAP sensors.

## References

- A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008.
- H. Qiu, J. Lee, J. Lin, G. Yu, "Wavelet filter-based weak signature detection method and its application on rolling element bearing prognostics", J. Sound and Vibration, 2006 (IMS data).
- C. Lessmeier et al., "Condition Monitoring of Bearing Damage in Electromechanical Drive Systems by Using Motor Current Signals of Electric Motors: A Benchmark Data Set for Data-Driven Classification", PHM Europe 2016.
- S. Lundberg, S.-I. Lee, "A Unified Approach to Interpreting Model Predictions" (SHAP), NeurIPS 2017.
