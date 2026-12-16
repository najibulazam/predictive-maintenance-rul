# Results

All numbers come from `artifacts/*/metrics.json`. Every model is evaluated on machines it has **never seen**
(engine-wise and bearing-wise splits, see [METHODS.md](METHODS.md)).

## RUL regression (NASA C-MAPSS, all four sub-datasets in one model)

| Model | CV RMSE (engine-wise) | Test RMSE | Test MAE | NASA score ↓ | FD001 | FD002 | FD003 | FD004 |
|---|---|---|---|---|---|---|---|---|
| Random Forest | 10.38 | 21.36 | 13.97 | 8,139 | 12.31 | 23.31 | 12.60 | 24.66 |
| **XGBoost** | **9.24** | **20.46** | **13.06** | **7,094** | **11.31** | **22.53** | 11.64 | 23.61 |
| LightGBM (deployed) | 9.25 | 20.47 | 13.10 | 7,203 | 11.38 | 22.64 | **11.49** | **23.54** |
| LSTM (PyTorch) | 13.81* | 23.33 | 16.15 | 12,715 | 14.64 | 25.79 | 15.44 | 25.98 |

*Test* = last recorded cycle of each of the 707 official NASA test engines, compared with the official true RUL.
*LSTM: validation on held-out training engines. NASA score = asymmetric PHM08 penalty (late predictions cost more).

**Where is the error?** LightGBM, all 104,897 test cycles, by true remaining life:

| True RUL (cycles) | 0–30 | 31–60 | 61–125 | >125 |
|---|---|---|---|---|
| RMSE | **4.8** | **7.0** | 12.9 | 104.6 |
| MAE | **3.2** | **5.1** | 9.9 | 81.8 |

The target is capped at 125 cycles, because degradation is not visible early in life. The large error above
125 comes from that cap. Close to failure, where maintenance decisions are made, the error is 3–5 cycles.

**Effect of the engine's own-baseline feature** (LightGBM, engine-wise CV RMSE): 12.43 → 9.25, a **26 %** reduction.

## Failure within 30 cycles (C-MAPSS test engines, all cycles)

| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| Random Forest | 83.3 % | 83.8 % | 83.6 % | 0.998 |
| XGBoost | 90.2 % | 86.9 % | 88.5 % | 0.999 |
| **LightGBM** | 89.6 % | **89.3 %** | **89.4 %** | 0.999 |

The decision threshold is chosen on cross-validation, never on the test set.

## Anomaly detection (Isolation Forest, trained on healthy data only)

| Data | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| C-MAPSS (≤ 60 cycles to failure) | 61.7 % | 65.7 % | 63.6 % | 0.963 |
| IMS bearings (final 10 % of life) | 55.5 % | 58.2 % | 56.8 % | 0.952 |
| Paderborn (damaged vs healthy) | 75.9 % | 21.0 % | 32.9 % | 0.552 |

- **C-MAPSS:** with raw rolling features the detector reached ROC-AUC 0.878 and F1 10 %. Deviation from each engine's
  own early-life baseline lifted it to 0.963 and 64 %.
- **IMS:** a time-based baseline broke on test 1, which has recording gaps of up to 148 h. A snapshot-based baseline
  plus per-bearing commissioning calibration raised F1 from 40 % to 57 %.
- **Paderborn:** a healthy-only detector does **not** work here. The six healthy bearings differ too much from each other.

### IMS early warning

First alarm that lasts 10 consecutive snapshots (~100 min):

| Failed bearing | Failure mode | Alarm before end of test |
|---|---|---|
| Test 1 · Bearing 3 | inner race | 64 h |
| Test 1 · Bearing 4 | roller element | 119 h |
| Test 2 · Bearing 1 | outer race | 60 h |
| Test 3 · Bearing 3 | outer race | 41 h |

All 4 failures were caught ahead of time. No bearing raised an alarm in the first half of its life, except
Test 3 · Bearing 4, which was in alarm for 1.1 % of that time.

The envelope spectrum confirms the physics. For the outer-race failure (Test 2 · Bearing 1), the amplitude at the
outer-race defect frequency (BPFO, 236 Hz) jumps clearly, while BPFI and BSF barely move.

## Bearing fault diagnosis (Paderborn): why the split matters

| Split | Macro F1 |
|---|---|
| Random segment split (leaky): segments of one bearing on both sides | **99.9 %** |
| Bearing-wise split (honest): test bearings never seen | **45.6 %** |

The same model gets both numbers. With a random split it memorises *individual bearings*, not fault patterns.

| Task (LightGBM, bearing-wise) | Macro F1 | Accuracy | Bearing-level accuracy |
|---|---|---|---|
| 4 classes (healthy / outer / inner / outer+inner) | 45.6 % | 49.6 % | 54.8 % |
| 3 classes (without the mixed class) | 59.0 % | 57.6 % | 57.1 % |
| Healthy vs damaged | **82.1 %** | **89.5 %** | **90.3 %** |
| Train on artificial damage → test on real damage | 43.8 % | 42.7 % | – |

| Model (4 classes, bearing-wise) | Macro precision | Macro recall | Macro F1 |
|---|---|---|---|
| Random Forest | 40.3 % | 39.3 % | 39.7 % |
| XGBoost | 45.7 % | 43.9 % | 44.7 % |
| LightGBM | 46.4 % | 45.0 % | 45.6 % |

Sensor ablation: vibration alone 44.4 %, motor current alone 38.4 %, both 45.6 % macro F1.

## Explainability (SHAP)

- **Top drivers of failure risk** (C-MAPSS): Ps30 (HPC outlet static pressure), T50 (LPT outlet temperature),
  T24 (LPC outlet temperature), T30 (HPC outlet temperature). This matches the simulated HPC degradation.
- **Temperature vs pressure:** by sensor group, temperature contributes most (mean |SHAP| 2.5), followed by pressure (1.8),
  flow (1.7) and speed (1.4). All groups switch from "healthy" to "failing" at around 60 cycles of remaining life.
- **Operating condition:** predicted failure risk differs very little between the six flight conditions (2.5–3.1 %).
  In C-MAPSS, degradation does not depend on the condition.
- **Bearings:** IMS alarms are driven by RMS, peak-to-peak and FFT band energies. For the inner-race failure,
  kurtosis, impulse factor and the envelope at BPFI also rank high.
- **Paderborn:** SHAP gives vibration about 3× the weight of motor current.

## Inference latency (laptop CPU, single sample)

| Step | Median |
|---|---|
| LightGBM RUL prediction | 2.1 ms |
| LightGBM failure probability | 1.9 ms |
| Isolation Forest score | 21.7 ms |
| SHAP explanation (both models) | ~30 ms |
| `/api/predict`: raw sensor history → features → prediction | ~180 ms |

## Limitations

- C-MAPSS is simulated data, and its turbofans have no vibration sensor. Vibration evidence comes only from the bearing datasets.
- IMS has only four failed bearings, so its metrics rest on very few failures.
- Telling fault *types* apart on unseen Paderborn bearings is still hard with hand-crafted features (45.6 % macro F1).
  Detecting *whether* a bearing is damaged works much better (90 % bearing-level accuracy).
- The health score is a weighted mix of RUL, failure probability and anomaly score (60/25/15). It is a heuristic, not a calibrated probability.
