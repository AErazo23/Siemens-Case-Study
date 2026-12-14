# Case Study: Detecting Abnormal Equipment Behavior — Alejandra Erazo Navas

**Run:** `python anomaly_detection.py` (pandas, numpy, scikit-learn, matplotlib; seed = 42).
It prints all numbers (saved in `run_output.txt`) and writes the plots below.

## 1. What I noticed
- **Load drives everything.** Load switches between regimes (low ≈ 0.3, mid ≈ 0.65, high ≈ 0.9). Mean vibration goes from 1.85 (low) to 3.66 (high), so a vibration of 3.3 is normal at high load but abnormal at low load (`plot_load_vs_vibration.png`).
- **Temperature lags load (thermal inertia).** It correlates best with an exponential moving average of load over about 3 h (span 18 rows), while vibration reacts immediately. I chose this on the training window only, without using labels.
- **Three kinds of anomaly:** short spikes (3 rows) in vibration and temperature; a **slow 23 h degradation drift** (rows 1420–1559) where temperature and vibration rise above what the load explains; and a **vibration step at low load** (rows 1750–1799) that looks normal in absolute terms.
- **Data quality:** there are a few missing values (load 12, temperature 15, vibration 3), which I forward-filled for at most 30 min. Row 1050 is a single-point spike (temperature 80 °C with vibration dropping to 1.08) that is *not* labelled. It looks more like a sensor glitch than equipment behaviour.

## 2. Setup
- **Time split:** I fit and calibrate on rows 0–1199 and test on rows 1200–1999. There is no shuffling, and `is_anomaly` is used only for evaluation.
- **Threshold:** for every method it is the 99th percentile of that method's score on the training window, so it is set without labels. I started at 99.5%, but the training window hides a few unlabelled anomalies (about 0.75% of rows), so that percentile landed *on* an anomaly.
- **From points to alerts:** an alert fires when at least 2 of the last 3 rows are over the threshold, and alerts less than 1 h apart are merged into one event.

| Method | Idea |
|---|---|
| A. Baseline | Rolling robust z-score (median/MAD over the past 12 h) on raw temperature and vibration |
| B. Load-residual | Robust (Huber) regression: vibration ~ load, temperature ~ EWMA(load). The score is the one-sided residual in robust σ units |
| C. Isolation Forest | Fitted on [load, temperature, vibration] from the training window |

## 3. Results (test window: 4 true events, 196 anomalous rows)
| Method | Precision | Recall (rows) | F1 | Events detected | False alert events | False alert rows / 1,000 | Median delay |
|---|---|---|---|---|---|---|---|
| A. Rolling z | 0.00 | 0.00 | 0.00 | 0/4 | 0 | 0.0 | – |
| **B. Load-residual** | **0.98** | **0.85** | **0.91** | **4/4** | **0** | 5.0 | **1 row** |
| C. Isolation Forest | 0.98 | 0.48 | 0.65 | 3/4 | 0 | 2.5 | 2 rows |

`plot_threshold_tradeoff.png` shows the trade-off between events detected and false alerts as the threshold moves. B detects every event at every threshold tested. The baseline never gets above 50% of events.

## 4. Error analysis
- **Why the baseline fails:** its highest training scores are *normal* rows just after load dropped from 0.94 to 0.27 (rows around 800). A rolling z-score cannot tell a regime change from a fault, so the calibrated threshold (10.6) ends up far above real anomalies. Because the rolling window adapts, it also absorbs the slow drift: 0 of 140 drift rows are alerted.
- **False positive (B):** row 1939 crosses the threshold (2.56 vs 2.55) because of a single noisy vibration reading. The 2-of-3 persistence rule suppresses it, so no operator alert is raised. In this test window, the only false-alert rows left are short alert "tails" right after a true event ends.
- **False negative (B):** the first 27 rows (4.5 h) of the drift are missed. At the start of the degradation, temperature and vibration are still within normal noise for that load. The retrospective label marks the onset earlier than it can be seen in the data. Smoothing the residual (e.g. a rolling mean or CUSUM) would catch slow drifts earlier, at the cost of a slower reaction to spikes.

## 5. Trade-offs and next steps
- Model the **physics first** (normalise by load and thermal lag), then detect anomalies. Interpretability matters to operators: an alert can say "vibration is 1.4 mm/s above expected for this load".
- **Points vs. events:** the persistence rule cuts noise alerts but adds about 1 row (10 min) of delay. That is the main dial between false alarms and early warning.
- **Limitations:** the test window has only 4 events, so the numbers are indicative. The model is a linear fit for a single asset, and the training window contains unlabelled anomalies.
- **Next steps:** use a CUSUM/EWMA on residuals for drifts, recalibrate periodically on recent normal data, get operator feedback on each alert, and model each sensor separately so the alert explains itself.
