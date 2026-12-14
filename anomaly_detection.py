"""
Case study: Detecting abnormal equipment behavior
Alejandra Erazo Navas
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import HuberRegressor
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_score, recall_score, f1_score

SEED = 42
SPLIT = 1200          # rows before this index = train/calibration window
QUANTILE = 0.99       # threshold = 99th percentile of the train score (label-free)
ROLL = 72             # rolling window for the baseline: 72 rows x 10 min = 12 h
TEMP_SPAN = 18        # thermal inertia: temperature follows an EWMA of load (~3 h)

# ---------------------------------------------------------------- 
# Load and clean
# ---------------------------------------------------------------- 

df = pd.read_csv("equipment_sensor_data.csv", parse_dates=["timestamp"])
print("Rows:", len(df), "| missing values:", df[["load", "temperature", "vibration"]].isna().sum().to_dict())
# Few, isolated gaps -> forward-fill at most 3 rows (30 min). Only uses past values: no leakage.
for c in ["load", "temperature", "vibration"]:
    df[c] = df[c].ffill(limit=3)

y = df["is_anomaly"].values             
train = df.index < SPLIT
test = ~train

# ---------------------------------------------------------------- 
# Explore
# ---------------------------------------------------------------- 

print("\nLoad regimes (share of rows):")
regime = pd.cut(df["load"], [0, 0.45, 0.75, 1.01], labels=["low", "mid", "high"])
print(regime.value_counts(normalize=True).round(2).to_dict())
print("\nMean sensor value per regime (shows load shifts the baseline):")
print(df.groupby(regime, observed=True)[["temperature", "vibration"]].mean().round(2))

# Temperature lags load (thermal inertia). Choose the EWMA span that best explains temperature
# on the TRAIN window only (no labels involved).
spans = [1, 3, 6, 12, 18, 24, 36]
corr = {s: np.corrcoef(df["load"].ewm(span=s).mean()[train], df["temperature"][train])[0, 1] for s in spans}
print("\nCorr(temperature, EWMA(load, span)) on train:", {k: round(v, 3) for k, v in corr.items()})
df["load_ewm"] = df["load"].ewm(span=TEMP_SPAN).mean()   # EWMA is causal (past only)

# ---------------------------------------------------------------- 
# A. baseline: rolling robust z
# ---------------------------------------------------------------- 

def rolling_robust_z(s, w):
    past = s.shift(1).rolling(w, min_periods=w // 2)       # past values only
    med = past.median()
    mad = past.apply(lambda x: np.median(np.abs(x - np.median(x))), raw=True)
    return (s - med) / (1.4826 * mad + 1e-9)

zt = rolling_robust_z(df["temperature"], ROLL)
zv = rolling_robust_z(df["vibration"], ROLL)
df["score_baseline"] = np.maximum(zt.abs(), zv.abs())

# ---------------------------------------------------------------- 
# B. residual: load -> sensor
# Huber regression = linear fit that is robust to the few anomalies hidden in the train window.
# ----------------------------------------------------------------

Xv = df[["load"]].values
Xt = df[["load_ewm"]].values
ok = train & df[["load", "temperature", "vibration"]].notna().all(axis=1).values
m_vib = HuberRegressor().fit(Xv[ok], df.loc[ok, "vibration"])
m_tmp = HuberRegressor().fit(Xt[ok], df.loc[ok, "temperature"])
print(f"\nResidual model: vibration = {m_vib.intercept_:.2f} + {m_vib.coef_[0]:.2f}*load")
print(f"                temperature = {m_tmp.intercept_:.2f} + {m_tmp.coef_[0]:.2f}*EWMA(load)")

df["res_vib"] = df["vibration"] - m_vib.predict(np.nan_to_num(Xv))
df["res_tmp"] = df["temperature"] - m_tmp.predict(np.nan_to_num(Xt))
# robust scale of residuals from train only
def mad_scale(r): return 1.4826 * np.median(np.abs(r - np.median(r)))
s_v, s_t = mad_scale(df.loc[ok, "res_vib"]), mad_scale(df.loc[ok, "res_tmp"])
# only "hotter / shakier than expected" is a problem -> one-sided (positive) residuals
df["score_residual"] = np.maximum(df["res_vib"] / s_v, df["res_tmp"] / s_t).clip(lower=0)

# ---------------------------------------------------------------- 
# C. ML: Isolation Forest
# ---------------------------------------------------------------- 

feats = ["load", "temperature", "vibration"]
iso = IsolationForest(n_estimators=300, random_state=SEED).fit(df.loc[ok, feats])
df["score_iforest"] = -iso.score_samples(df[feats].fillna(df.loc[ok, feats].median()))

# ---------------------------------------------------------------- 
# Thresholds, alerts, events
# ---------------------------------------------------------------- 

def events(mask):
    """Group consecutive True rows into (start, end) events."""
    m = np.asarray(mask, dtype=bool)
    out, start = [], None
    for i, v in enumerate(m):
        if v and start is None: start = i
        if not v and start is not None: out.append((start, i - 1)); start = None
    if start is not None: out.append((start, len(m) - 1))
    return out

def to_alerts(flag, k=2, n=3, merge_gap=6):
    """Persistence: alert when >=k of the last n rows are flagged; merge alerts < merge_gap apart."""
    a = pd.Series(flag.astype(int)).rolling(n, min_periods=1).sum().values >= k
    ev = events(a)
    merged = []
    for s, e in ev:
        if merged and s - merged[-1][1] <= merge_gap: merged[-1] = (merged[-1][0], e)
        else: merged.append((s, e))
    out = np.zeros(len(flag), bool)
    for s, e in merged: out[s:e + 1] = True
    return out

true_events = [(s, e) for s, e in events(y == 1) if s >= SPLIT]
methods = {"A. Rolling robust z (baseline)": "score_baseline",
           "B. Load-residual model": "score_residual",
           "C. Isolation Forest": "score_iforest"}
rows, alerts = [], {}
n_test = test.sum()
for name, col in methods.items():
    score = df[col].fillna(0).values
    thr = np.quantile(score[train], QUANTILE)            # label-free calibration on train
    flag = score > thr
    alert = to_alerts(flag)
    alerts[name] = (thr, flag, alert)
    yt, at = y[test], alert[test]
    # event level, on the test window
    a_ev = [(s, e) for s, e in events(alert) if s >= SPLIT]
    hit, delays = 0, []
    for s, e in true_events:
        idx = np.where(alert[s:e + 1])[0]
        if len(idx): hit += 1; delays.append(int(idx[0]))
    false_ev = sum(1 for s, e in a_ev if y[s:e + 1].sum() == 0)
    rows.append({
        "method": name, "threshold": round(thr, 2),
        "precision": round(precision_score(yt, at, zero_division=0), 2),
        "recall": round(recall_score(yt, at), 2),
        "F1": round(f1_score(yt, at), 2),
        "events_detected": f"{hit}/{len(true_events)}",
        "false_alert_events": false_ev,
        "false_alert_rows_per_1000": round(1000 * ((at == 1) & (yt == 0)).sum() / n_test, 1),
        "median_delay_rows": float(np.median(delays)) if delays else None,
    })
res = pd.DataFrame(rows).set_index("method")
print(f"\n=== Test window (rows {SPLIT}-{len(df)-1}): {len(true_events)} true events, "
      f"{int(y[test].sum())} anomalous rows ===")
print(res.to_string())
res.to_csv("results_summary.csv")

# per-event view for the two main approaches
print("\nPer true event (delay in rows from event start to first alert; '-' = missed):")
for s, e in true_events:
    line = f"  rows {s}-{e} ({e-s+1} rows, load~{df.load[s:e+1].mean():.2f}):"
    for name in methods:
        idx = np.where(alerts[name][2][s:e + 1])[0]
        line += f"  {name.split('.')[0]}={'-' if not len(idx) else idx[0]}"
    print(line)

# ---------------------------------------------------------------- 5. error analysis (method B)
name = "B. Load-residual model"
thr, flag, alert = alerts[name]
cols = ["timestamp", "load", "temperature", "vibration", "res_tmp", "res_vib", "score_residual", "is_anomaly"]
print(f"\n--- Error analysis for {name} ---")
# (a) FALSE POSITIVES. Point level: single rows over the threshold on normal data.
fp_pts = [i for i in np.where(flag & (y == 0))[0] if i >= SPLIT]
fp_kept = [i for i in fp_pts if alert[i]]
print(f"Point-level false flags in test: {len(fp_pts)}  -> still in an alert after the "
      f"2-of-3 persistence rule: {len(fp_kept)}")
if fp_pts:
    i = fp_pts[0]
    print(f"Example false flag (row {i}): an isolated noisy point, suppressed by persistence" if not alert[i]
          else f"Example false flag (row {i}): kept as alert")
    print(df.loc[i - 2:i + 2, cols].round(2).to_string())
if fp_kept:
    i = fp_kept[0]
    print(f"\nFalse-alert rows that survive (row {i}): alert 'tail' right after a true event ends")
    print(df.loc[i - 3:i + 1, cols].round(2).to_string())

# (b) FALSE NEGATIVES: the start of the slow drift (event 1420-1559) is missed for ~27 rows.
drift = max(true_events, key=lambda x: x[1] - x[0])
s, e = drift
first = s + int(np.where(alert[s:e + 1])[0][0])
print(f"\nFalse negatives: drift event rows {s}-{e}, first alert at row {first} "
      f"({first - s} rows = {(first - s) * 10 / 60:.1f} h late). Early rows look like this:")
print(df.loc[s:first:6, cols].round(2).to_string())

# (c) Why the baseline fails: its largest TRAIN scores are a normal load change (high -> low
#     regime around row 800), which pushes the calibrated threshold so high that real anomalies
#     in the test window never cross it.
thr_a, _, alert_a = alerts["A. Rolling robust z (baseline)"]
top = df.loc[train].nlargest(4, "score_baseline")
print("\nBaseline: top-4 TRAIN scores (these set its threshold) - all normal rows right after a load drop:")
print(top.assign(load_median_prev_12h=df["load"].shift(1).rolling(ROLL).median().loc[top.index])[
      ["timestamp", "load", "load_median_prev_12h", "vibration", "score_baseline", "is_anomaly"]].round(2).to_string())
print(f"Baseline on the long drift event: alerted rows = {int(alert_a[s:e + 1].sum())} / {e - s + 1}")

# ---------------------------------------------------------------- 
# Plots
# ---------------------------------------------------------------- 

fig, ax = plt.subplots(4, 1, figsize=(14, 11), sharex=True)
t = df["timestamp"]
for i, c in enumerate(["load", "temperature", "vibration"]):
    ax[i].plot(t, df[c], lw=0.7, color="tab:blue")
    ax[i].set_ylabel(c)
for s, e in events(y == 1):
    for a in ax: a.axvspan(t[s], t[e], color="red", alpha=0.15, lw=0)
ax[2].plot(t, m_vib.predict(np.nan_to_num(Xv)), lw=0.7, color="tab:orange", label="expected given load")
ax[1].plot(t, m_tmp.predict(np.nan_to_num(Xt)), lw=0.7, color="tab:orange", label="expected given load")
ax[1].legend(loc="upper left"); ax[2].legend(loc="upper left")
ax[3].plot(t, df["score_residual"], lw=0.7, color="black", label="residual score (B)")
ax[3].axhline(alerts[name][0], color="tab:green", ls="--", label="threshold")
ax[3].set_ylabel("score"); ax[3].legend(loc="upper left")
for a in ax: a.axvline(t[SPLIT], color="grey", ls=":")
ax[0].set_title("Sensors (red = labelled anomaly, dotted line = train | test split)")
plt.tight_layout(); plt.savefig("plot_overview.png", dpi=130)

fig, ax = plt.subplots(len(methods), 1, figsize=(14, 7), sharex=True)
tt = t[test]
for a, (n, (thr, flag, alert)) in zip(ax, alerts.items()):
    a.fill_between(tt, 0, y[test], color="red", alpha=0.25, step="mid", label="true anomaly")
    a.fill_between(tt, 0, alert[test] * 0.6, color="tab:blue", alpha=0.6, step="mid", label="alert")
    a.set_yticks([]); a.set_ylabel(n.split(".")[0], rotation=0, labelpad=15)
ax[0].legend(loc="upper left"); ax[0].set_title("Test window: operator alerts vs ground truth")
plt.tight_layout(); plt.savefig("plot_alerts_test.png", dpi=130)

fig, ax = plt.subplots(figsize=(6, 4.5))
n0 = y == 0
ax.scatter(df.load[n0], df.vibration[n0], s=4, alpha=0.4, label="normal")
ax.scatter(df.load[~n0], df.vibration[~n0], s=8, color="red", label="anomaly")
ax.set_xlabel("load"); ax.set_ylabel("vibration"); ax.legend()
ax.set_title("Same vibration is normal at high load,\nabnormal at low load")
plt.tight_layout(); plt.savefig("plot_load_vs_vibration.png", dpi=130)
# threshold trade-off: event recall vs false alert events per 1,000 test rows
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for name, col in methods.items():
    score = df[col].fillna(0).values
    pts = []
    for q in [0.90, 0.95, 0.97, 0.98, 0.99, 0.995]:
        alert = to_alerts(score > np.quantile(score[train], q))
        a_ev = [(s, e) for s, e in events(alert) if s >= SPLIT]
        fa = sum(1 for s, e in a_ev if y[s:e + 1].sum() == 0) * 1000 / n_test
        rec = np.mean([alert[s:e + 1].any() for s, e in true_events])
        pts.append((fa, rec))
    pts = np.array(pts)
    ax.plot(pts[:, 0], pts[:, 1], "o-", label=name)
ax.set_xlabel("false alert events per 1,000 rows (test)")
ax.set_ylabel("share of true events detected (test)")
ax.set_title("Threshold trade-off (points = train quantile 90% ... 99.5%)")
ax.legend(fontsize=8); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig("plot_threshold_tradeoff.png", dpi=130)
print("\nSaved: results_summary.csv, plot_overview.png, plot_alerts_test.png, plot_load_vs_vibration.png, plot_threshold_tradeoff.png")
