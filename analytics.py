"""
analytics.py - environmental monitoring pipeline: cleaning, SQL analytics, anomaly detection, drought & wildfire indices,
flood early-warning ML, and streaming-vs-batch alert simulation.  (pandas/SQLite/scikit-learn execution; the distributed
PySpark equivalent is spark_analytics.py and uses the same sql/queries.sql.)
"""
import os, re, json, time, sqlite3
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (roc_auc_score, average_precision_score, precision_recall_curve, roc_curve,
                             precision_score, recall_score, f1_score, confusion_matrix, fbeta_score)
from sklearn.inspection import permutation_importance

D, O, S = "data", "outputs", "../5_System_Screenshots"
HZ = int(os.environ.get("HORIZON_H", 12))   # early-warning horizon in hours
os.makedirs(O, exist_ok=True); os.makedirs(S, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
C = ["#1f4e79", "#e07b00", "#2a9d8f", "#c1121f", "#6a4c93", "#8d99ae"]
log = []; t0 = time.time()
def say(*a):
    s = " ".join(str(x) for x in a); print(s); log.append(s)
def save(fig, name): fig.tight_layout(); fig.savefig(f"{S}/{name}", bbox_inches="tight"); plt.close(fig)

# ============================================================ 1. load + data quality
st = pd.read_csv(f"{D}/stations.csv"); rd = pd.read_csv(f"{D}/readings.csv", parse_dates=["timestamp"])
nd = pd.read_csv(f"{D}/ndvi_weekly.csv", parse_dates=["week"]); faults = pd.read_csv(f"{D}/injected_faults.csv", parse_dates=["timestamp"])
rd = rd.sort_values(["station_id", "timestamp"]).reset_index(drop=True)
say("=== DATA QUALITY REPORT (raw) ===")
say(f"stations: {len(st)}  hourly records: {len(rd):,}  period: {rd.timestamp.min()} -> {rd.timestamp.max()}")
miss = rd.isna().mean().mul(100).round(2); say("missing % per column:\n" + miss[miss > 0].to_string())
say(f"rainfall error codes (-999): {(rd.rainfall_mm < 0).sum():,}")

# ---- anomaly / fault detection on the raw river-level stream
rd["rain_clean"] = rd.rainfall_mm.where(rd.rainfall_mm >= 0)
g = rd.groupby("station_id").river_level_m
med = g.transform(lambda s: s.rolling(5, center=True, min_periods=3).median())
rd["spike_flag"] = (rd.river_level_m - med).abs() > 2.0
runid = (rd.river_level_m.diff() != 0).cumsum()
runlen = rd.groupby(runid).river_level_m.transform("size")
rd["stuck_flag"] = (runlen >= 12) & rd.river_level_m.notna()
rd["err_flag"] = rd.rainfall_mm < 0
key = lambda df: set(zip(df.station_id, df.timestamp))
ev = {}
for ft, col in [("spike", "spike_flag"), ("stuck", "stuck_flag"), ("error_code", "err_flag")]:
    truth = key(faults[faults.fault_type == ft]); pred = key(rd[rd[col]])
    tp = len(truth & pred); p = tp / max(len(pred), 1); r = tp / max(len(truth), 1)
    ev[ft] = dict(injected=len(truth), detected=len(pred), true_pos=tp, precision=round(p, 3), recall=round(r, 3), f1=round(2*p*r/max(p+r, 1e-9), 3))
evd = pd.DataFrame(ev).T; evd.to_csv(f"{O}/fault_detection_eval.csv")
say("\n=== SENSOR-FAULT DETECTION vs injected ground truth ===\n" + evd.to_string())

# ---- cleaning
bad = rd.spike_flag | rd.stuck_flag
rd.loc[bad, "river_level_m"] = np.nan
for c in ["river_level_m", "temp_c", "humidity_pct", "wind_ms", "soil_moisture_pct"]:
    rd[c] = rd.groupby("station_id")[c].transform(lambda s: s.interpolate(limit=12, limit_direction="both"))
rd["rainfall_mm"] = rd.rain_clean.fillna(0)
rd = rd.dropna(subset=["river_level_m", "temp_c", "humidity_pct", "soil_moisture_pct"])
say(f"\nafter cleaning: {len(rd):,} records ({len(rd)/ (len(st)*17544)*100:.2f}% of the complete hourly grid retained)")
rd = rd.merge(st[["station_id", "region", "flood_stage_m", "elevation_m", "slope_deg", "lat", "lon"]], on="station_id")
rd["date"] = rd.timestamp.dt.strftime("%Y-%m-%d"); rd["month"] = rd.timestamp.dt.strftime("%Y-%m"); rd["ts"] = rd.timestamp.dt.strftime("%Y-%m-%d %H:%M")

# ============================================================ 2. SQL analytics
con = sqlite3.connect(":memory:")
cols = ["station_id", "region", "ts", "date", "month", "rainfall_mm", "temp_c", "humidity_pct", "soil_moisture_pct", "river_level_m", "flood_stage_m"]
rd[cols].to_sql("rd", con, index=False)
daily = rd.groupby(["station_id", "region", "date"]).rainfall_mm.sum().reset_index().rename(columns={"rainfall_mm": "rain_mm"}); daily.to_sql("daily", con, index=False)
sql = open("sql/queries.sql").read(); res = {}
for m in re.finditer(r"-- (Q_\w+)[^\n]*\n(.*?;)", sql, re.S):
    res[m.group(1)] = pd.read_sql(m.group(2).strip(), con); res[m.group(1)].to_csv(f"{O}/{m.group(1)}.csv", index=False)
    say(f"\n=== SQL {m.group(1)} ===\n" + res[m.group(1)].head(8).to_string(index=False))

# ============================================================ 3. wide matrices (hour x station)
def wide(col): return rd.pivot(index="timestamp", columns="station_id", values=col).sort_index()
R, L, SM, T, HU = (wide(c) for c in ["rainfall_mm", "river_level_m", "soil_moisture_pct", "temp_c", "humidity_pct"])
R = R.fillna(0); L = L.interpolate(limit=12).ffill().bfill(); SM = SM.ffill().bfill(); T = T.ffill().bfill(); HU = HU.ffill().bfill()
stage = st.set_index("station_id").flood_stage_m.reindex(L.columns)

# ============================================================ 4. drought (dry spells + NDVI) and wildfire (Nesterov index)
dayR = R.resample("D").sum()
def max_dry_run(col):
    dry = (col < 1.0).astype(int); run = dry.groupby((dry == 0).cumsum()).cumsum(); return run
dry_run = dayR.apply(max_dry_run)
reg_of = st.set_index("station_id").region
dr = dry_run.T.groupby(reg_of).mean().T; dr_m = dr.resample("MS").max()
droughts = (dry_run >= 21).sum().sum()
say(f"\n=== DROUGHT INDICATOR (consecutive days < 1 mm) ===\nstation-days in 'meteorological drought' (>=21 dry days): {int(droughts):,}")
say("longest mean dry-run by region (days):\n" + dr.max().round(1).to_string())
ndv = nd.merge(st[["station_id", "region"]]); ndv["month"] = ndv.week.dt.to_period("M")
ndvi_m = ndv.groupby(["month"]).ndvi.mean()
say(f"NDVI: lowest month {ndvi_m.idxmin()} = {ndvi_m.min():.3f}; highest {ndvi_m.idxmax()} = {ndvi_m.max():.3f}")
# Nesterov index: G = sum over days with rain < 3 mm of Tmax*(Tmax - dewpoint) ; reset to 0 when rain >= 3 mm
tmax = T.resample("D").max(); rh14 = HU[HU.index.hour == 14]; rh14.index = rh14.index.normalize(); rh14 = rh14.reindex(tmax.index).ffill()
dew = tmax - (100 - rh14) / 5.0
inc = (tmax * (tmax - dew)).clip(lower=0)
nest = pd.DataFrame(0.0, index=tmax.index, columns=tmax.columns); cur = np.zeros(tmax.shape[1])
for i in range(len(tmax)):
    cur = np.where(dayR.iloc[i].values >= 3.0, 0, cur + inc.iloc[i].values); nest.iloc[i] = cur
cls = pd.cut(nest.stack(), [-1, 300, 500, 1000, 4000, 1e9], labels=["Low", "Moderate", "High", "Very high", "Extreme"])
say("\n=== WILDFIRE DANGER (Nesterov index) - station-days per class ===\n" + cls.value_counts().sort_index().to_string())
nest_reg = nest.T.groupby(reg_of).mean().T.resample("MS").mean()

# ============================================================ 5. flood early-warning dataset
feat = {}
for h in (1, 3, 6, 24, 72): feat[f"rain_{h}h"] = R.rolling(h, min_periods=1).sum()
feat["soil"] = SM; feat["level"] = L; feat["level_d3"] = L - L.shift(3); feat["level_d6"] = L - L.shift(6)
feat["margin_to_stage"] = stage.values[None, :] - L; feat["temp"] = T; feat["humidity"] = HU
fut_max = L[::-1].rolling(HZ, min_periods=HZ).max()[::-1].shift(-1)
y_wide = ((fut_max > stage.values[None, :]) & (L <= stage.values[None, :])).astype(float).where(fut_max.notna())
X = pd.concat({k: v.stack() for k, v in feat.items()}, axis=1); X["y"] = y_wide.stack()
X = X.dropna().reset_index(); X.columns = ["timestamp", "station_id"] + list(X.columns[2:])
X = X.merge(st[["station_id", "region", "elevation_m", "slope_deg"]], on="station_id")
X["region_code"] = X.region.astype("category").cat.codes; X["hour"] = X.timestamp.dt.hour; X["month_n"] = X.timestamp.dt.month
X = X[X.timestamp.dt.hour % 3 == 0].reset_index(drop=True)
F = [c for c in X.columns if c not in ("timestamp", "station_id", "y", "region")]
tr = X[X.timestamp < "2025-04-01"]; va = X[(X.timestamp >= "2025-04-01") & (X.timestamp < "2025-07-01")]; te = X[X.timestamp >= "2025-07-01"]
say(f"\n=== FLOOD EARLY-WARNING DATASET (target: flood-stage exceedance within next {HZ} h, from a non-flooded state) ===")
say(f"samples: train {len(tr):,} | validation {len(va):,} | test {len(te):,};  positives: {int(tr.y.sum())} / {int(va.y.sum())} / {int(te.y.sum())}  "
    f"({te.y.mean()*100:.2f}% of test)\nfeatures ({len(F)}): {F}")
models = {
 "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, class_weight="balanced")),
 "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=12, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=2, random_state=1),
 "Gradient Boosting (HistGB)": HistGradientBoostingClassifier(max_depth=6, learning_rate=0.06, max_iter=250, class_weight="balanced", random_state=1),
}
rows = []; probs = {}; thr = {}
for n, m in models.items():
    m.fit(tr[F], tr.y); pv = m.predict_proba(va[F])[:, 1]; pt = m.predict_proba(te[F])[:, 1]; probs[n] = pt
    pr, rc, th = precision_recall_curve(va.y, pv); f2 = (5 * pr * rc) / np.maximum(4 * pr + rc, 1e-9); k = np.nanargmax(f2[:-1]); thr[n] = th[k]
    yhat = pt >= thr[n]
    rows.append(dict(model=n, ROC_AUC=roc_auc_score(te.y, pt), PR_AUC=average_precision_score(te.y, pt), threshold=thr[n],
                     precision=precision_score(te.y, yhat), recall=recall_score(te.y, yhat), F1=f1_score(te.y, yhat), F2=fbeta_score(te.y, yhat, beta=2)))
# rule-based baseline = what an operator would do with simple gauges
rule = ((te.rain_24h >= 40) | (te.margin_to_stage <= 0.35)).astype(int)
rows.append(dict(model="Rule baseline (rain24h>=40mm or margin<=0.35m)", ROC_AUC=np.nan, PR_AUC=np.nan, threshold=np.nan,
                 precision=precision_score(te.y, rule), recall=recall_score(te.y, rule), F1=f1_score(te.y, rule), F2=fbeta_score(te.y, rule, beta=2)))
met = pd.DataFrame(rows).set_index("model").round(3); met.to_csv(f"{O}/flood_model_metrics.csv")
say("\n=== TEST-SET METRICS (chronological split, threshold tuned on validation by F2) ===\n" + met.to_string())
best = met.drop(index=met.index[-1]).PR_AUC.idxmax(); bm = models[best]; pbest = probs[best]; thb = thr[best]
cm = confusion_matrix(te.y, pbest >= thb); say(f"\nbest model: {best}; confusion matrix [[TN FP],[FN TP]] = {cm.tolist()}")
sub = te.sample(min(20000, len(te)), random_state=1)
pi = permutation_importance(bm, sub[F], sub.y, scoring="average_precision", n_repeats=4, random_state=1, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=F).sort_values(ascending=False); imp.to_csv(f"{O}/permutation_importance.csv")
say("\n=== EXPLAINABILITY - permutation importance (drop in PR-AUC) ===\n" + imp.head(8).round(4).to_string())

# ============================================================ 6. streaming vs batch alerting simulation (test period, hourly)
tst = L.index >= "2025-07-01"
Lt, Rt = L[tst], R[tst]
onset = {}
for s in L.columns:
    f = (L[s] > stage[s]).values; idx = np.nonzero(f & ~np.r_[False, f[:-1]])[0]; ts = L.index[idx]
    ev_ = []; last = None
    for t in ts:
        if t >= pd.Timestamp("2025-07-01") and (last is None or (t - last) > pd.Timedelta(hours=24)): ev_.append(t)
        last = t
    onset[s] = ev_
n_events = sum(len(v) for v in onset.values())
Xall = X.copy()
def alarm_times(mask_df):  # dict station -> sorted alarm timestamps
    return {s: g.timestamp.values for s, g in mask_df.groupby("station_id")}
# ML alarms on the 3-hourly grid; "streaming" = every grid step, "daily batch" = only the 00:00 run
te2 = te.assign(p=pbest); ml_alarm = te2[te2.p >= thb]; ml_batch = ml_alarm[ml_alarm.timestamp.dt.hour == 0]
rule_alarm = te2[(te2.rain_24h >= 40) | (te2.margin_to_stage <= 0.35)]
def lead(alarms, label):
    A = alarm_times(alarms); leads = []; det = 0
    for s, evs in onset.items():
        for e in evs:
            a = A.get(s, np.array([], dtype="datetime64[ns]")); a = a[(a >= np.datetime64(e - pd.Timedelta(hours=HZ))) & (a < np.datetime64(e))]
            if len(a): det += 1; leads.append((e - pd.Timestamp(a.min())).total_seconds() / 3600)
    fa = len(alarms.drop_duplicates(["station_id", alarms.timestamp.dt.date.name if False else "timestamp"]))
    return dict(system=label, events=n_events, detected=det, detection_rate=round(det / max(n_events, 1), 3), mean_lead_h=round(np.mean(leads), 1) if leads else np.nan,
                median_lead_h=round(float(np.median(leads)), 1) if leads else np.nan, alarms_raised=len(alarms)), leads
rows, leads_d = [], {}
r_, l_ = lead(ml_alarm, "ML - streaming (every 3 h step)"); rows.append(r_); leads_d[r_["system"]] = l_
ph_res = []; pooled = []
for ph in range(0, 24, 3):                      # daily batch job could run at any of 8 times: average over all (no cherry-picking)
    r2, l2 = lead(ml_alarm[ml_alarm.timestamp.dt.hour == ph], "b"); ph_res.append(r2); pooled += l2
rb = dict(system="ML - daily batch (mean of 8 possible run times)", events=n_events, detected=round(np.mean([p["detected"] for p in ph_res]), 1),
          detection_rate=round(np.mean([p["detection_rate"] for p in ph_res]), 3), mean_lead_h=round(np.mean(pooled), 1) if pooled else np.nan,
          median_lead_h=round(float(np.median(pooled)), 1) if pooled else np.nan, alarms_raised=round(np.mean([p["alarms_raised"] for p in ph_res])))
rows.append(rb); leads_d[rb["system"]] = pooled
r_, l_ = lead(rule_alarm, "Rule baseline"); rows.append(r_); leads_d["Rule baseline"] = l_
ew = pd.DataFrame(rows).set_index("system"); ew.to_csv(f"{O}/early_warning_eval.csv")
say(f"\n=== EARLY-WARNING SIMULATION (Jul-Dec 2025, {n_events} flood-onset events at {sum(1 for v in onset.values() if v)} stations) ===\n" + ew.to_string())

# ============================================================ 7. figures
mr = res["Q_monthly_rain_region"].pivot(index="month", columns="region", values="rain_mm_per_station")
fig, ax = plt.subplots(figsize=(8, 3.8))
for i, c in enumerate(mr.columns): ax.plot(mr.index, mr[c], marker="o", ms=3, color=C[i % 6], label=c)
ax.set_title("Monthly rainfall by region (mm per station) - two rainy seasons and the 2024 dry spell"); ax.tick_params(axis="x", rotation=60); ax.legend(fontsize=7, ncol=3)
save(fig, "fig01_monthly_rainfall.png")

ev_station = max(onset, key=lambda s: len(onset[s])); e0 = onset[ev_station][0] if onset[ev_station] else pd.Timestamp("2025-10-20")
w0, w1 = e0 - pd.Timedelta(days=4), e0 + pd.Timedelta(days=3)
fig, ax = plt.subplots(2, 1, figsize=(8, 4.6), sharex=True, gridspec_kw={"height_ratios": [1, 2]})
ax[0].bar(R.index[(R.index >= w0) & (R.index <= w1)], R.loc[w0:w1, ev_station], width=0.04, color=C[0]); ax[0].set_ylabel("rain mm/h")
ax[1].plot(L.loc[w0:w1].index, L.loc[w0:w1, ev_station], color=C[0]); ax[1].axhline(stage[ev_station], color=C[3], ls="--", label="flood stage")
al = ml_alarm[(ml_alarm.station_id == ev_station) & (ml_alarm.timestamp >= w0) & (ml_alarm.timestamp <= w1)]
ax[1].scatter(al.timestamp, L.loc[al.timestamp, ev_station], color=C[1], s=18, zorder=5, label="ML early-warning alarm"); ax[1].axvline(e0, color=C[3], alpha=.3)
ax[1].set_ylabel("river level (m)"); ax[1].legend(fontsize=7); ax[0].set_title(f"Flood event at {ev_station}: rainfall, river response and early-warning alarms")
save(fig, "fig02_flood_event_alarms.png")

fig, ax = plt.subplots(figsize=(6.2, 3.4)); x = np.arange(3); w = .27
ax.bar(x - w, evd.precision, w, color=C[0], label="precision"); ax.bar(x, evd.recall, w, color=C[1], label="recall"); ax.bar(x + w, evd.f1, w, color=C[2], label="F1")
ax.set_xticks(x); ax.set_xticklabels(evd.index); ax.set_ylim(0, 1.1); ax.legend(fontsize=7, ncol=3); ax.set_title("Sensor-fault detection vs injected ground truth")
save(fig, "fig03_fault_detection.png")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8))
for i, (n, p) in enumerate(probs.items()):
    fp, tp_, _ = roc_curve(te.y, p); ax[0].plot(fp, tp_, color=C[i], label=f"{n} (AUC {met.loc[n,'ROC_AUC']:.3f})")
    pr, rc, _ = precision_recall_curve(te.y, p); ax[1].plot(rc, pr, color=C[i], label=f"{n} (AP {met.loc[n,'PR_AUC']:.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=.8); ax[0].set_xlabel("false-positive rate"); ax[0].set_ylabel("recall"); ax[0].set_title("ROC (test)"); ax[0].legend(fontsize=6.5)
ax[1].axhline(te.y.mean(), color="k", ls=":", lw=.8); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision-Recall (test)"); ax[1].legend(fontsize=6.5)
save(fig, "fig04_roc_pr.png")

fig, ax = plt.subplots(figsize=(3.8, 3.4)); ax.imshow(cm, cmap="Blues")
for i in range(2):
    for j in range(2): ax.text(j, i, f"{cm[i,j]:,}", ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=11)
ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["no flood", f"flood <{HZ}h"]); ax.set_yticklabels(["no flood", f"flood <{HZ}h"]); ax.set_xlabel("predicted"); ax.set_ylabel("actual")
ax.set_title(f"Confusion matrix - {best}", fontsize=8); save(fig, "fig05_confusion_matrix.png")

fig, ax = plt.subplots(figsize=(6.4, 3.8)); ii = imp.head(10)[::-1]; ax.barh(ii.index, ii.values, color=C[4]); ax.set_title("Explainability: permutation importance (drop in PR-AUC)")
save(fig, "fig06_feature_importance.png")

fig, ax = plt.subplots(figsize=(6.4, 3.6)); bins = np.arange(0, HZ + 2, 1 if HZ <= 8 else 3)
for i, (lab, l_) in enumerate(leads_d.items()):
    if l_: ax.hist(l_, bins=bins, alpha=.55, color=C[i], label=f"{lab} (median {np.median(l_):.0f} h)")
ax.set_xlabel("warning lead time before flood onset (hours)"); ax.set_ylabel("events"); ax.legend(fontsize=6.5); ax.set_title("Streaming vs batch: warning lead time")
save(fig, "fig07_lead_time.png")

fig, ax = plt.subplots(figsize=(8, 3.2)); im = ax.imshow(dr_m.T.values, aspect="auto", cmap="YlOrRd")
ax.set_yticks(range(len(dr_m.columns))); ax.set_yticklabels(dr_m.columns); ax.set_xticks(range(0, len(dr_m), 2)); ax.set_xticklabels([d.strftime("%Y-%m") for d in dr_m.index[::2]], rotation=60)
plt.colorbar(im, ax=ax, label="max consecutive dry days (regional mean)"); ax.set_title("Drought monitor - dry-spell length by region and month")
save(fig, "fig08_drought_heatmap.png")

fig, ax = plt.subplots(figsize=(8, 3.4))
for i, c in enumerate(nest_reg.columns): ax.plot(nest_reg.index, nest_reg[c], color=C[i % 6], label=c)
for v, lab in [(300, "moderate"), (1000, "high")]: ax.axhline(v, color="grey", ls=":", lw=.8); ax.text(nest_reg.index[0], v, lab, fontsize=7, va="bottom")
ax.set_ylabel("Nesterov index"); ax.set_title("Wildfire danger (Nesterov index, monthly mean by region)"); ax.legend(fontsize=6.5, ncol=3)
save(fig, "fig09_wildfire_danger.png")

fh = (L > stage.values[None, :]).mean().mul(100).rename("pct")
sm_ = st.set_index("station_id").join(fh)
fig, ax = plt.subplots(figsize=(5.6, 4.4)); sc = ax.scatter(sm_.lon, sm_.lat, c=sm_.pct, s=60 + 25 * sm_.pct, cmap="Reds", edgecolor="k", lw=.5)
plt.colorbar(sc, label="% hours above flood stage"); ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.set_title("Station map - flood exposure"); save(fig, "fig10_station_map.png")

# ---- dashboard
fig, axs = plt.subplots(2, 3, figsize=(15, 7.6))
for i, c in enumerate(mr.columns): axs[0, 0].plot(range(len(mr)), mr[c], color=C[i % 6], label=c)
axs[0, 0].set_title("Monthly rainfall by region (mm)"); axs[0, 0].legend(fontsize=6)
axs[0, 1].plot(L.loc[w0:w1].index, L.loc[w0:w1, ev_station], color=C[0]); axs[0, 1].axhline(stage[ev_station], color=C[3], ls="--"); axs[0, 1].scatter(al.timestamp, L.loc[al.timestamp, ev_station], color=C[1], s=14)
axs[0, 1].set_title(f"River level + alarms ({ev_station})"); axs[0, 1].tick_params(axis="x", rotation=30)
sc = axs[0, 2].scatter(sm_.lon, sm_.lat, c=sm_.pct, s=60 + 25 * sm_.pct, cmap="Reds", edgecolor="k", lw=.5); axs[0, 2].set_title("Flood exposure map")
for i, (n, p) in enumerate(probs.items()): pr, rc, _ = precision_recall_curve(te.y, p); axs[1, 0].plot(rc, pr, color=C[i], label=n)
axs[1, 0].legend(fontsize=6); axs[1, 0].set_title("Precision-recall (test)")
axs[1, 1].barh(imp.head(8).index[::-1], imp.head(8).values[::-1], color=C[4]); axs[1, 1].set_title("Explainability (permutation)")
axs[1, 2].imshow(dr_m.T.values, aspect="auto", cmap="YlOrRd"); axs[1, 2].set_yticks(range(5)); axs[1, 2].set_yticklabels(dr_m.columns, fontsize=6); axs[1, 2].set_title("Drought: dry-spell days")
fig.suptitle(f"Environmental Monitoring & Disaster Early-Warning Dashboard  |  {len(st)} stations  |  {len(rd):,} clean hourly records  |  best model: {best}", fontweight="bold")
fig.tight_layout(); fig.savefig(f"{S}/01_dashboard_overview.png", bbox_inches="tight"); plt.close(fig)

say(f"\nPipeline finished in {time.time()-t0:.1f}s")
open(f"{O}/run_log.txt", "w").write("\n".join(log))
json.dump({"records": int(len(rd)), "best": best, "pr_auc": float(met.loc[best, "PR_AUC"]), "roc_auc": float(met.loc[best, "ROC_AUC"]),
           "recall": float(met.loc[best, "recall"]), "precision": float(met.loc[best, "precision"]), "events": int(n_events),
           "median_lead_stream": float(ew.iloc[0].median_lead_h), "median_lead_batch": float(ew.iloc[1].median_lead_h),
           "det_stream": float(ew.iloc[0].detection_rate), "det_batch": float(ew.iloc[1].detection_rate), "det_rule": float(ew.iloc[2].detection_rate)}, open(f"{O}/summary.json", "w"), indent=1)
