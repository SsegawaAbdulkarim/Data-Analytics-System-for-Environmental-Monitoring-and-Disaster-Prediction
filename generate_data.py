"""
generate_data.py - Synthetic environmental monitoring data for a river basin (fully anonymised, no real station data).

Outputs (folder data/):
  stations.csv        geographical database: station_id, region, lat, lon, elevation, slope, land_cover, flood_stage_m
  readings.csv        hourly IoT / weather-station / river-gauge readings (2 years, 30 stations = 525,600 rows)
  ndvi_weekly.csv     satellite-derived vegetation index (NDVI) per station per week (stands in for satellite imagery products)
  injected_faults.csv ground truth of sensor faults that were injected (used ONLY to evaluate anomaly detection)

Realism features: bimodal East-African rainy seasons, spatially correlated storms, rainfall->soil moisture->river level
response with lag, diurnal temperature, a dry spell (drought), plus sensor faults (spikes, stuck values, error codes, gaps).
"""
import numpy as np, pandas as pd, os, argparse
rng = np.random.default_rng(7200)
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="data"); a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)

hours = pd.date_range("2024-01-01", "2025-12-31 23:00", freq="h"); H = len(hours); days = pd.date_range("2024-01-01", "2025-12-31"); D = len(days)
REG = ["Upper Catchment", "Highlands", "Mid Basin", "Wetlands", "Lower Floodplain"]
base_lat, base_lon = 0.85, 32.2
rows = []
for r, reg in enumerate(REG):
    for k in range(6):
        sid = f"ST{r*6+k+1:03d}"
        elev = [2100, 1700, 1300, 1150, 1050][r] + rng.normal(0, 40)
        rows.append(dict(station_id=sid, region=reg, lat=round(base_lat + 0.55 * r + rng.normal(0, .15), 4),
                         lon=round(base_lon + rng.normal(0, .35), 4), elevation_m=round(elev, 0),
                         slope_deg=round(max(1, [18, 12, 6, 2, 1.5][r] + rng.normal(0, 2)), 1),
                         land_cover=rng.choice(["forest", "cropland", "grassland", "wetland", "urban"], p=[[.5,.3,.2,0,0],[.3,.4,.3,0,0],[.1,.5,.3,.1,0],[0,.2,.2,.6,0],[0,.3,.1,.3,.3]][r]),
                         base_level_m=round(rng.uniform(0.8, 2.0), 2)))
st = pd.DataFrame(rows); NS = len(st)

# --- regional daily storm process (spatially correlated rainfall) --------------------------------------------
doy = days.dayofyear.values
wet = 0.5 + 0.5 * np.maximum(np.cos(2 * np.pi * (doy - 110) / 182.5) , -0.3)       # peaks ~Apr and ~Oct
p_storm = 0.10 + 0.42 * (wet - 0.2) / 0.8
drought = ((days >= "2024-06-15") & (days <= "2024-09-10"))                         # prolonged dry spell
p_storm = np.where(drought, 0.03, p_storm)
storm = {}
for reg in REG:
    occ = rng.random(D) < np.clip(p_storm * rng.uniform(.9, 1.1), 0, .9)
    tot = rng.gamma(1.3, 10, D) * occ
    ext = rng.random(D) < 0.012                                                      # rare extreme storms
    tot = np.where(ext & occ, tot * rng.uniform(3, 5, D), tot)
    storm[reg] = (tot, rng.integers(12, 20, D), rng.integers(2, 9, D))              # total mm, start hour, duration
rain = np.zeros((NS, H))
for i, s in st.iterrows():
    tot, sh, du = storm[s.region]; mult = rng.lognormal(0, .25)
    hr = np.zeros(H)
    for d in np.nonzero(tot > 0.5)[0]:
        n = du[d]; prof = np.sin(np.linspace(0.2, np.pi - 0.2, n)); prof /= prof.sum()
        idx = d * 24 + sh[d] + np.arange(n); idx = idx[idx < H]
        hr[idx] += tot[d] * mult * rng.lognormal(0, .3) * prof[:len(idx)]
    rain[i] = np.round(hr, 2)

# --- soil moisture, river level, weather ----------------------------------------------------------------------
soil = np.zeros((NS, H)); level = np.zeros((NS, H)); api = np.zeros(NS); S = np.zeros(NS)
for t in range(H):
    api = 0.985 * api + rain[:, t]
    sm = 14 + 38 * (1 - np.exp(-api / 45))
    runoff = rain[:, t] * (0.25 + 0.75 * sm / 52)
    S = 0.975 * S + runoff
    soil[:, t] = sm; level[:, t] = S
slope_gain = 0.035 * (1 + st.slope_deg.values[:, None] / 40)
level = st.base_level_m.values[:, None] + slope_gain * level * np.where(st.region.isin(["Wetlands", "Lower Floodplain"]).values[:, None], 1.8, 1.0)
level += rng.normal(0, .01, level.shape)
st["flood_stage_m"] = np.round(st.base_level_m + 1.7 + 0.0, 2)

hod = hours.hour.values; dayfrac = hours.dayofyear.values
temp = (23 - 0.0055 * (st.elevation_m.values[:, None] - 1000) + 5.5 * np.sin(2 * np.pi * (hod - 9) / 24)[None, :]
        + 1.5 * np.sin(2 * np.pi * (dayfrac - 30) / 365)[None, :] - 3 * (rain > 0.1) + rng.normal(0, .7, (NS, H)))
temp[:, (hours >= "2024-06-15") & (hours <= "2024-09-10")] += 2.5                                 # hotter during drought
hum = np.clip(88 - 2.6 * (temp - 18) + 12 * (rain > 0.1) + rng.normal(0, 3, (NS, H)), 15, 100)
wind = np.round(rng.gamma(2.2, 1.1, (NS, H)) + 1.2 * (rain > 3), 2)

readings = pd.DataFrame({
    "timestamp": np.tile(hours, NS), "station_id": np.repeat(st.station_id.values, H),
    "rainfall_mm": rain.ravel(), "temp_c": np.round(temp.ravel(), 2), "humidity_pct": np.round(hum.ravel(), 1),
    "wind_ms": wind.ravel(), "soil_moisture_pct": np.round(soil.ravel(), 1), "river_level_m": np.round(level.ravel(), 3)})

# --- fault injection (ground truth kept separately) -----------------------------------------------------------
faults = []
n = len(readings)
spk = rng.choice(n, 600, replace=False)
readings.loc[spk, "river_level_m"] += rng.choice([-1, 1], 600) * rng.uniform(4, 9, 600)
faults += [(readings.at[i, "station_id"], readings.at[i, "timestamp"], "spike") for i in spk]
err = rng.choice(n, 400, replace=False); readings.loc[err, "rainfall_mm"] = -999
faults += [(readings.at[i, "station_id"], readings.at[i, "timestamp"], "error_code") for i in err]
for sid in rng.choice(st.station_id.values, 6, replace=False):                                   # stuck sensors 24-72 h
    s0 = rng.integers(0, H - 100); ln = rng.integers(24, 72)
    m = (readings.station_id == sid).values; ii = np.nonzero(m)[0][s0:s0 + ln]
    readings.loc[ii, "river_level_m"] = readings.loc[ii[0], "river_level_m"]
    faults += [(sid, readings.at[i, "timestamp"], "stuck") for i in ii]
gap = rng.choice(n, int(.015 * n), replace=False)
for c in ["temp_c", "humidity_pct", "wind_ms", "soil_moisture_pct"]:
    readings.loc[rng.choice(gap, len(gap) // 2, replace=False), c] = np.nan
readings.loc[gap[: len(gap) // 3], "river_level_m"] = np.nan                                     # connectivity loss
pd.DataFrame(faults, columns=["station_id", "timestamp", "fault_type"]).to_csv(f"{a.out}/injected_faults.csv", index=False)

# --- satellite NDVI (weekly) ---------------------------------------------------------------------------------
weeks = pd.date_range("2024-01-01", "2025-12-29", freq="7D"); nd = []
for i, s in st.iterrows():
    r30 = pd.Series(rain[i], index=hours).rolling(24 * 30, min_periods=1).sum().reindex(weeks, method="nearest").values
    nd.append(pd.DataFrame({"week": weeks, "station_id": s.station_id,
        "ndvi": np.round(np.clip(0.22 + 0.62 * (1 - np.exp(-r30 / 160)) + rng.normal(0, .02, len(weeks)), 0, .95), 3)}))
pd.concat(nd).to_csv(f"{a.out}/ndvi_weekly.csv", index=False)
st.to_csv(f"{a.out}/stations.csv", index=False); readings.to_csv(f"{a.out}/readings.csv", index=False)
flood_h = (level > st.flood_stage_m.values[:, None]).mean() * 100
print(f"stations={NS} readings={len(readings):,} faults={len(faults):,} hours above flood stage={flood_h:.2f}% ; "
      f"max rain={rain.max():.1f} mm/h ; annual rain mean={rain.sum(1).mean()/2:.0f} mm")
