# %% [markdown]
# # Beijing air, part 0: the twelve stations and the file
#
# Twelve air-quality stations around Beijing wrote down one reading per hour for four years (1 Mar 2013 to 28 Feb 2017). The study asks one thing:
# **when a station forecasts its own PM2.5, does knowing what the stations upwind of it are reading right now help, and is that because wind carries the smog, or only because the whole city moves together?**
#
# This first notebook only looks at the file: what the columns are, what is missing, what looks wrong, and which stations really are separate.
#
# **Words used here**
# * **PM2.5**: tiny particles in the air, measured in micrograms per cubic metre (ug/m3). It is the usual smog number. Under 75 counts as good, 150 and above counts as heavy pollution on the Chinese scale.
# * **PM10**: the same idea for slightly bigger particles. PM10 includes PM2.5, so PM10 should never be smaller than PM2.5.
# * **Upwind**: the side the wind is coming from. Air over an upwind station reaches you a little later.
# * **Missing value (NaN)**: a reading nobody wrote down. I keep it as unknown and never turn it into zero.
#
# **Data and licence.** OpenML dataset 42933, a copy of UCI dataset 501 "Beijing Multi-Site Air Quality", licence CC BY 4.0 on the UCI page (OpenML itself only says "Public"). Citation: Chen, S. (2017), UCI Machine Learning Repository, https://doi.org/10.24432/C5RK5G. Weather for each site comes from the nearest China Meteorological Administration weather station, which matters below.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report, stage
import bj
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(bj.OUT_DIR)
raw = bj.load_raw(); D = bj.load(); S = bj.STATIONS
P = pd.DataFrame(D["PM2.5"], index=D["t"], columns=S)
print(raw.shape); display(raw.head(4))

# %% [markdown]
# ## 1. What is in the file
# Every row is one station and one hour. Columns: the date parts, six pollutants (PM2.5, PM10, SO2, NO2, CO, O3), five weather readings (TEMP, PRES, DEWP, RAIN, WSPM = wind speed in m/s), the wind direction `wd` as one of 16 compass words, and the station name. The file says nothing about where the stations are, so I typed approximate positions from public maps (see `src/bj.py`). Notebook 01 checks those positions against the data.

# %%
rep.result("rows", int(len(raw))); rep.result("stations", int(raw.station.nunique())); rep.result("hours per station", int(len(D["t"])))
miss = raw[["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM"]].isna().mean() * 100
fig, ax = plt.subplots(figsize=(8, 3.6)); miss.sort_values().plot.barh(ax=ax, color="#4c78a8"); ax.set_xlabel("share of rows missing (%)"); ax.set_title("Missing readings by column")
rep.fig(fig, "missing_by_column", f"CO is the emptiest column ({miss['CO']:.1f}% missing) and PM2.5, the thing we forecast, is missing in {miss['PM2.5']:.1f}% of rows ({int(raw['PM2.5'].isna().sum()):,} of {len(raw):,}). Weather columns are almost complete (under {miss[['TEMP','PRES','DEWP','RAIN','WSPM']].max()+0.05:.1f}%).", "0. The file")

# %%
m = P.isna().groupby([P.index.year, P.index.month]).mean().mul(100)
m.index = [f"{y}-{mo:02d}" for y, mo in m.index]
fig, ax = plt.subplots(figsize=(11, 4.2)); sns.heatmap(m.T, cmap="Reds", ax=ax, cbar_kws={"label": "% of hours missing"}, xticklabels=3)
ax.set_title("PM2.5 missing hours, each station by month")
worst = m.stack().idxmax()
rep.fig(fig, "missing_heatmap", f"Missing PM2.5 hours bunch up in a few months and stations: the worst single cell is {worst[1]} in {worst[0]} with {m.stack().max():.0f}% of its hours missing, while the median cell has {m.stack().median():.1f}%.", "0. The file")

# %%
def runs(s):
    z = s.isna().values.astype(int); e = np.flatnonzero(np.diff(np.r_[0, z, 0])); return e[1::2] - e[::2]
allruns = np.concatenate([runs(P[c]) for c in S])
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.hist(allruns, bins=np.unique(np.round(np.logspace(0, np.log10(allruns.max()), 40))), color="#4c78a8"); ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("length of a missing stretch (hours, log scale)"); ax.set_ylabel("number of stretches (log)"); ax.set_title("How long are the holes in PM2.5?")
rep.fig(fig, "gap_lengths", f"{len(allruns):,} separate holes: {100*np.mean(allruns==1):.0f}% last a single hour, {100*np.mean(allruns<=6):.0f}% last 6 hours or less, and the longest runs {allruns.max()} hours ({allruns.max()/24:.0f} days). Short holes can be bridged by the model's own handling of unknowns; long ones just stay unknown.", "0. The file")
rep.result("PM2.5 missing (%)", round(float(miss["PM2.5"]), 2)); rep.result("longest PM2.5 hole (hours)", int(allruns.max()))

# %% [markdown]
# ## 2. The number we forecast
# **Why:** PM2.5 is skewed (many clean hours, a few extreme ones), so the choice of scale decides what a model learns. I will train on the logarithm of (1 + PM2.5), which turns a jump from 20 to 40 and a jump from 200 to 400 into equal steps, and report errors back in ug/m3.

# %%
fig, ax = plt.subplots(figsize=(8, 4)); order = P.median().sort_values().index
ax.boxplot([P[c].dropna() for c in order], tick_labels=order, showfliers=False, whis=(5, 95)); ax.set_yscale("log"); ax.set_ylabel("PM2.5 (ug/m3, log scale)"); plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
ax.set_title("PM2.5 by station (box = middle half, whiskers = 5th to 95th percentile)")
rep.fig(fig, "pm25_by_station", f"Dingling is the cleanest station (median {P['Dingling'].median():.0f} ug/m3) and {P.median().idxmax()} the dirtiest ({P.median().max():.0f}); the spread across stations ({P.median().max()/P.median().min():.2f}x) is small next to the spread across hours at one station (95th percentile {np.nanpercentile(P.values,95):.0f} against median {np.nanmedian(P.values):.0f}).", "0. The file")
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8)); v = P.values[np.isfinite(P.values)]
ax[0].hist(v, bins=80, color="#4c78a8"); ax[0].set_xlabel("PM2.5 (ug/m3)"); ax[0].set_ylabel("hours"); ax[0].set_title("raw scale")
ax[1].hist(np.log1p(v), bins=80, color="#59a14f"); ax[1].set_xlabel("log(1 + PM2.5)"); ax[1].set_title("log scale")
rep.fig(fig, "pm25_scale", f"On the raw scale the histogram is a long right tail (skewness {pd.Series(v).skew():.1f}); after the log it is much closer to symmetric (skewness {pd.Series(np.log1p(v)).skew():.1f}), which is why models here learn the log.", "0. The file")
rep.result("PM2.5 median (ug/m3)", float(np.median(v))); rep.result("PM2.5 hours at 150 or more (%)", round(float(100 * np.mean(v >= 150)), 2))

# %% [markdown]
# ## 3. Things that look wrong
# **Check 1.** PM10 contains PM2.5, so a row with PM2.5 above PM10 is physically odd. **Check 2.** A sensor that is stuck repeats one number for many hours. **Check 3.** A ceiling in the data, where many readings sit at the same top value.

# %%
r2 = raw.dropna(subset=["PM2.5", "PM10"]).copy(); r2["bad"] = r2["PM2.5"] > r2["PM10"]
sh = r2.groupby("station").bad.mean().mul(100).sort_values()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); sh.plot.barh(ax=ax[0], color="#e15759"); ax[0].set_xlabel("% of rows with PM2.5 above PM10"); ax[0].set_title("By station")
yr = r2.groupby(["year"]).bad.mean().mul(100); yr.plot.bar(ax=ax[1], color="#e15759"); ax[1].set_ylabel("% of rows"); ax[1].set_title("By year")
rep.fig(fig, "pm25_above_pm10", f"{100*r2.bad.mean():.1f}% of rows ({int(r2.bad.sum()):,}) have PM2.5 above PM10, which cannot be true; it ranges from {sh.min():.1f}% to {sh.max():.1f}% by station and from {yr.min():.1f}% to {yr.max():.1f}% by year. I keep these rows (PM2.5 is the target and I cannot tell which of the two numbers is wrong), and PM10 is only used as a feature.", "0. The file")
rep.result("rows with PM2.5 above PM10 (%)", round(float(100 * r2.bad.mean()), 2))
diff = (r2["PM2.5"] - r2["PM10"])[r2.bad]
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(diff.clip(upper=diff.quantile(.99)), bins=60, color="#e15759"); ax.set_xlabel("PM2.5 minus PM10 (ug/m3), bad rows only"); ax.set_ylabel("rows"); ax.set_yscale("log")
rep.fig(fig, "pm25_above_pm10_size", f"When PM2.5 is above PM10 it is usually by a small amount: the median excess is {diff.median():.0f} ug/m3 and 90% of such rows are within {diff.quantile(.9):.0f}, so these look like small instrument and calibration noise and are mostly mild.", "0. The file")

# %%
def longest_same(s):
    s = s.dropna(); g = (s != s.shift()).cumsum(); return g.groupby(g).size().max()
ls = pd.Series({c: longest_same(P[c]) for c in S}).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 4)); ls.plot.barh(ax=ax, color="#f28e2b"); ax.set_xlabel("longest stretch of one repeated PM2.5 value (hours)")
rep.fig(fig, "stuck_values", f"The longest run of exactly the same PM2.5 value is {ls.max()} hours ({ls.idxmax()}); a real air reading rarely repeats to the decimal for that long, so a few runs look like frozen sensors, but none is long enough to matter against four years of data.", "0. The file")
top = pd.Series(v).value_counts().sort_index().tail(8)
cap = raw["PM2.5"].max(); n_at_cap = int((raw["PM2.5"] == cap).sum())
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar(top.index.astype(int).astype(str), top.values, color="#76b7b2"); ax.set_xlabel("one of the 8 highest PM2.5 values"); ax.set_ylabel("rows with exactly that value")
rep.fig(fig, "top_values", f"The top value is {cap:.0f} ug/m3 and it appears in {n_at_cap} rows; no pile-up at a ceiling is visible among the 8 highest values (each appears in at most {top.max()} rows), so I leave extremes alone.", "0. The file")

# %% [markdown]
# ## 4. Which stations are really separate? (the weather sharing finding)
# The data page says each site's weather was matched to the nearest weather station. If two sites share one weather station, their `WSPM` and `wd` columns will be identical. I test that by comparing the wind-speed series pair by pair. This matters because the idea of the study is built on wind.

# %%
grp = bj.station_groups(D); ng = len(set(grp.values()))
same = pd.DataFrame([[np.mean(np.isclose(D["WSPM"][:, i], D["WSPM"][:, j], equal_nan=True)) for j in range(12)] for i in range(12)], index=S, columns=S)
fig, ax = plt.subplots(figsize=(7.5, 6)); sns.heatmap(same, cmap="viridis", ax=ax, vmin=0, vmax=1, cbar_kws={"label": "share of hours with the same wind speed"}); ax.set_title("Do two stations report the same wind?")
npairs = int(((same.values > 0.99).sum() - 12) // 2)
rep.fig(fig, "wind_sharing", f"The 12 stations use only {ng} different weather series: {npairs} pairs report identical wind in more than 99% of hours. So 'own wind' is really 'wind at the nearest weather station', and the wind field I can use has only {ng} points.", "0. The file")
rep.result("distinct weather series among 12 stations", int(ng))
lat = np.array([bj.COORD[s][0] for s in S]); lon = np.array([bj.COORD[s][1] for s in S])
fig, ax = plt.subplots(figsize=(7, 6)); ax.scatter(lon, lat, c=[grp[s] for s in S], cmap="tab10", s=140, edgecolor="k")
for s_, x, y in zip(S, lon, lat): ax.annotate(s_, (x, y), xytext=(5, 5), textcoords="offset points", fontsize=8)
ax.set_xlabel("east (degrees longitude, approximate)"); ax.set_ylabel("north (degrees latitude, approximate)"); ax.set_title("Approximate station map, colour = shared weather series"); ax.set_aspect(1.3)
_, _, dist = bj.geometry(); dd = dist[np.isfinite(dist)]
rep.fig(fig, "station_map", f"The stations sit in an area about {(lon.max()-lon.min())*85:.0f} km wide and {(lat.max()-lat.min())*111:.0f} km tall; the typical neighbour is {np.median(dist.min(1)):.0f} km away and the farthest pair {dd.max():.0f} km apart. That is close, so smog crosses between neighbours within an hour or three at city wind speeds.", "0. The file")
rep.result("median distance to nearest other station (km)", round(float(np.median(dist.min(1))), 1))

# %% [markdown]
# ## 5. Wind in this file
# The `wd` column has 16 compass words. In weather data a wind "from NW" blows from the north-west toward the south-east. I assume that convention and test it in notebook 01 with the readings themselves.

# %%
ang = np.radians(np.arange(16) * 22.5); cnt = raw.wd.value_counts().reindex(bj.COMPASS).fillna(0)
fig = plt.figure(figsize=(5.5, 5.5)); ax = fig.add_subplot(projection="polar"); ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
ax.bar(ang, cnt.values / cnt.sum() * 100, width=0.35, color="#4c78a8"); ax.set_title("How often the wind comes from each direction (%)")
rep.fig(fig, "wind_rose", f"Winds come most often from {cnt.idxmax()} ({100*cnt.max()/cnt.sum():.1f}% of rows) and least often from {cnt.idxmin()} ({100*cnt.min()/cnt.sum():.1f}%); the north-east to north-west half of the compass holds {100*cnt[['N','NNE','NE','ENE','NW','WNW','NNW']].sum()/cnt.sum():.0f}% of hours.", "0. The file")
ws = pd.Series(D["WSPM"].reshape(-1)).dropna()
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(ws.clip(upper=10), bins=60, color="#4c78a8"); ax.set_xlabel("wind speed (m/s, capped at 10 in the picture)"); ax.set_ylabel("rows")
rep.fig(fig, "wind_speed", f"The typical wind is {ws.median():.1f} m/s; {100*(ws<1).mean():.0f}% of rows are nearly calm (under 1 m/s) and {100*(ws>=4).mean():.0f}% are 4 m/s or more. Smog can only travel noticeably when the wind blows, so I will compare calm and windy hours separately.", "0. The file")
rep.result("share of nearly calm rows (under 1 m/s, %)", round(float(100 * (ws < 1).mean()), 1))

# %% [markdown]
# ## 6. The time plan (decided now, before any model)
# Hours are in time order. Three **development folds** each score a six-month block using only older data, with a 7-day empty gap before the block. The last year (1 Mar 2016 to 28 Feb 2017) is a **sealed final exam** that notebook 03 opens once.

# %%
import matplotlib.dates as md
fig, ax = plt.subplots(figsize=(11, 2.6)); n = md.date2num; t0 = n(D["t"][0])
ax.barh(3, n(pd.Timestamp("2016-02-23")) - t0, left=t0, color="#bab0ab")
for k, (a, b) in enumerate(bj.FOLDS):
    ax.barh(k, n(pd.Timestamp(a) - pd.Timedelta(days=7)) - t0, left=t0, color="#bab0ab")
    ax.barh(k, n(pd.Timestamp(b)) - n(pd.Timestamp(a)), left=n(pd.Timestamp(a)), color="#4c78a8")
ax.barh(4, n(pd.Timestamp(bj.EXAM[1])) - n(pd.Timestamp(bj.EXAM[0])), left=n(pd.Timestamp(bj.EXAM[0])), color="#e15759")
ax.xaxis_date(); ax.set_yticks(range(5)); ax.set_yticklabels(["fold 1", "fold 2", "fold 3", "final fit", "exam"]); ax.set_title("Time plan: grey = training, blue = validation, red = final exam")
rep.fig(fig, "time_plan", f"Three six-month validation blocks (autumn-winter 2014/15, spring-summer 2015, autumn-winter 2015/16) and one sealed exam year; every block starts 7 days after its training data ends, longer than the longest forecast ({max(bj.HORIZONS)} hours), so no training target overlaps a scored hour.", "0. The file")
rep.result("exam hours per station", int((pd.Timestamp(bj.EXAM[1]) - pd.Timestamp(bj.EXAM[0])).total_seconds() // 3600 + 1))
print(rep.count(), "figures so far")
