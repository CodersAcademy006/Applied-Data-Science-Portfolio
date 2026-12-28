# %% [markdown]
# # Jena weather, part 0: the file and what is wrong with it
#
# A weather station on the roof of the Max Planck Institute for Biogeochemistry in Jena, Germany, wrote down 21 measurements every 10 minutes from 24 Nov 2003 to 24 May 2024. The study asks one thing:
# **for each weather variable, how many hours ahead can a model still beat the best simple rule, and does the answer change with the season?**
#
# This first notebook only looks at the file: what the columns mean, what is missing, what looks wrong, and how I will split time so the last year stays sealed until the end.
#
# **Words used here**
# * **Persistence**: the forecast "it will be the same as right now". The usual first rival for any weather model.
# * **Climatology**: the forecast "it will be the average for this hour of the day and this day of the year", taken from past years. It uses the calendar and nothing else.
# * **Skill**: how much a forecast beats a rival. Skill = 1 minus (average miss of my forecast divided by average miss of the rival). 0 means no better, 0.2 means 20% smaller misses, negative means worse.
# * **Sentinel**: a fake number such as -9999 that a data logger writes when a sensor gives nothing. It must become "unknown" and never be averaged in.
#
# **Data and licence.** OpenML dataset 46219 "Weather-Beutenberg", licence CC BY 4.0, original files at https://www.bgc-jena.mpg.de/wetter/ (Max-Planck-Institut fuer Biogeochemie, Olaf Kolle). Times are in a fixed UTC+1 clock (no daylight saving).

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report, stage
import jw
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
plt.rcParams["figure.constrained_layout.use"] = True          # keeps titles and axis labels of neighbouring panels apart
rep = Report(jw.OUT_DIR)
raw = jw.load_raw(); A = jw.audit_counts(raw); C = jw.clean(raw); H = jw.load()
print(raw.shape); display(raw.head(3))

# %% [markdown]
# ## 1. What is in the file
# One row per 10 minutes. The columns on the OpenML page are called `value_0` to `value_20`; the original station files name them. I matched them by their physical ranges (for example `value_0` sits near 990 which is air pressure in millibar, `value_1` near 10 which is temperature in degrees C). Pressure, temperature, dew point, humidity measures, air density, wind speed and direction, gusts, rain, sunlight, plant light (PAR), a second temperature from the data logger and carbon dioxide.

# %%
rep.result("rows", A["rows"]); rep.result("columns of measurements", 21); rep.result("hourly rows after cleaning", int(len(H)))
info = pd.DataFrame({"meaning": [jw.LONG[n] for n in jw.NAMES], "median": raw[jw.NAMES].where(raw[jw.NAMES] > -9990).median().round(2).values}, index=jw.NAMES)
display(info)
miss = C.isna().mean() * 100
fig, ax = plt.subplots(figsize=(8, 5)); miss.sort_values().plot.barh(ax=ax, color="#4c78a8"); ax.set_xlabel("share of 10-minute rows unknown after cleaning (%)"); ax.set_title("Unknown readings by column")
rep.fig(fig, "missing_by_column", f"CO2 is the emptiest column ({miss['CO2']:.1f}% unknown, it only started in 2008) and the other columns are unknown in {miss.drop('CO2').min():.2f}% to {miss.drop('CO2').max():.2f}% of rows. That is {int(C['T'].isna().sum()):,} unknown 10-minute rows for temperature out of {len(C):,}.", "0. The file")

# %% [markdown]
# ## 2. Things in the file that should not be there
# The OpenML description says the value -9999 was replaced by unknown. I check that claim, and I check that every 10-minute timestamp appears once.

# %%
left = pd.Series(A["leftover -9999 codes"]).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.3)); left.plot.barh(ax=ax, color="#e45756"); ax.set_xlabel("rows still holding -9999.99"); ax.set_title("Fake -9999 codes the page says were removed")
sent_rows = (raw[jw.NAMES] <= -9990).any(axis=1)
rng_s = raw.date[sent_rows]
rep.fig(fig, "leftover_sentinels", f"The page says -9999 was replaced, but {int(left.sum()):,} cells still hold it: {left.get('wv', 0)} each in wind speed, gust and wind direction and {left.get('CO2', 0)} in CO2, spread over {sent_rows.sum():,} rows from {rng_s.min():%d %b %Y} to {rng_s.max():%d %b %Y}. Averaging them in would pull the mean wind speed down by {abs(raw.loc[raw.wv > -9990, 'wv'].mean() - raw.wv.mean()):.2f} m/s.", "0. The file")
rep.result("leftover -9999 cells", int(left.sum()))

# %%
dup = raw[raw.date.duplicated(keep=False)].copy()
perday = raw.date[raw.date.duplicated()].dt.date.value_counts().sort_index()
same = raw[jw.NAMES].astype(float)
first = raw[~raw.date.duplicated(keep="first")].set_index("date")[jw.NAMES]
rep_rows = raw[raw.date.duplicated(keep="first")].set_index("date")[jw.NAMES]
ident = float(np.mean([(rep_rows.iloc[i].fillna(-1).values == first.loc[rep_rows.index[i]].fillna(-1).values).all() for i in range(len(rep_rows))]))
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.bar(range(len(perday)), perday.values, color="#f58518"); ax.set_xticks(range(len(perday))); ax.set_xticklabels([str(d) for d in perday.index], rotation=60, ha="right", fontsize=8)
ax.set_ylabel("repeated rows on that day"); ax.set_title("Days with repeated timestamps")
rep.fig(fig, "duplicate_days", f"{A['repeated timestamps']} rows repeat an earlier timestamp, all on {len(perday)} days (the biggest: {perday.idxmax()} with {perday.max()} repeats). {100*ident:.0f}% of the repeats carry exactly the same numbers as the first copy, so I keep the first one and drop the rest. Without this, the 10-minute table would have {A['rows'] - len(C):,} too many rows and any shift by a fixed number of rows would drift out of step with the clock.", "0. The file")
rep.result("repeated timestamps", A["repeated timestamps"]); rep.result("repeats identical to first copy (%)", round(100 * ident, 1))
assert C.index.is_monotonic_increasing and (C.index.to_series().diff().dropna() == pd.Timedelta("10min")).all()

# %%
def runs(z):
    z = np.asarray(z).astype(int); e = np.flatnonzero(np.diff(np.r_[0, z, 0])); return e[1::2] - e[::2]
holes = runs(C["T"].isna().values) / 6          # in hours
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.hist(holes, bins=np.unique(np.round(np.logspace(np.log10(1 / 6), np.log10(holes.max()), 30), 3)), color="#4c78a8"); ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("length of a hole in the temperature record (hours, log scale)"); ax.set_ylabel("number of holes (log)"); ax.set_title("How long are the holes?")
rep.fig(fig, "hole_lengths", f"{len(holes)} separate holes in the record; {100*np.mean(holes<=1):.0f}% last an hour or less, and the longest runs {holes.max():.0f} hours ({holes.max()/24:.1f} days). Holes of more than a day number {int((holes>24).sum())} and they are why I never fill gaps with made-up values.", "0. The file")
rep.result("longest hole (hours)", float(holes.max()))
hm = H["T"].isna().groupby(H.index.to_period("Y")).mean() * 100
fig, ax = plt.subplots(figsize=(9, 3.4)); ax.bar([str(i) for i in hm.index], hm.values, color="#4c78a8"); ax.tick_params(axis="x", rotation=60); ax.set_ylabel("hours without a usable reading (%)"); ax.set_title("Hourly temperature missing by year")
rep.fig(fig, "missing_by_year", f"The worst year for missing hours is {hm.idxmax()} with {hm.max():.1f}% of hours unusable; the median year loses {hm.median():.2f}%. A usable hour needs at least 4 of its 6 ten-minute readings.", "0. The file")

# %%
yrs = C.index.year
av = C.notna().groupby(yrs).mean().T * 100
fig, ax = plt.subplots(figsize=(10, 6)); sns.heatmap(av, cmap="Blues", ax=ax, cbar_kws={"label": "% of readings present"}, vmin=0, vmax=100); ax.set_title("Which columns exist in which year")
a_ = av.drop("CO2"); wy = a_.min().idxmin(); wc = a_[wy].idxmin()
rep.fig(fig, "availability_heatmap", f"CO2 is {av.loc['CO2', :2007].mean():.0f}% present before 2008 and {av.loc['CO2', 2009:].mean():.0f}% present from 2009 on. Every other column is at least {a_.drop(columns=[2003]).min().min():.0f}% present in every full year; the weakest start is {wc} in {wy} (a part year, only {a_.loc[wc, wy]:.0f}% present). The six variables to forecast have a clean 20-year history.", "0. The file")

# %% [markdown]
# ## 3. Do the numbers agree with each other?
# Several columns are formulas of other columns (humidity from vapour pressure, dew point below air temperature). A column that breaks its own formula points to a broken sensor.

# %%
rh_calc = 100 * C["VPact"] / C["VPmax"]
dr = (C["rh"] - rh_calc).dropna()
dew_bad = int((C["Tdew"] > C["T"] + 0.01).sum()); vp_bad = int((C["VPact"] > C["VPmax"] + 0.01).sum())
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
axs[0].hist(dr.clip(-3, 3), bins=80, color="#4c78a8"); axs[0].set_xlabel("reported humidity minus 100 x VPact / VPmax"); axs[0].set_title("Humidity against its own formula")
d2 = (C["T"] - C["Tdew"]).dropna(); axs[1].hist(d2.clip(-3, 20), bins=80, color="#54a24b"); axs[1].set_xlabel("air temperature minus dew point (C)"); axs[1].set_title("Dew point should never exceed air")
rep.fig(fig, "formula_checks", f"Humidity matches its formula to within 0.1 point in {100*np.mean(np.abs(dr)<0.1):.1f}% of rows (largest gap {np.abs(dr).max():.1f}). The dew point is above the air temperature in {dew_bad:,} rows ({100*dew_bad/len(C):.3f}%) and vapour pressure above its saturation limit in {vp_bad:,}. These are rounding-size slips, so I keep the rows.", "0. The file")
rep.result("rows with dew point above air temperature", dew_bad)

# %%
dT = (C["Tlog"] - C["T"]).dropna(); by = dT.groupby(dT.index.year)
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.plot(by.median().index, by.median().values, marker="o", color="#4c78a8", label="median"); ax.fill_between(by.median().index, by.quantile(.1).values, by.quantile(.9).values, alpha=.2, label="10% to 90%")
ax.set_ylabel("logger temperature minus air temperature (C)"); ax.legend(); ax.set_title("Two thermometers on the same roof")
m_ = by.median(); pre, post = m_.loc[:2007].mean(), m_.loc[2009:].mean()
cs = pd.concat([dT, C["SWDR"]], axis=1).dropna().corr().iloc[0, 1]
rep.fig(fig, "tlog_drift", f"The column called Tlog (the page gives no description; I read it as a temperature taken at the data logger) reads far above the outside air: median gap {m_.min():.1f} to {m_.max():.1f} C by year. The gap averages {pre:.1f} C in 2003 to 2007 and {post:.1f} C from 2009 on, a jump around 2008 (the year CO2 measuring began), and its correlation with sunlight is only {cs:.2f}. So Tlog is not an air temperature; I use the air temperature column T for everything.", "0. The file")
rep.result("Tlog minus T, median over all years (C)", round(float(dT.median()), 3))

# %%
stuck = {}
for v in ["p", "T", "rh", "sh"]:
    s = C[v]; same_prev = (s == s.shift(1)).fillna(False).values
    r = runs(same_prev) + 1; stuck[v] = (int((r >= 12).sum()), int(r.max()) if len(r) else 0)
stk = pd.DataFrame(stuck, index=["flat stretches of 2 h or more", "longest flat stretch (10-min steps)"]).T
fig, ax = plt.subplots(figsize=(6.5, 3.3)); stk.iloc[:, 0].plot.bar(ax=ax, color="#b279a2"); ax.set_ylabel("flat stretches of 2 hours or more"); ax.tick_params(axis="x", rotation=0); ax.set_title("A sensor repeating one value")
vm = stk.iloc[:, 1].idxmax()
rep.fig(fig, "flat_stretches", f"Exactly repeated values (a possible stuck sensor) for 2 hours or longer happen {int(stk.iloc[:,0].sum())} times across pressure, temperature, humidity and specific humidity, almost all of them in {stk.iloc[:,0].idxmax()}. The longest run is {int(stk.iloc[:,1].max())} ten-minute steps ({stk.iloc[:,1].max()/6:.1f} hours) in {vm}; a humidity reading can sit at 100 percent in fog, so I keep the rows and treat this as a limit.", "0. The file")

# %%
r10 = C[["rain", "raining"]].dropna()
a = float(((r10.rain > 0) & (r10.raining == 0)).mean() * 100); b = float(((r10.rain == 0) & (r10.raining > 0)).mean() * 100)
both = float(((r10.rain > 0) & (r10.raining > 0)).mean() * 100)
fig, ax = plt.subplots(figsize=(6.2, 4)); ax.hexbin(r10.raining[r10.rain > 0], r10.rain[r10.rain > 0].clip(0, 2), gridsize=40, cmap="Blues", mincnt=1, bins="log"); ax.set_xlabel("seconds of rain in the 10 minutes"); ax.set_ylabel("rain gauge (mm, clipped at 2)"); ax.set_title("Two ways of seeing rain")
rep.fig(fig, "rain_consistency", f"Rain is rare: the gauge shows rain in {100*(r10.rain>0).mean():.1f}% of 10-minute rows. The rain-seconds sensor is far more sensitive: it reports rain in {100*(r10.raining>0).mean():.1f}% of rows, and in {100*b/(100*(r10.raining>0).mean()):.0f}% of those rows the gauge shows 0 (the gauge counts in steps of 0.1 mm). The reverse is rare ({a:.2f}% of rows). Both together: {both:.2f}%. For a rain yes or no later I use the gauge.", "0. The file")
rep.result("share of 10-min rows with rain (%)", round(100 * float((r10.rain > 0).mean()), 2))

# %% [markdown]
# ## 4. The six variables to forecast, and the time plan
# I forecast temperature, pressure, relative humidity, specific humidity (grams of water per kilogram of air), wind speed and sunlight (shortwave radiation). I average 10-minute readings into hours (wind direction goes through east and north wind parts, because an average of degrees breaks near north: 359 and 1 average to 180). Rain is rare and lumpy, so it gets its own yes or no forecast at the end.
#
# **Time plan.** The last 12 months (25 May 2023 to 24 May 2024) are sealed: nothing is fitted or chosen on them before notebook 05. Before that I use three validation years that each train only on the years before them (with a 7-day gap so a long-horizon target cannot reach into the test year):
# * fold A tests 25 May 2020 to 24 May 2021,
# * fold B tests 25 May 2021 to 24 May 2022,
# * fold C tests 25 May 2022 to 24 May 2023.

# %%
fig, axs = plt.subplots(2, 3, figsize=(12, 6))
lab = {"T": "temperature (C)", "p": "pressure (mbar)", "rh": "humidity (%)", "sh": "specific humidity (g/kg)", "wv": "wind speed (m/s)", "SWDR": "sunlight (W/m2)"}
for ax, v in zip(axs.ravel(), jw.VARS):
    ax.hist(H[v].dropna(), bins=60, color="#4c78a8"); ax.set_xlabel(lab[v]); ax.set_yticks([])
fig.suptitle("The six variables, hourly averages", y=1.0)
sw0 = 100 * float((H["SWDR"] < 5).mean())
rep.fig(fig, "target_distributions", f"Temperature spans {H['T'].min():.0f} to {H['T'].max():.0f} C, wind speed has a long tail to {H['wv'].max():.1f} m/s and sunlight is below 5 W/m2 in {sw0:.0f}% of hours (night), which makes plain percentage errors useless for sunlight. I score every variable with the average absolute miss in its own units and compare forecasts through skill.", "0. The file")

# %%
fig, ax = plt.subplots(figsize=(11, 2.8))
t0, t1 = H.index[0], H.index[-1]
def bar(a, b, y, c, l): ax.barh(y, (pd.Timestamp(b) - pd.Timestamp(a)).days, left=pd.Timestamp(a).toordinal() - pd.Timestamp(t0).toordinal(), color=c, height=.6, label=l)
bar(t0, "2020-05-25", 0, "#4c78a8", "train, earliest origin"); bar("2020-05-25", "2021-05-25", 1, "#f58518", "fold A test"); bar("2021-05-25", "2022-05-25", 2, "#54a24b", "fold B test"); bar("2022-05-25", "2023-05-25", 3, "#b279a2", "fold C test"); bar("2023-05-25", t1, 4, "#e45756", "sealed exam")
ticks = pd.date_range("2004-01-01", "2024-01-01", freq="4YS"); ax.set_xticks([(d - t0).days for d in ticks]); ax.set_xticklabels([d.year for d in ticks]); ax.set_yticks(range(5)); ax.set_yticklabels(["train (fold A)", "fold A", "fold B", "fold C", "sealed"]); ax.set_title("Time plan"); ax.invert_yaxis(); ax.grid(False)
yrs_total = (t1 - t0).days / 365.25
rep.fig(fig, "time_plan", f"{yrs_total:.1f} years of data. Each validation fold trains only on earlier years; the sealed exam is the final {(t1 - pd.Timestamp(jw.SEALED_START)).days / 365.25 * 12:.0f} months ({(H.index >= jw.SEALED_START).sum():,} hours) and is not touched until notebook 05.", "0. The file")
rep.result("years of data", round(yrs_total, 2)); rep.result("sealed hours", int((H.index >= jw.SEALED_START).sum()))
