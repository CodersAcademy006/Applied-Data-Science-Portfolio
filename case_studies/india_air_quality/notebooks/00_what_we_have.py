# %% [markdown]
# # India air quality, part 0: what we have
#
# **The question of the whole study.** India's monitoring stations have many holes: days with no reading, stations that opened late, cities that joined the network in 2020. People still sort cities from dirtiest to cleanest and report how much the air improved in the 2020 lockdown. **How much of those two answers depends on what we do about the holes?**
#
# This first notebook only reads the files.
#
# **Words used here**
# * **PM2.5**: tiny particles in the air, in micrograms per cubic metre (ug/m3). The usual smog number.
# * **Station**: one physical monitor. **Station-day**: one station on one day.
# * **Missing**: a day with a row in the file and an empty PM2.5 cell. I keep it empty. It never turns into zero.
#
# **Source and licence.** Kaggle dataset `rohanrao/air-quality-data-in-india`, compiled from the Central Pollution Control Board (CPCB) of India, licence CC0 on the Kaggle page. `get_data.py` downloads three files and republishes no rows.
# %%
import sys, pathlib, json, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from aq import *

rep = Report(ROOT)
st, sd, cd = load()
w, alive, city = wide(sd)


def new(wd=8, h=4.2, r=1, c=1, **kw):
    return plt.subplots(r, c, figsize=(wd, h), layout="constrained", **kw)


def barh(ax, s, label="", color="C0"):
    ax.barh([str(i) for i in s.index], s.values, color=color)
    ax.invert_yaxis()
    ax.set_xlabel(label)


# %% [markdown]
# ## 1. The raw rows
# **Why:** read actual lines before any maths. One file has a row per station and day, one per city and day, and one lists the stations.

# %%
sd.head(4)

# %%
cd.head(4)

# %%
st.head(4)

# %%
S = "0. What we have"
rows = pd.Series({"city_day.csv": len(cd), "station_day.csv": len(sd), "stations.csv (listed)": len(st), "stations with daily rows": sd.StationId.nunique()})
fig, ax = new(8, 3)
barh(ax, rows, "rows (log scale)")
ax.set_xscale("log")
rep.fig(fig, "file_sizes", f"The station file holds {len(sd):,} station-days from {sd.StationId.nunique()} stations; the station list names {len(st)}, so {len(st) - sd.StationId.nunique()} listed stations have no daily rows at all.", S)
rep.result("stations", int(sd.StationId.nunique()))
rep.result("cities", int(sd.City.nunique()))
rep.result("station-days", int(len(sd)))

# %% [markdown]
# ## 2. When each station starts
# **Why:** a station that did not exist cannot have a reading. If the network grows, the mix behind any average changes.

# %%
first = w.apply(pd.Series.first_valid_index).dropna()
fig, ax = new(8, 3.8)
ax.plot(first.sort_values().values, np.arange(1, len(first) + 1), drawstyle="steps-post")
ax.set_ylabel("stations with a first PM2.5 reading")
late = (first >= "2018-01-01").mean()
rep.fig(fig, "station_starts", f"{late:.0%} of the {len(first)} stations with any PM2.5 gave their first reading in 2018 or later, so early years describe a much smaller network.", S)

# %%
n = sd.dropna(subset=["PM2.5"]).assign(y=lambda d: d.Date.dt.year).groupby(["City", "y"]).StationId.nunique().unstack(fill_value=0)
n = n.loc[n.sum(1).sort_values(ascending=False).index]
fig, ax = new(8, 7)
im = ax.imshow(np.log1p(n.to_numpy()), aspect="auto", cmap="viridis")
for i in range(n.shape[0]):
    for j in range(n.shape[1]):
        ax.text(j, i, n.iat[i, j], ha="center", va="center", color="white" if n.iat[i, j] < 8 else "black", fontsize=8)
ax.set_xticks(range(n.shape[1]), n.columns); ax.set_yticks(range(n.shape[0]), n.index); ax.grid(False)
g = (n[2020] / n[2017].replace(0, np.nan)).dropna()
rep.fig(fig, "stations_per_city_year", f"Stations reporting PM2.5 per city and year: Delhi goes from {n.loc['Delhi', 2015]} to {n.loc['Delhi', 2020]}, Mumbai from {n.loc['Mumbai', 2015]} to {n.loc['Mumbai', 2020]}, and {(n[2015] == 0).sum()} of {len(n)} cities have nothing in 2015.", S)

# %% [markdown]
# ## 3. How much is empty

# %%
miss = pd.DataFrame({"station file": sd[[*POLS]].isna().mean(), "city file": cd[[*POLS]].isna().mean()}) * 100
fig, ax = new(8, 3.8)
miss.plot.bar(ax=ax, rot=0); ax.set_ylabel("rows with an empty cell (%)")
rep.fig(fig, "missing_by_pollutant", f"In the station file PM2.5 is empty on {miss.loc['PM2.5', 'station file']:.1f}% of station-days and PM10 on {miss.loc['PM10', 'station file']:.1f}%; the city file looks fuller because one working station is enough to fill a city day.", S)
rep.result("station-days missing PM2.5 (%)", float(miss.loc["PM2.5", "station file"]))

# %%
k = sd[POLS].notna().sum(1).value_counts(normalize=True).sort_index() * 100
fig, ax = new(8, 3.5)
ax.bar(k.index.astype(str), k.values); ax.set_xlabel("how many of six pollutants were recorded"); ax.set_ylabel("station-days (%)")
rep.fig(fig, "row_completeness", f"{k.get(6, 0):.1f}% of station-days have all six main pollutants and {k.get(0, 0):.1f}% have none of them.", S)

# %% [markdown]
# ## 4. The number itself
# **Why:** PM2.5 has a long tail of very dirty days. That decides which scale to model on.

# %%
x = sd["PM2.5"].dropna()
fig, ax = new(9, 3.5, 1, 2)
ax[0].hist(x.clip(upper=500), bins=60); ax[0].set_xlabel("PM2.5 (ug/m3, cut at 500)")
ax[1].hist(np.log1p(x), bins=60); ax[1].set_xlabel("log(1 + PM2.5)")
rep.fig(fig, "pm25_distribution", f"Half of station-days are below {x.median():.0f} ug/m3 but 1 in 100 exceeds {x.quantile(.99):.0f}; on the log scale the shape is close to a single hump, so models work on logs and errors are reported in ug/m3.", S)

# %% [markdown]
# ## 5. Is the city file the average of its stations?
# **Why:** most notebooks read the city file as given. Where the two differ, the reader cannot know how the city value was made.

# %%
mine = sd.groupby(["City", "Date"])["PM2.5"].mean().rename("mine").reset_index().merge(cd[["City", "Date", "PM2.5"]], on=["City", "Date"]).dropna()
diff = mine["PM2.5"] - mine["mine"]
fig, ax = new(8, 3.5)
ax.hist(diff.clip(-20, 20), bins=80); ax.set_yscale("log"); ax.set_xlabel("city file minus average of its stations (ug/m3, cut at 20)")
ex = (diff.abs() < 0.05).mean()
rep.fig(fig, "city_vs_stations", f"The city file equals the plain average of the station file on {ex:.0%} of city-days; on {(diff.abs() > 5).mean():.0%} it differs by more than 5 ug/m3. The files do not say how the city value was built.", S)
rep.result("city file equals station average (%)", float(100 * ex))

# %%
by = mine.assign(off=diff.abs() > 0.05).groupby("City").off.mean().sort_values(ascending=False) * 100
fig, ax = new(8, 6)
barh(ax, by, "city-days where the two disagree (%)")
rep.fig(fig, "city_mismatch_by_city", f"Disagreement is concentrated: {by.index[0]} differs on {by.iloc[0]:.0f}% of days and {by.index[-1]} on {by.iloc[-1]:.0f}%.", S)

# %%
status = st[st.StationId.isin(sd.StationId)].Status.fillna("blank").value_counts()
fig, ax = new(8, 2.8)
barh(ax, status, "stations with daily rows")
rep.fig(fig, "station_status", f"The station list marks {status.get('Active', 0)} of the {status.sum()} stations as Active and leaves {status.get('blank', 0)} blank, so the status column cannot tell us why a day is missing.", S)
