# %% [markdown]
# # US air pollution, part 0: what we have
#
# **The question of this study.** Air in US cities got cleaner over 2000 to 2016, but how much of that "got cleaner" is real air and how much is just which monitors happened to be switched on? And can a forecast that separates the slow trend from the yearly season beat the lazy rule "next year looks like this year"?
#
# This first notebook only looks at the raw file: what a row is, how many times each day is repeated, how many monitors exist and how long each one ran.
#
# **Words used here**
# * **Monitor (site)**: one physical measuring station run by the US Environmental Protection Agency (EPA) network. The file has 204 of them.
# * **NO2, O3, SO2, CO**: nitrogen dioxide, ozone, sulfur dioxide and carbon monoxide. NO2 and SO2 come in parts per billion (ppb), O3 and CO in parts per million (ppm).
# * **Daily mean**: the average of the hourly readings of one day.
# * **Log scale**: a scale where equal distances mean equal percentage changes. A drop from 10 to 5 and from 4 to 2 look the same size, which is what we want when comparing a dirty monitor with a clean one.
#
# **Source and licence.** OpenML dataset 43586 "U.S.-Pollution-Data" (version 1), a copy of the Kaggle dataset `sogun3/uspollution`, itself collected from the EPA download pages. OpenML lists the licence as "Open Database Licence (ODbL), database contents under their own terms". The numbers were produced by a US government agency. The file is 26 MB as a parquet table; this study downloads it at run time and does not republish any rows, only charts and summary numbers.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report
from data import OUT_DIR, POLS, UNITS, MIN_DAYS, EXAM_START, site_month, good
sns.set_palette("deep")
rep = Report(OUT_DIR)
raw = pd.read_parquet(PROJ / "data" / "us_pollution.pq", columns=["State_Code", "County_Code", "Site_Num", "Date_Local", "City", "State", "NO2_Mean", "O3_Mean", "SO2_Mean", "CO_Mean"])
sd = pd.read_parquet(PROJ / "data" / "site_day.parquet")
t = site_month()
PC = dict(zip(POLS, sns.color_palette("deep", 4)))
print(raw.shape, sd.shape, t.shape)

# %% [markdown]
# ## 1. The raw rows
# **Why:** read the actual lines before any maths. One row should be one monitor on one day. Let us check that claim.

# %%
raw.head(4)

# %%
raw["day"] = pd.to_datetime(raw.Date_Local)
raw["site"] = raw.State_Code.astype(str) + "-" + raw.County_Code.astype(str) + "-" + raw.Site_Num.astype(str)
rep.result("file: rows", len(raw)); rep.result("file: sites", int(raw.site.nunique()))
rep.result("file: first_day", str(raw.day.min().date())); rep.result("file: last_day", str(raw.day.max().date()))
rep.result("file: site_days", len(sd))
per = raw.groupby(["site", "day"]).size()
rep.result("file: rows per site-day median", float(per.median())); rep.result("file: rows per site-day max", int(per.max()))
rep.result("file: share of rows that are repeats", float(1 - len(sd) / len(raw)))
print(f"{len(raw):,} rows, but only {len(sd):,} different monitor-days. A typical monitor-day appears {per.median():.0f} times.")

# %% [markdown]
# ## 2. How often is each monitor-day repeated?
# **Why:** if the same day appears several times and we split rows at random into "train" and "test", the test rows would have exact twins in the training part. Any score would then look too good. The fix used in this study: collapse each monitor-day to one row (the average of the repeats) before anything else.

# %%
vc = per.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(vc.index.astype(str), vc.values, color="#4c78a8"); ax.set_xlabel("rows in the file for one monitor-day"); ax.set_ylabel("monitor-days"); ax.set_yscale("log")
rep.fig(fig, "repeat_factor", f"{(per==4).mean()*100:.0f}% of monitor-days are written exactly 4 times (up to {per.max()} times). Only {len(sd):,} of {len(raw):,} rows are different days, so {(1-len(sd)/len(raw))*100:.0f}% of the file is repeats.", "1. The file")

# %% [markdown]
# **Where do repeats come from?** SO2 and CO have a second instrument at some monitors, and the file was built by joining the four gas tables, so every instrument pairing creates a new row. For NO2 and O3 the repeated rows carry the same number; for SO2 and CO they can differ a little. We average them.

# %%
g = raw.groupby(["site", "day"])
dif = pd.Series({p: float((g[p + "_Mean"].nunique() > 1).mean()) for p in POLS})
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(dif.index, dif.values * 100, color=[PC[p] for p in dif.index]); ax.set_ylabel("% of monitor-days whose repeats disagree")
for i, v in enumerate(dif.values): ax.text(i, v * 100 + 1, f"{v*100:.1f}%", ha="center")
rep.fig(fig, "repeats_disagree", f"Repeats carry the same number for NO2 ({dif['NO2']*100:.1f}% disagree) and O3 ({dif['O3']*100:.1f}%) but not for SO2 ({dif['SO2']*100:.0f}%) and CO ({dif['CO']*100:.0f}%), which have a second instrument at some monitors. Averaging the repeats is the simple fix.", "1. The file")
for p in POLS: rep.result(f"repeats disagree {p} (%)", float(dif[p] * 100))
del raw, g

# %% [markdown]
# ## 3. Rows per year
# **Why:** the number of monitor-days per year tells us whether the network stayed the same size. If it grew, any total or plain average mixes "more places measured" with "air changed".

# %%
sd["year"] = sd.day.dt.year
yr = sd.groupby("year").size()
fig, ax = plt.subplots(figsize=(9, 3.6))
ax.bar(yr.index, yr.values, color="#4c78a8"); ax.set_ylabel("monitor-days"); ax.set_xlabel("year")
rep.fig(fig, "site_days_per_year", f"Monitor-days per year ran from {yr.min():,} ({yr.idxmin()}) to {yr.max():,} ({yr.idxmax()}); the file stops on {sd.day.max().date()}, so {sd.day.max().year} is a part year ({yr.iloc[-1]:,} monitor-days).", "2. The network")
rep.result("file: last year is part year", int(yr.index[-1]))

# %% [markdown]
# ## 4. How many monitors run each year?
# **Why:** this is the churn we worry about. A month counts for a monitor only if it reported on at least 20 days (our coverage rule, written in `src/data.py`), so a month with a few stray days does not count.

# %%
g_ = good(t); g_["year"] = g_.month.dt.year
ny = g_.groupby(["year", "pol"]).site.nunique().unstack()
fig, ax = plt.subplots(figsize=(9, 3.8))
for p in POLS: ax.plot(ny.index, ny[p], marker="o", ms=3, label=p, alpha=.8)
ax.set_ylabel("monitors with at least one good month"); ax.set_xlabel("year"); ax.legend(ncol=4)
rep.fig(fig, "sites_per_year", f"The number of working monitors moved between {ny.min().min()} and {ny.max().max()} over the years (lowest in {ny.min(axis=1).idxmin()}, highest in {ny.max(axis=1).idxmax()}). The same 204 monitors never run all the time, so a plain yearly average compares different sets of places.", "2. The network")
same = all(g_[g_.pol == p].groupby("site").size().index.equals(g_[g_.pol == "NO2"].groupby("site").size().index) for p in POLS)
rep.result("network: all four gases share the same monitors", bool(same))
rep.result("network: monitors in file", int(t.site.nunique()))
rep.result("network: min monitors in a year", int(ny.min().min())); rep.result("network: max monitors in a year", int(ny.max().max()))

# %% [markdown]
# ## 5. Each monitor's life as a timeline
# **Why:** one picture of who was on when. Every row is one monitor (NO2 shown; the four gases share the same monitors in this file), every column a month, dark means it passed the 20-day rule.

# %%
pres = g_[g_.pol == "NO2"].assign(v1=1).pivot_table(index="site", columns="month", values="v1")
first = pres.apply(lambda r: r.first_valid_index(), axis=1); order = first.sort_values().index
pres = pres.loc[order]
fig, ax = plt.subplots(figsize=(10, 4.8))
ax.imshow(pres.notna().values, aspect="auto", cmap="Greys", interpolation="nearest", extent=[0, pres.shape[1], pres.shape[0], 0])
ticks = [i for i, m in enumerate(pres.columns) if m.month == 1 and m.year % 2 == 0]
ax.set_xticks(ticks); ax.set_xticklabels([pres.columns[i].year for i in ticks]); ax.set_ylabel("204 monitors, sorted by first month"); ax.grid(False)
span = pres.notna().sum(axis=1); late = int((first > pd.Timestamp("2005-01-01")).sum()); early_end = int((pres.apply(lambda r: r.last_valid_index(), axis=1) < pd.Timestamp("2013-12-01")).sum())
rep.fig(fig, "monitor_timeline", f"{late} of {len(pres)} monitors start after January 2005 and {early_end} stop before the end of 2013. The median monitor has {int(span.median())} good months out of {pres.shape[1]}.", "2. The network")
rep.result("network: monitors starting after 2005", late); rep.result("network: monitors that stop before 2014", early_end)
rep.result("network: median good months per monitor", float(span.median()))

# %% [markdown]
# **A second kind of churn: monitors that only run part of the year.** The timeline shows blocks where a monitor is dark for the same months every year. For these, a plain average of "whoever reported" mixes in a different set of monitors in summer and in winter, which also distorts the season. We count them with a simple rule: over its whole life a monitor reports in at least 80% of the years for some calendar months and at most 30% for others.

# %%
cal = g_[g_.pol == "NO2"].assign(m=lambda d: d.month.dt.month, y=lambda d: d.month.dt.year).groupby(["site", "m"]).y.nunique().unstack().reindex(columns=range(1, 13)).fillna(0)
yrs = g_[g_.pol == "NO2"].assign(y=lambda d: d.month.dt.year).groupby("site").y.nunique()
cov_ = cal.div(yrs, axis=0); okr = yrs >= 4
seas = cov_[okr & (cov_.max(axis=1) >= .8) & (cov_.min(axis=1) <= .3)]
fig, ax = plt.subplots(figsize=(8, 4.2))
sns.heatmap(seas.sort_values(7, ascending=False) * 100, cmap="Greys", vmin=0, vmax=100, ax=ax, cbar_kws={"label": "% of its years with a good month"}, yticklabels=False); ax.set_xlabel("calendar month"); ax.set_ylabel(f"{len(seas)} part-year monitors"); ax.grid(False)
wm = seas.mean(); on = [int(i) for i in wm.index[wm >= .5]]
rep.fig(fig, "part_year_monitors", f"{len(seas)} of {int(okr.sum())} monitors with 4 or more years of record run only part of the year; on average they report in calendar months {on[0] if on else '?'} to {on[-1] if on else '?'} and are dark in the rest. Their numbers enter plain monthly averages in some seasons only.", "2. The network")
rep.result("network: part-year monitors", int(len(seas))); rep.result("network: monitors with 4+ years", int(okr.sum()))

# %% [markdown]
# ## 6. How many days make a month?
# **Why:** to justify the 20-day rule. If most monitor-months have 28 or more days, a cut at 20 only removes clearly thin months.

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
d_ = t[t.pol == "NO2"].days
ax.hist(d_, bins=np.arange(0.5, 32.5, 1), color="#4c78a8"); ax.axvline(MIN_DAYS - .5, color="crimson", ls="--", label=f"cut at {MIN_DAYS} days"); ax.set_xlabel("days reported in a monitor-month"); ax.set_ylabel("monitor-months"); ax.legend()
rep.fig(fig, "days_per_month", f"{(d_>=MIN_DAYS).mean()*100:.1f}% of monitor-months have at least {MIN_DAYS} days, so the rule drops only {(d_<MIN_DAYS).sum():,} thin months out of {len(d_):,}.", "2. The network")
rep.result("coverage: share of monitor-months kept", float((d_ >= MIN_DAYS).mean())); rep.result("coverage: monitor-months kept", int((d_ >= MIN_DAYS).sum()))

# %% [markdown]
# ## 7. What the daily numbers look like
# **Why:** units, ranges and odd values. Four panels, one per gas, each on its own scale.

# %%
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4))
for a, p in zip(ax, POLS):
    v = sd[p].dropna(); a.hist(v.clip(upper=v.quantile(.995)), bins=60, color=PC[p]); a.set_title(f"{p} daily mean ({UNITS[p]})"); a.set_yscale("log")
meds = {p: float(sd[p].median()) for p in POLS}
rep.fig(fig, "daily_distributions", "Medians of the daily mean: " + ", ".join(f"{p} {meds[p]:.3g} {UNITS[p]}" for p in POLS) + ". All four are bunched near zero with a long tail of dirty days (axis cut at the 99.5th percentile, counts on a log axis).", "3. The numbers")
for p in POLS: rep.result(f"daily median {p}", meds[p])

# %% [markdown]
# **Negative readings.** An air instrument measures a tiny signal minus a baseline, so a clean day can come out slightly below zero. These are real instrument noise, not typing errors. We cannot take a log of them, so before logs every monthly mean is lifted to a small floor (the 1st percentile of positive monthly values, saved in the results).

# %%
neg = pd.Series({p: float((sd[p] < 0).mean() * 100) for p in POLS})
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(neg.index, neg.values, color=[PC[p] for p in neg.index]); ax.set_ylabel("% of daily means below zero")
for i, v in enumerate(neg.values): ax.text(i, v + .05, f"{v:.2f}%", ha="center")
rep.fig(fig, "negative_values", f"SO2 has the most negative daily means ({neg['SO2']:.2f}%), then CO ({neg['CO']:.2f}%); O3 has {neg['O3']:.2f}%. They are instrument noise around a clean zero, so before logs we lift values to a small floor.", "3. The numbers")
for p in POLS: rep.result(f"negative daily means {p} (%)", float(neg[p]))

# %% [markdown]
# ## 8. Cities and states
# **Why:** the study speaks about cities, so how many monitors does a city really have? The file has a place called "Not in a city" for 31 monitors; we give those a name from their county so they stay separate.

# %%
cs = t.drop_duplicates("site").groupby("city").size()
vc2 = cs.value_counts().sort_index()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].bar(vc2.index.astype(str), vc2.values, color="#4c78a8"); ax[0].set_xlabel("monitors in the city"); ax[0].set_ylabel("cities")
st = t.drop_duplicates("site").groupby("State").size().sort_values(ascending=False).head(12)
ax[1].barh(st.index[::-1], st.values[::-1], color="#4c78a8"); ax[1].set_xlabel("monitors in the state (top 12)")
rep.fig(fig, "cities_and_states", f"{(cs==1).sum()} of {len(cs)} cities have a single monitor and only {(cs>=2).sum()} have two or more, so for most cities a 'city trend' is one monitor's trend. {st.index[0]} has the most monitors ({st.iloc[0]}).", "4. Places")
rep.result("places: cities", int(len(cs))); rep.result("places: single-monitor cities", int((cs == 1).sum())); rep.result("places: multi-monitor cities", int((cs >= 2).sum())); rep.result("places: states", int(t.State.nunique()))

# %% [markdown]
# ## 9. How long does a monitor's record run, and how full is it?
# **Why:** forecasting needs history. A monitor with 20 good months cannot show a yearly pattern.

# %%
mm = g_[g_.pol == "NO2"].groupby("site").month.agg(["min", "max", "count"])
mm["span"] = (mm["max"].dt.year - mm["min"].dt.year) * 12 + mm["max"].dt.month - mm["min"].dt.month + 1; mm["fill"] = mm["count"] / mm.span
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(mm["count"], bins=30, color="#4c78a8"); ax[0].set_xlabel("good months for a monitor"); ax[0].set_ylabel("monitors")
ax[1].hist(mm.fill, bins=20, color="#59a14f"); ax[1].set_xlabel("share of months filled between its first and last month")
rep.fig(fig, "record_length", f"The typical monitor has {int(mm['count'].median())} good months (range {mm['count'].min()} to {mm['count'].max()}), and between its first and last month it fills {mm.fill.median()*100:.0f}% of the months.", "4. Places")
rep.result("record: median good months", float(mm["count"].median())); rep.result("record: monitors with at least 60 good months", int((mm["count"] >= 60).sum()))

# %% [markdown]
# ## 10. What is sealed
# The last months of the file (from `2014-01-01` to the end) are the **final exam**. Notebooks 1 and 2 are written so they only load months before that date. Notebook 3 opens the exam once, with a model and settings picked in notebook 2.

# %%
ex_months = int(t[t.month >= EXAM_START].month.nunique())
dv_months = int(t[t.month < EXAM_START].month.nunique())
rep.result("split: development months", dv_months); rep.result("split: exam months", ex_months)
print(f"development: {dv_months} months (2000-01 to 2013-12). sealed exam: {ex_months} months (2014-01 to 2016-05).")
