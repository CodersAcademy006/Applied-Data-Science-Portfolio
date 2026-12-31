# %% [markdown]
# # Jena weather, part 1: daily and yearly cycles, slow trends, and seven written-down guesses
#
# Before building any forecast I want to know how much of each variable is just the calendar (sun up in the morning, warm summers), how fast the leftover surprises fade, and whether the climate in the file drifts over 20 years. I only use years before the first validation fold (everything before 25 May 2020) so nothing here peeks at the later test years.
#
# **Words used here**
# * **Anomaly**: a reading minus what the calendar predicts for that hour and day of year ("it is 4 C warmer than a normal 3 pm in June"). The calendar average is fitted with smooth waves (see `src/jw.py`).
# * **Autocorrelation**: how strongly an anomaly now predicts the anomaly some hours later (1 means identical, 0 means unrelated).
# * **E-folding time**: the number of hours until that autocorrelation falls to 0.37 (1/e). A short time means the surprises fade fast, so there is little to predict far ahead.
#
# ## Seven guesses, written before looking
# Each guess has a threshold; verdicts are computed further down.
# * **H1** Persistence is worse at 12 hours than at 24 hours for temperature (the day-night swing makes "same as now" wrong half a day later): MAE at 12 h at least 1.3 times MAE at 24 h.
# * **H2** Pressure anomalies fade slowest of the six variables and wind speed fastest.
# * **H3** The yearly mean temperature rises by at least 0.3 C per decade over 2004 to 2019.
# * **H4** The calendar alone explains more than 60% of the variance of temperature and more than 50% of sunlight, and less than 5% of pressure and of wind speed.
# * **H5** Temperature anomalies last longer in winter than in summer.
# * **H6** The chance of rain in the next 6 hours at least doubles after a pressure fall of 2 mbar or more in the last 3 hours.
# * **H7** Specific humidity anomalies last longer than relative humidity anomalies (relative humidity swings with the daily temperature cycle).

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
sns.set_palette("deep")
plt.rcParams["figure.constrained_layout.use"] = True          # keeps titles and axis labels of neighbouring panels apart
rep = Report(jw.OUT_DIR)
H = jw.load(); D = H[H.index < pd.Timestamp(jw.FOLDS["A"][0])].copy()      # development years only
clim = jw.Clim(D, np.ones(len(D), bool)); CL = clim.at(D.index); AN = D[jw.VARS] - CL
S = D.index.month.map(jw.SEASON_OF).values
LAB = {"T": "temperature (C)", "p": "pressure (mbar)", "rh": "humidity (%)", "sh": "specific humidity (g/kg)", "wv": "wind speed (m/s)", "SWDR": "sunlight (W/m2)"}
print(D.shape, D.index[[0, -1]])

# %% [markdown]
# ## 1. The daily and yearly rhythm

# %%
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
for ax, v, cm in zip(axs, ["T", "SWDR"], ["coolwarm", "YlOrRd"]):
    m = D[v].groupby([D.index.hour, D.index.month]).mean().unstack(); sns.heatmap(m, cmap=cm, ax=ax, cbar_kws={"label": LAB[v]}); ax.set_xlabel("month"); ax.set_ylabel("hour of day"); ax.set_title(LAB[v])
mT = D["T"].groupby([D.index.hour, D.index.month]).mean().unstack(); mS = D["SWDR"].groupby([D.index.hour, D.index.month]).mean().unstack()
rep.fig(fig, "hour_month_heatmaps", f"Temperature averages {mT.min().min():.1f} C at its coldest hour-month cell (month {mT.min().idxmin()}, hour {mT.min(axis=1).idxmin() if False else mT.idxmin().loc[mT.min().idxmin()]}) and {mT.max().max():.1f} C at its warmest (month {mT.max().idxmax()}, hour {mT.idxmax().loc[mT.max().idxmax()]}). Sunlight peaks at {mS.max().max():.0f} W/m2 (month {mS.max().idxmax()}) but only {mS[12].max():.0f} W/m2 at its best hour in December: the sun-driven cycle is far stronger in summer.", "1. Rhythms")

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for v, ax in zip(["T", "rh", "wv"], axs):
    for s in jw.SEASONS:
        m = D.loc[S == s, v].groupby(D.index[S == s].hour).mean(); ax.plot(m.index, m.values, label=s, marker="o", ms=3)
    ax.set_xlabel("hour of day"); ax.set_title(LAB[v]); ax.legend(fontsize=8)
swing = {s: float(D.loc[S == s, "T"].groupby(D.index[S == s].hour).mean().pipe(lambda m: m.max() - m.min())) for s in jw.SEASONS}
rhm = D["rh"].groupby(D.index.hour).mean(); wvm = D["wv"].groupby(D.index.hour).mean()
rep.fig(fig, "daily_cycle_by_season", f"The day-night swing in temperature is {swing['JJA']:.1f} C in summer and {swing['DJF']:.1f} C in winter. Relative humidity is highest at hour {rhm.idxmax()} and lowest at hour {rhm.idxmin()}, wind speed peaks at hour {wvm.idxmax()} and is lowest at hour {wvm.idxmin()} (hours on the station clock).", "1. Rhythms")
rep.result("T day-night swing summer (C)", round(swing["JJA"], 2)); rep.result("T day-night swing winter (C)", round(swing["DJF"], 2))

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for ax, v in zip(axs, ["T", "p"]):
    g = D[v].groupby(D.index.month); ax.plot(g.mean().index, g.mean().values, marker="o"); ax.fill_between(g.mean().index, g.quantile(.1).values, g.quantile(.9).values, alpha=.2); ax.set_xlabel("month"); ax.set_title(LAB[v] + ", mean and 10 to 90% band")
gT = D["T"].groupby(D.index.month); gp = D["p"].groupby(D.index.month)
rep.fig(fig, "annual_cycle", f"Mean temperature goes from {gT.mean().min():.1f} C (month {gT.mean().idxmin()}) to {gT.mean().max():.1f} C (month {gT.mean().idxmax()}), a {gT.mean().max()-gT.mean().min():.1f} C yearly swing. Pressure barely has a seasonal mean (range {gp.mean().max()-gp.mean().min():.1f} mbar) but its spread within a month is wider in winter ({(gp.quantile(.9)-gp.quantile(.1)).max():.0f} mbar from 10% to 90% in the stormiest month).", "1. Rhythms")

# %% [markdown]
# ## 2. Slow drift over 20 years
# A forecast rule built from old years (the calendar average) only keeps working if the climate and the instruments stay put.

# %%
Y = D.loc[(D.index.year >= 2004) & (D.index.year <= 2019)]
ym = Y[jw.VARS].groupby(Y.index.year).mean()
sl = {v: float(np.polyfit(ym.index, ym[v], 1)[0] * 10) for v in jw.VARS}
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.plot(ym.index, ym["T"], marker="o"); ax.plot(ym.index, np.polyval(np.polyfit(ym.index, ym["T"], 1), ym.index), "--", color="#e45756", label=f"trend {sl['T']:+.2f} C per decade")
ax.set_ylabel("mean temperature (C)"); ax.legend(); ax.set_title("Yearly mean temperature, 2004 to 2019")
rep.fig(fig, "yearly_temperature", f"Yearly mean temperature goes from {ym['T'].iloc[0]:.1f} C (2004) to {ym['T'].iloc[-1]:.1f} C (2019) with a fitted trend of {sl['T']:+.2f} C per decade; the warmest year is {ym['T'].idxmax()} ({ym['T'].max():.1f} C) and the coldest {ym['T'].idxmin()} ({ym['T'].min():.1f} C). The yearly means have a spread of {ym['T'].std():.1f} C (standard deviation), so the trend sits on top of big year-to-year swings.", "2. Drift")
rep.result("temperature trend (C per decade, 2004-2019)", round(sl["T"], 3))

# %%
fig, axs = plt.subplots(2, 3, figsize=(12, 5.8), layout="constrained")
for ax, v in zip(axs.ravel(), jw.VARS):
    ax.plot(ym.index, ym[v], marker="o", ms=4); ax.set_title(f"{LAB[v]}: {sl[v]:+.2f} per decade", fontsize=9); ax.tick_params(labelsize=8)
fig.suptitle("Yearly mean of each variable")
rep.fig(fig, "yearly_means_all", "Change per decade in the yearly mean, fitted over 2004 to 2019: " + "; ".join(f"{v} {sl[v]:+.2f}" for v in jw.VARS) + f". In units of the year-to-year spread, temperature moves {sl['T']*1.6/ym['T'].std():+.1f} spreads over the 16 years and pressure {sl['p']*1.6/ym['p'].std():+.1f}.", "2. Drift")

# %%
early = D.index.year <= 2009
c_early = jw.Clim(D, early); ce = c_early.at(D.index)
bias = (D["T"] - ce["T"]).groupby(D.index.year).mean(); bias_h = (D["rh"] - ce["rh"]).groupby(D.index.year).mean()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
axs[0].bar(bias.index, bias.values, color=["#4c78a8" if y <= 2009 else "#e45756" for y in bias.index]); axs[0].set_title("T: mean gap to the 2004-2009 calendar average (C)")
axs[1].bar(bias_h.index, bias_h.values, color=["#4c78a8" if y <= 2009 else "#e45756" for y in bias_h.index]); axs[1].set_title("humidity: mean gap (points)")
for a in axs: a.tick_params(axis="x", rotation=60)
rep.fig(fig, "stale_calendar", f"A calendar average fitted on 2004 to 2009 is {bias.loc[2015:2019].mean():+.2f} C too cold on average for 2015 to 2019 (blue bars are the years it was fitted on, red are later years). This is why the study refits the calendar average on the training years of every fold and then shifts it by the average anomaly of the last 365 training days (the refresh, see notebook 02).", "2. Drift")
rep.result("stale calendar bias 2015-2019 (C)", round(float(bias.loc[2015:2019].mean()), 3))

# %% [markdown]
# ## 3. How much is the calendar, and how fast do surprises fade?

# %%
r2 = pd.DataFrame({s: {v: 1 - AN.loc[S == s, v].var() / D.loc[S == s, v].var() for v in jw.VARS} for s in jw.SEASONS})
r2["all year"] = {v: 1 - AN[v].var() / D[v].var() for v in jw.VARS}
fig, ax = plt.subplots(figsize=(7, 4)); sns.heatmap(r2 * 100, annot=(r2 * 100).round().astype(int), fmt="d", cmap="Blues", ax=ax, cbar_kws={"label": "% of variance the calendar explains"}); ax.set_title("How much is just the calendar")
top, bot = r2["all year"].idxmax(), r2["all year"].idxmin()
rep.fig(fig, "calendar_variance_share", f"The calendar explains {100*r2.loc['SWDR','all year']:.0f}% of sunlight variance and {100*r2.loc['T','all year']:.0f}% of temperature, but only {100*r2.loc['p','all year']:.1f}% of pressure and {100*r2.loc['wv','all year']:.1f}% of wind speed. Within a season the share for temperature drops to {100*r2.loc['T', jw.SEASONS].min():.0f}% to {100*r2.loc['T', jw.SEASONS].max():.0f}%, because the yearly swing no longer helps.", "3. Fading")
for v in jw.VARS: rep.result(f"calendar share {v} (%)", round(100 * float(r2.loc[v, "all year"]), 1))

# %%
LAGS = [1, 2, 3, 6, 9, 12, 18, 24, 36, 48, 72, 96, 120, 144, 168]
def acf(a, lags, mask=None):
    out = []
    for L in lags:
        x, y = a[:-L], a[L:]; ok = np.isfinite(x) & np.isfinite(y)
        if mask is not None: ok &= mask[:-L]
        out.append(np.corrcoef(x[ok], y[ok])[0, 1])
    return np.array(out)
def efold(ac, lags):
    for i in range(len(lags)):
        if ac[i] < 1 / np.e:
            if i == 0: return float(lags[0])
            return float(np.interp(1 / np.e, [ac[i], ac[i - 1]], [lags[i], lags[i - 1]]))
    return np.inf
ac_all = {v: acf(AN[v].values, LAGS) for v in jw.VARS}
fig, ax = plt.subplots(figsize=(8, 4.3))
for v in jw.VARS: ax.plot(LAGS, ac_all[v], marker="o", ms=3, label=v)
ax.axhline(1 / np.e, color="grey", ls="--", lw=1); ax.set_xscale("log"); ax.set_xticks(LAGS); ax.set_xticklabels(LAGS, fontsize=7); ax.set_xlabel("hours later"); ax.set_ylabel("autocorrelation of anomalies"); ax.legend(ncol=3, fontsize=8); ax.set_title("How long an anomaly lasts")
ef = {v: efold(ac_all[v], LAGS) for v in jw.VARS}
fmt = lambda x: "more than 168" if not np.isfinite(x) else f"{x:.0f}"
rep.fig(fig, "anomaly_autocorrelation", "Hours until an anomaly has faded to 37% of its strength: " + ", ".join(f"{v} {fmt(ef[v])}" for v in sorted(jw.VARS, key=lambda k: ef[k])) + ". The slowest to fade is " + max(ef, key=ef.get) + " and the fastest is " + min(ef, key=ef.get) + ".", "3. Fading")
for v in jw.VARS: rep.result(f"e-folding time {v} (hours)", ef[v] if np.isfinite(ef[v]) else 999)

# %%
EF = pd.DataFrame({s: {v: efold(acf(AN[v].values, LAGS, S == s), LAGS) for v in jw.VARS} for s in jw.SEASONS})
fig, ax = plt.subplots(figsize=(6.5, 4)); sns.heatmap(EF.replace(np.inf, 200), annot=EF.replace(np.inf, 200).round(0), fmt="", cmap="viridis", ax=ax, cbar_kws={"label": "hours (200 = beyond 168)"}); ax.set_title("E-folding time by season")
rep.fig(fig, "efold_by_season", f"Temperature anomalies last {EF.loc['T','DJF']:.0f} h in winter and {EF.loc['T','JJA']:.0f} h in summer; pressure anomalies last {EF.loc['p'].min():.0f} to {EF.loc['p'].max():.0f} h across seasons, wind speed {EF.loc['wv'].min():.0f} to {EF.loc['wv'].max():.0f} h.", "3. Fading")

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.8)); sd = pd.DataFrame({s: AN.loc[S == s].std() / D[jw.VARS].std() for s in jw.SEASONS}).T
sd.plot.bar(ax=ax, width=.8); ax.set_ylabel("anomaly spread / overall spread"); ax.tick_params(axis="x", rotation=0); ax.legend(ncol=3, fontsize=8); ax.set_title("How big are the surprises, by season")
rep.fig(fig, "anomaly_size_by_season", f"Surprises are largest in {sd['p'].idxmax()} for pressure ({sd['p'].max():.2f} of its overall spread) and smallest in {sd['p'].idxmin()} ({sd['p'].min():.2f}); for sunlight the anomaly spread goes from {sd['SWDR'].min():.2f} ({sd['SWDR'].idxmin()}) to {sd['SWDR'].max():.2f} ({sd['SWDR'].idxmax()}) of its spread.", "3. Fading")

# %%
cm = AN.corr()
fig, ax = plt.subplots(figsize=(5.2, 4.4)); sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax); ax.set_title("Anomalies move together (same hour)")
offd = cm.where(~np.eye(len(cm), dtype=bool)).stack(); a, b = offd.abs().idxmax()
rep.fig(fig, "anomaly_correlation", f"The strongest link between two anomalies is {a} with {b} ({cm.loc[a,b]:+.2f}); the weakest is {offd.abs().idxmin()[0]} with {offd.abs().idxmin()[1]} ({cm.loc[offd.abs().idxmin()]:+.2f}). Linked variables are the reason a model that looks at all six can beat one that looks only at the variable it forecasts.", "3. Fading")

# %% [markdown]
# ## 4. Wind and rain

# %%
wd = (np.rad2deg(np.arctan2(-D["u"], -D["v"])) % 360).dropna(); wsp = np.hypot(D["u"], D["v"])
sector = ((wd + 11.25) // 22.5 % 16).astype(int); share = sector.value_counts(normalize=True).sort_index() * 100
fig = plt.figure(figsize=(10, 4)); ax = fig.add_subplot(1, 2, 1, projection="polar"); ax.set_theta_zero_location("N"); ax.set_theta_direction(-1)
ax.bar(np.deg2rad(share.index * 22.5), share.values, width=np.deg2rad(20), color="#4c78a8"); ax.set_title("Where the wind comes from (%)", fontsize=10)
ax2 = fig.add_subplot(1, 2, 2)
for s in jw.SEASONS: ax2.hist(D.loc[S == s, "wv"].dropna(), bins=np.arange(0, 12, .5), histtype="step", density=True, label=s)
ax2.set_xlabel("hourly wind speed (m/s)"); ax2.legend(fontsize=8); ax2.set_title("Wind speed by season")
names = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
rep.fig(fig, "wind_rose_and_speed", f"The wind comes most often from {names[int(share.idxmax())]} ({share.max():.0f}% of hours) and least from {names[int(share.idxmin())]} ({share.min():.0f}%). The median hourly speed is {D['wv'].median():.1f} m/s overall, {D.loc[S=='DJF','wv'].median():.1f} in winter and {D.loc[S=='JJA','wv'].median():.1f} in summer.", "4. Wind and rain")

# %%
rn = (D["rain"] >= 0.1).astype(float).where(D["rain"].notna())
fig, axs = plt.subplots(1, 2, figsize=(11, 3.5)); rn.groupby(D.index.month).mean().mul(100).plot.bar(ax=axs[0], color="#4c78a8"); axs[0].set_ylabel("hours with rain (%)"); axs[0].set_xlabel("month"); axs[0].tick_params(axis="x", rotation=0)
rn.groupby(D.index.hour).mean().mul(100).plot.bar(ax=axs[1], color="#54a24b"); axs[1].set_xlabel("hour of day"); axs[1].tick_params(axis="x", labelsize=7, rotation=0)
rm = rn.groupby(D.index.month).mean() * 100
rep.fig(fig, "rain_frequency", f"{100*rn.mean():.1f}% of hours have at least 0.1 mm of rain. The wettest month by frequency is month {rm.idxmax()} ({rm.max():.1f}% of hours) and the driest month {rm.idxmin()} ({rm.min():.1f}%).", "4. Wind and rain")
rep.result("share of hours with rain (%)", round(100 * float(rn.mean()), 2))

# %%
fut = pd.concat([rn.shift(-k) for k in range(1, 7)], axis=1).max(axis=1).where(pd.concat([rn.shift(-k) for k in range(1, 7)], axis=1).notna().all(axis=1))
dp = D["p"] - D["p"].shift(3)
bins = [-20, -4, -2, -1, 0, 1, 2, 4, 20]; cut = pd.cut(dp, bins)
tab = fut.groupby(cut).agg(["mean", "count"]); tab["mean"] *= 100
fig, ax = plt.subplots(figsize=(8, 3.7)); ax.bar(range(len(tab)), tab["mean"], color="#4c78a8"); ax.set_xticks(range(len(tab))); ax.set_xticklabels([str(i) for i in tab.index], rotation=30, fontsize=8)
ax.axhline(100 * fut.mean(), color="#e45756", ls="--", label="all hours"); ax.set_xlabel("pressure change over the last 3 hours (mbar)"); ax.set_ylabel("rain in next 6 hours (%)"); ax.legend(); ax.set_title("Falling pressure and rain")
fall = float(fut[dp <= -2].mean()); base = float(fut.mean())
rep.fig(fig, "pressure_fall_and_rain", f"After a pressure fall of 2 mbar or more in 3 hours, rain follows within 6 hours in {100*fall:.1f}% of cases against {100*base:.1f}% overall (ratio {fall/base:.2f}). After a rise of 2 mbar or more it is {100*float(fut[dp>=2].mean()):.1f}%.", "4. Wind and rain")

# %% [markdown]
# ## 5. Verdicts

# %%
x24 = (D["T"] - D["T"].shift(24)).abs(); x12 = (D["T"] - D["T"].shift(12)).abs()
ok = x24.notna() & x12.notna(); m12, m24 = float(x12[ok].mean()), float(x24[ok].mean())
verdict("H1", m12 / m24 >= 1.3, f"persistence MAE for temperature is {m12:.2f} C at 12 h and {m24:.2f} C at 24 h (ratio {m12/m24:.2f}, needed 1.3).")
verdict("H2", max(ef, key=ef.get) == "p" and min(ef, key=ef.get) == "wv", f"slowest to fade is {max(ef, key=ef.get)} ({fmt(ef[max(ef, key=ef.get)])} h) and fastest is {min(ef, key=ef.get)} ({ef[min(ef, key=ef.get)]:.0f} h); pressure takes {fmt(ef['p'])} h and wind {ef['wv']:.0f} h.")
verdict("H3", sl["T"] >= 0.3, f"the fitted trend is {sl['T']:+.2f} C per decade over 2004 to 2019 (needed 0.3).")
okh4 = r2.loc["T", "all year"] > .6 and r2.loc["SWDR", "all year"] > .5 and r2.loc["p", "all year"] < .05 and r2.loc["wv", "all year"] < .05
verdict("H4", okh4, f"calendar share: temperature {100*r2.loc['T','all year']:.0f}%, sunlight {100*r2.loc['SWDR','all year']:.0f}%, pressure {100*r2.loc['p','all year']:.1f}%, wind {100*r2.loc['wv','all year']:.1f}%.")
verdict("H5", EF.loc["T", "DJF"] > EF.loc["T", "JJA"], f"temperature anomalies last {EF.loc['T','DJF']:.0f} h in winter and {EF.loc['T','JJA']:.0f} h in summer.")
verdict("H6", fall / base >= 2, f"rain within 6 hours follows a 2 mbar fall in {100*fall:.1f}% of cases against {100*base:.1f}% overall (ratio {fall/base:.2f}, needed 2).")
verdict("H7", ef["sh"] > ef["rh"], f"e-folding time is {fmt(ef['sh'])} h for specific humidity and {fmt(ef['rh'])} h for relative humidity.")
res = {"H1": m12 / m24 >= 1.3, "H2": max(ef, key=ef.get) == "p" and min(ef, key=ef.get) == "wv", "H3": sl["T"] >= .3, "H4": bool(okh4), "H5": bool(EF.loc["T", "DJF"] > EF.loc["T", "JJA"]), "H6": bool(fall / base >= 2), "H7": bool(ef["sh"] > ef["rh"])}
rep.result("notebook 01 guesses confirmed", f"{sum(res.values())} of 7 ({', '.join(k for k, v in res.items() if not v) or 'none'} rejected)")
print(res)
