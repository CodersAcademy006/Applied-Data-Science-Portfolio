# %% [markdown]
# # Household power, part 1: the rhythms of a home, and the days that break them
#
# Part 0 settled what a measured day is. Now I look for repeating patterns, because a forecast can only be as good as the patterns it knows. A home that lives by the clock (work, school, weekend, winter, summer holiday) repeats itself. The days that break the pattern are the ones forecasts get wrong, so I find them here and look at them one by one.
#
# **How this notebook works**
# 1. **Take the series apart.** Split daily energy into a slow trend, a weekly pattern and a leftover (the *remainder*). The remainder is what no calendar explains.
# 2. **Autocorrelation.** How much does today look like yesterday, last week, last year?
# 3. **Nine guesses, written down before I test them**, each with a verdict computed from the data.
# 4. **Hour by weekday and hour by month.** When in the day does the home use power?
# 5. **Odd days.** Days whose remainder is far outside the usual spread, looked at hour by hour.
#
# **Words used here**
# * **Seasonality**: a pattern that repeats on a calendar rhythm (every week, every year).
# * **Trend**: the slow level underneath the repeating pattern.
# * **STL decomposition**: a method that splits a series into trend + seasonal + remainder. The "robust" version ignores odd days when it learns the pattern.
# * **Autocorrelation (ACF)**: the correlation between the series and itself shifted by some number of days (the lag). 1 means identical, 0 means unrelated.
# * **Partial autocorrelation (PACF)**: the same, after removing what shorter lags already explain.
# * **kWh**: kilowatt-hours, the energy a home uses; a day's total is what a bill counts.
#
# **Scope.** This part describes every measured day, including the last 180 that part 3 keeps sealed for the final exam. It only describes. No model setting, feature or threshold used later comes from these pictures; part 2 chooses everything on the development days alone.
#
# For the pictures that need an unbroken line (decomposition, autocorrelation) I fill the unknown days by straight-line interpolation. That filled copy is only used for those descriptive pictures. Tests and models use the real series with NaN left in.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from statsmodels.tsa.seasonal import STL
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from reportkit import Report, stage
from data import SMOKE, OUT_DIR, load_hourly, daily_frame, hourly_series, period_label, season, knob
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(OUT_DIR)
hourly = load_hourly(); daily = daily_frame(hourly); hs = hourly_series(hourly)
d = daily.copy(); ok = d.kwh.notna()
d["dow"] = d.index.dayofweek; d["month"] = d.index.month; d["year"] = d.index.year; d["season"] = season(d.index).values; d["period"] = period_label(d.index).values
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
filled = d.kwh.interpolate(limit_direction="both")        # descriptive pictures only
print(f"{ok.sum():,} measured days of {len(d):,}; daily energy: mean {d.kwh.mean():.1f} kWh, median {d.kwh.median():.1f}, max {d.kwh.max():.1f}")

# %% [markdown]
# ## 1. The whole series
# **Why:** one look at four years shows the level, the swings and the holes before any maths.

# %%
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(d.index, d.kwh, lw=.7, color="#4c78a8")
for s_, e_ in zip(d.index[~ok], d.index[~ok]):
    ax.axvspan(s_, e_ + pd.Timedelta(days=1), color="#c0504d", alpha=.35, lw=0)
ax.set_ylabel("energy per day (kWh)"); ax.set_title("Daily energy, red bands = unknown days (left empty)")
rep.fig(fig, "daily_series", f"Daily energy averages {d.kwh.mean():.1f} kWh and ranges from {d.kwh.min():.1f} to {d.kwh.max():.1f}. The {int((~ok).sum())} unknown days (red) are left empty; the longest run of unknown days is {int((~ok).astype(int).groupby(ok.cumsum()).sum().max())} days in a row.", "1. The shape of the series")

# %% [markdown]
# ## 2. Take it apart: trend, weekly pattern, remainder
# **Why:** if the weekly pattern is stable and the trend moves slowly, a forecast mostly has to carry the level forward and apply the weekly pattern. If the remainder is large, there is a limit on how good any forecast can be.

# %%
with stage("stl", 120):
    stl = STL(filled, period=7, seasonal=25, trend=91, robust=True).fit()
fig, ax = plt.subplots(4, 1, figsize=(11, 8.5), sharex=True)
for a, (nm, v) in zip(ax, [("observed (kWh/day)", filled), ("trend (slow level)", stl.trend), ("weekly pattern", stl.seasonal), ("remainder", stl.resid)]):
    a.plot(v.index, v.values, lw=.8); a.set_ylabel(nm, fontsize=9)
share_trend = 1 - np.var(stl.resid + stl.seasonal) / np.var(filled)
r_sd = float(stl.resid.std()); wk_amp = float(stl.seasonal.groupby(stl.seasonal.index.to_period("W")).apply(lambda x: x.max() - x.min()).median())
rep.fig(fig, "stl_decomposition", f"The slow trend swings between {stl.trend.min():.1f} and {stl.trend.max():.1f} kWh/day over the years, the weekly pattern moves a typical week by {wk_amp:.1f} kWh from its lowest to its highest day, and the leftover has a typical size (standard deviation) of {r_sd:.1f} kWh. The trend alone explains {100*(1-np.var(stl.seasonal+stl.resid)/np.var(filled)):.0f}% of the day-to-day variation.", "1. The shape of the series")
rep.result("remainder std after trend and weekly pattern (kWh)", round(r_sd, 2))

# %% [markdown]
# **Note 1.** The trend line has a yearly wave, which a weekly method cannot see by itself. A model with calendar-of-year information, or the value from a year ago, may help on top of the weekly rhythm. Part 2 tests that.

# %%
fig, ax = plt.subplots(figsize=(11, 4))
yr = filled.rolling(14, center=True, min_periods=7).mean()
for y_, g in yr.groupby(yr.index.year):
    ax.plot(g.index.dayofyear, g.values, label=str(y_), lw=1.3)
ax.set_xlabel("day of the year"); ax.set_ylabel("14-day average (kWh/day)"); ax.legend(title="year", ncol=5); ax.set_title("Each year laid over the same calendar")
peak_doy = yr.groupby(yr.index.dayofyear).mean().idxmax(); low_doy = yr.groupby(yr.index.dayofyear).mean().idxmin()
rep.fig(fig, "years_overlaid", f"The four years follow the same curve: on average the highest 14-day level falls around day {peak_doy} of the year ({(pd.Timestamp('2007-01-01')+pd.Timedelta(days=int(peak_doy)-1)).strftime('%d %b')}) and the lowest around day {low_doy} ({(pd.Timestamp('2007-01-01')+pd.Timedelta(days=int(low_doy)-1)).strftime('%d %b')}). The curves line up, so the same day last year is a candidate feature for the models.", "1. The shape of the series")

# %% [markdown]
# ## 3. How much does a day look like earlier days?
# **Why:** the autocorrelation chart says which past days carry information. A spike at lag 7 means "same weekday last week" helps. A slow fade means the level persists.

# %%
nlag = 40
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
plot_acf(filled, lags=nlag, ax=ax[0], zero=False); plot_pacf(filled, lags=nlag, ax=ax[1], zero=False, method="ywm")
ax[0].set_xlabel("lag (days)"); ax[1].set_xlabel("lag (days)")
from statsmodels.tsa.stattools import acf, pacf
a_ = acf(filled, nlags=nlag); p_ = pacf(filled, nlags=nlag, method="ywm")
rep.fig(fig, "acf_pacf", f"Today correlates {a_[1]:.2f} with yesterday, {a_[7]:.2f} with the same weekday last week and {a_[3]:.2f} with three days ago. After shorter lags are removed, the strongest partial link beyond lag 1 is at lag {int(np.argmax(np.abs(p_[2:])) + 2)} ({p_[int(np.argmax(np.abs(p_[2:])) + 2)]:.2f}).", "2. Memory of the series")
rep.result("autocorrelation lag 1", round(float(a_[1]), 3)); rep.result("autocorrelation lag 7", round(float(a_[7]), 3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
rem = pd.Series(stl.resid, index=d.index)
plot_acf(rem, lags=nlag, ax=ax[0], zero=False, title="Autocorrelation of the remainder")
ax[1].hist(rem, bins=60, color="#4c78a8"); ax[1].set_xlabel("remainder (kWh)"); ax[1].set_title("Size of the leftover")
ra = acf(rem, nlags=nlag)
rep.fig(fig, "remainder_acf", f"Once trend and weekly pattern are removed, the leftover still correlates {ra[1]:.2f} with the previous day's leftover and {ra[7]:.2f} at lag 7. A forecast that looks at the last few days can use that; the leftover has a standard deviation of {rem.std():.1f} kWh and its largest values reach {rem.abs().max():.1f} kWh.", "2. Memory of the series")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
pairs = pd.DataFrame({"today": d.kwh, "yesterday": d.kwh.shift(1), "last_week": d.kwh.shift(7)}).dropna()
ax[0].scatter(pairs.yesterday, pairs.today, s=5, alpha=.35); ax[0].set_xlabel("yesterday (kWh)"); ax[0].set_ylabel("today (kWh)")
ax[1].scatter(pairs.last_week, pairs.today, s=5, alpha=.35, color="C1"); ax[1].set_xlabel("same weekday last week (kWh)")
for a in ax: a.plot([0, 80], [0, 80], color="k", lw=.7)
c1, c7 = pairs.today.corr(pairs.yesterday), pairs.today.corr(pairs.last_week)
rep.fig(fig, "lag_scatter", f"Over {len(pairs):,} days where both values exist, today versus yesterday correlates {c1:.2f} and today versus the same weekday last week {c7:.2f}. The points spread widely around the diagonal, which shows that even the best simple rule will miss by several kWh.", "2. Memory of the series")

# %% [markdown]
# ## 4. Nine guesses, written down before testing
# I write each guess with the size of effect I expect, then test it. A guess is *confirmed* only when the data meets the stated size.
#
# * **H1.** Weekend days use at least 5% more than weekdays (the family is home).
# * **H2.** Winter (Dec to Feb) uses at least 20% more per day than summer (Jun to Aug).
# * **H3.** August is the lowest month: at least 15% below the July and September average, in most years (holidays away from home).
# * **H4.** The Christmas break (20 Dec to 5 Jan) uses at least 10% more per day than the other winter days (Dec 1 to Feb 28 outside the break).
# * **H5.** Yesterday predicts today (autocorrelation at lag 1 above 0.5) and the same weekday last week predicts better than three days ago (lag 7 above lag 3).
# * **H6.** There is no big trend: the three full calendar years 2007, 2008 and 2009 differ by less than 10% between the highest and lowest year.
# * **H7.** Unknown days are not spread evenly: they clump in a few months (a chi-square test against an even spread gives p below 0.01).
# * **H8.** On weekdays the busiest hour falls in the evening (18 to 22 h), and weekend mornings (7 to 11 h) use at least 10% more than weekday mornings.
# * **H9.** Voltage sags when the load is high: hourly voltage and hourly power have a negative rank correlation.

# %%
dk = d[ok]
wkend, wkday = dk[dk.dow >= 5].kwh, dk[dk.dow < 5].kwh
ratio1 = wkend.mean() / wkday.mean(); p1 = stats.mannwhitneyu(wkend, wkday).pvalue
verdict("H1 weekends use more", ratio1 >= 1.05 and p1 < .01, f"weekends average {wkend.mean():.1f} kWh and weekdays {wkday.mean():.1f} kWh, a ratio of {ratio1:.2f} (Mann-Whitney test p = {p1:.1e}).")
w_, s_ = dk[dk.month.isin([12, 1, 2])].kwh, dk[dk.month.isin([6, 7, 8])].kwh
ratio2 = w_.mean() / s_.mean(); p2 = stats.mannwhitneyu(w_, s_).pvalue
verdict("H2 winter above summer by 20%", ratio2 >= 1.2 and p2 < .01, f"winter averages {w_.mean():.1f} kWh and summer {s_.mean():.1f} kWh, a ratio of {ratio2:.2f} (p = {p2:.1e}).")
rows = []
for y_ in range(2007, 2011):
    g = dk[dk.year == y_].groupby("month").kwh.agg(["mean", "count"])
    if 8 in g.index and 7 in g.index and 9 in g.index and g.loc[8, "count"] >= 20:
        rows.append((y_, g.loc[8, "mean"] / ((g.loc[7, "mean"] + g.loc[9, "mean"]) / 2), int(g["mean"].idxmin())))
h3 = pd.DataFrame(rows, columns=["year", "Aug / avg(Jul, Sep)", "lowest month"]).set_index("year")
verdict("H3 August is the low month", int(((h3.iloc[:, 0] <= .85) & (h3["lowest month"] == 8)).sum()) > len(h3) / 2,
        "August compared with the average of July and September, per year: " + ", ".join(f"{y_}: {v:.2f} (lowest month {int(m_)})" for y_, v, m_ in h3.itertuples()) + ".")
brk = dk[dk.period.str.startswith("Christmas")].kwh
md = dk.index.month * 100 + dk.index.day
oth = dk[((dk.month.isin([12, 1, 2])) & ~dk.period.str.startswith("Christmas"))].kwh
ratio4 = brk.mean() / oth.mean(); p4 = stats.mannwhitneyu(brk, oth).pvalue
verdict("H4 Christmas break uses 10% more", ratio4 >= 1.1 and p4 < .01, f"break days average {brk.mean():.1f} kWh ({len(brk)} days) and other winter days {oth.mean():.1f} kWh, a ratio of {ratio4:.2f} (p = {p4:.1e}).")
verdict("H5 yesterday and last week predict today", a_[1] > .5 and a_[7] > a_[3], f"autocorrelation lag 1 = {a_[1]:.2f}, lag 3 = {a_[3]:.2f}, lag 7 = {a_[7]:.2f}.")
ym = dk[dk.year.isin([2007, 2008, 2009])].groupby("year").kwh.mean()
spread6 = ym.max() / ym.min() - 1
verdict("H6 no big trend across 2007-2009", spread6 < .10, "yearly means: " + ", ".join(f"{y_}: {v:.1f} kWh" for y_, v in ym.items()) + f"; highest is {100*spread6:.1f}% above lowest.")
unk = d[~ok]; cnt = unk.groupby("month").size().reindex(range(1, 13), fill_value=0)
exp_ = (d.groupby("month").size() / len(d) * len(unk)).reindex(range(1, 13))
chi = stats.chisquare(cnt, exp_); share_top = cnt.sort_values(ascending=False).head(2).sum() / cnt.sum()
verdict("H7 unknown days clump", chi.pvalue < .01, f"{len(unk)} unknown days; the two worst months hold {100*share_top:.0f}% of them (chi-square p = {chi.pvalue:.1e}).")
hs = hs.rename_axis(None); hh = pd.DataFrame({"kw": hs, "dow": hs.index.dayofweek, "hour": hs.index.hour, "month": hs.index.month})
prof = hh.groupby([hh.dow >= 5, "hour"]).kw.mean().unstack(0); prof.columns = ["weekday", "weekend"]
peak_wd = int(prof.weekday.idxmax()); morn = prof.loc[7:11].mean(); r8 = morn.weekend / morn.weekday
verdict("H8 weekday evening peak, livelier weekend mornings", 18 <= peak_wd <= 22 and r8 >= 1.1, f"the weekday peak hour is {peak_wd}:00; weekend mornings (7 to 11 h) average {morn.weekend:.2f} kW against {morn.weekday:.2f} kW on weekdays, a ratio of {r8:.2f}.")
vh = (hourly.volt_sum / hourly.n_obs).where(hourly.n_obs >= 45)
rv = pd.DataFrame({"kw": hs, "v": vh}).dropna(); rho, p9 = stats.spearmanr(rv.kw, rv.v)
verdict("H9 voltage sags under load", rho < 0 and p9 < .01, f"Spearman correlation between hourly power and hourly voltage is {rho:.2f} over {len(rv):,} hours (p = {p9:.1e}).")
for k, v in {"H1 weekend / weekday ratio": ratio1, "H2 winter / summer ratio": ratio2, "H4 Christmas break / other winter ratio": ratio4, "H9 power-voltage rank correlation": rho}.items():
    rep.result(k, round(float(v), 3))

# %% [markdown]
# **Note 2.** The verdicts above are computed in code, so they change if the data changes. The figures below show the same patterns as pictures.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(data=dk, x="dow", y="kwh", ax=ax[0], color="#9ecae1", fliersize=2); ax[0].set_xticklabels(DOW); ax[0].set_xlabel(""); ax[0].set_ylabel("energy per day (kWh)")
sns.boxplot(data=dk, x="month", y="kwh", ax=ax[1], color="#fdae6b", fliersize=2); ax[1].set_xlabel("month"); ax[1].set_ylabel("")
wd_mean = dk.groupby("dow").kwh.mean(); mo_mean = dk.groupby("month").kwh.mean()
rep.fig(fig, "weekday_month_boxes", f"By weekday the busiest day is {DOW[int(wd_mean.idxmax())]} ({wd_mean.max():.1f} kWh) and the quietest is {DOW[int(wd_mean.idxmin())]} ({wd_mean.min():.1f} kWh). By month the highest average is month {int(mo_mean.idxmax())} ({mo_mean.max():.1f} kWh) and the lowest is month {int(mo_mean.idxmin())} ({mo_mean.min():.1f} kWh), a gap of {mo_mean.max()/mo_mean.min():.2f} times.", "3. Calendar rhythms")

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
mm = dk.groupby(["year", "month"]).kwh.mean().unstack(0)
for y_ in mm.columns: ax.plot(mm.index, mm[y_], marker="o", label=str(y_))
ax.set_xlabel("month"); ax.set_ylabel("average kWh per day"); ax.set_xticks(range(1, 13)); ax.legend(ncol=4); ax.axvspan(7.5, 8.5, color="#fde0dd", alpha=.6)
rep.fig(fig, "month_by_year", f"August (shaded) averages {mm.loc[8].mean():.1f} kWh across the years against {mm.loc[[7, 9]].mean().mean():.1f} kWh for July and September. The curve repeats every year, with the lowest year-average month being month {int(mm.mean(axis=1).idxmin())}.", "3. Calendar rhythms")

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
order = ["ordinary day", "public holiday", "Christmas break (20 Dec to 5 Jan)", "summer break (15 Jul to 31 Aug)"]
sns.boxplot(data=dk, y="period", x="kwh", order=order, ax=ax, color="#a1d99b", fliersize=2); ax.set_ylabel(""); ax.set_xlabel("energy per day (kWh)")
pm = dk.groupby("period").kwh.agg(["mean", "count"])
rep.fig(fig, "holiday_periods", "Average per day: " + ", ".join(f"{k} {pm.loc[k,'mean']:.1f} kWh ({int(pm.loc[k,'count'])} days)" for k in order if k in pm.index) + ". Public holidays are few days, so their spread is wide.", "3. Calendar rhythms")

# %% [markdown]
# ## 5. When in the day?
# **Why:** the day-ahead forecast per hour needs the daily shape. These pictures show the shape for each weekday and each month.

# %%
H = hh.groupby(["dow", "hour"]).kw.mean().unstack(1)
fig, ax = plt.subplots(figsize=(11, 3.6))
sns.heatmap(H, ax=ax, cmap="YlOrRd", yticklabels=DOW, cbar_kws={"label": "average power (kW)"}); ax.set_xlabel("hour of the day"); ax.set_ylabel("")
pk = H.stack().idxmax()
rep.fig(fig, "hour_by_weekday", f"The busiest hour of the week is {DOW[pk[0]]} at {pk[1]}:00 ({H.stack().max():.2f} kW on average) and the quietest around {int(H.mean().idxmin())}:00 ({H.mean().min():.2f} kW). Weekday and weekend rows have visibly different morning shapes.", "4. Time of day")

# %%
Hm = hh.groupby(["month", "hour"]).kw.mean().unstack(1)
fig, ax = plt.subplots(figsize=(11, 4.2))
sns.heatmap(Hm, ax=ax, cmap="YlOrRd", cbar_kws={"label": "average power (kW)"}); ax.set_xlabel("hour of the day"); ax.set_ylabel("month")
rep.fig(fig, "hour_by_month", f"The evening peak is strongest in month {int(Hm.max(axis=1).idxmax())} ({Hm.max().max():.2f} kW) and weakest in month {int(Hm.max(axis=1).idxmin())} ({Hm.max(axis=1).min():.2f} kW). Winter evenings glow while summer evenings stay flat.", "4. Time of day")

# %%
fig, ax = plt.subplots(figsize=(9, 3.8))
prof.plot(ax=ax, lw=2); ax.set_xlabel("hour of the day"); ax.set_ylabel("average power (kW)"); ax.set_xticks(range(0, 24, 3))
rep.fig(fig, "daily_profile", f"On weekdays the peak is at {peak_wd}:00 ({prof.weekday.max():.2f} kW). On weekends it is at {int(prof.weekend.idxmax())}:00 ({prof.weekend.max():.2f} kW), and between 7 and 11 h the weekend runs {100*abs(r8-1):.0f}% {'above' if r8 > 1 else 'below'} weekdays.", "4. Time of day")

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
mean_s = dk.kwh.rolling(30).mean(); ax[0].plot(d.kwh.rolling(30, min_periods=15).mean(), label="30-day average"); ax[0].plot(d.kwh.rolling(30, min_periods=15).std(), label="30-day spread (std)"); ax[0].legend(); ax[0].set_ylabel("kWh per day")
ax[0].set_title("Level and spread over time"); ax[0].xaxis.set_major_locator(plt.matplotlib.dates.YearLocator()); ax[0].xaxis.set_major_formatter(plt.matplotlib.dates.DateFormatter("%Y"))
ax[1].hexbin(hv := rv.kw, rv.v, gridsize=40, cmap="Blues", mincnt=1, bins="log"); ax[1].set_xlabel("hourly power (kW)"); ax[1].set_ylabel("hourly voltage (V)")
rs = d.kwh.rolling(30, min_periods=15)
rep.fig(fig, "rolling_and_voltage", f"The 30-day average runs between {rs.mean().min():.1f} and {rs.mean().max():.1f} kWh and the 30-day spread between {rs.std().min():.1f} and {rs.std().max():.1f} kWh, so the spread also changes with the season. Voltage drifts down as power goes up (rank correlation {rho:.2f}).", "3. Calendar rhythms")

# %%
fig, ax = plt.subplots(figsize=(11, 3.8))
sm = d[["sm1_kwh", "sm2_kwh", "sm3_kwh", "other_kwh"]].groupby(d.index.to_period("M")).mean()
sm.columns = ["kitchen", "laundry room", "water heater + air conditioner", "everything else"]
sm.plot.bar(stacked=True, ax=ax, width=.9, color=["#4c78a8", "#f58518", "#54a24b", "#bab0ac"]); ax.set_ylabel("average kWh per day"); ax.set_xlabel("")
ax.set_xticks(ax.get_xticks()[::3]); plt.setp(ax.get_xticklabels(), rotation=70, ha="right", fontsize=7)
shr = sm.div(sm.sum(axis=1), axis=0)
wcols = sm.columns[2]
rep.fig(fig, "meters_by_month", f"'Everything else' is the largest block (average share {100*shr['everything else'].mean():.0f}% of the stack). The water heater and air conditioner meter swings from {100*shr[wcols].min():.0f}% to {100*shr[wcols].max():.0f}% of the monthly total, which makes it the most seasonal of the three sub-meters by share.", "3. Calendar rhythms")

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(dk.kwh, bins=60, color="#4c78a8", density=True); sk = stats.skew(dk.kwh)
ax.set_xlabel("energy per day (kWh)"); ax.set_ylabel("density")
rep.fig(fig, "daily_distribution", f"Daily energy is {'right-skewed' if sk > .3 else 'close to symmetric'} (skewness {sk:.2f}): the median is {dk.kwh.median():.1f} kWh, the 5th to 95th percentile range is {dk.kwh.quantile(.05):.1f} to {dk.kwh.quantile(.95):.1f} kWh, and the highest day reaches {dk.kwh.max():.1f} kWh.", "1. The shape of the series")

# %%
mis = d.assign(unk=(~ok).astype(int)).groupby(d.index.to_period("M")).unk.sum()
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.bar(mis.index.astype(str), mis.values, color="#c0504d"); ax.set_ylabel("unknown days in the month"); ax.set_xticks(ax.get_xticks()[::3]); plt.setp(ax.get_xticklabels(), rotation=70, ha="right", fontsize=7)
rep.fig(fig, "unknown_days_by_month", f"The {int((~ok).sum())} unknown days fall in {int((mis > 0).sum())} of {len(mis)} months; the worst month has {int(mis.max())} unknown days ({mis.idxmax()}). By season the unknown days are: "+", ".join(f"{k} {v}" for k, v in unk.groupby('season').size().items())+".", "1. The shape of the series")

# %% [markdown]
# ## 6. The odd days
# **Why:** a forecast is judged on its worst days. If I know which days break the weekly and yearly rhythm, I can later check whether the model fails on them, and whether they are errors in the data or real events (a holiday away, a party, a heating failure).
#
# **Rule.** A day is odd when its remainder (what is left after the robust trend and weekly pattern) is more than 4 robust standard deviations from the typical remainder. "Robust" means the spread is measured with the median absolute deviation, so the odd days themselves do not inflate it.

# %%
r = pd.Series(stl.resid, index=d.index).where(ok)
mad = np.nanmedian(np.abs(r - np.nanmedian(r))) * 1.4826
z = (r - np.nanmedian(r)) / mad
odd = d[(z.abs() > 4)].assign(z=z[z.abs() > 4].round(1), remainder=r[z.abs() > 4].round(1))
odd["why guess"] = np.where(odd.index.isin(d[d.period != "ordinary day"].index), "holiday or break period", "ordinary day")
odd[["kwh", "remainder", "z", "dow", "period"]].round(1).to_csv(f"{OUT_DIR}/reports/odd_days.csv")
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(d.index, d.kwh, lw=.6, color="#9ecae1"); ax.scatter(odd.index, odd.kwh, color="#c0504d", s=22, zorder=3, label=f"odd days ({len(odd)})"); ax.legend(); ax.set_ylabel("energy per day (kWh)")
low = int((odd.remainder < 0).sum()); runs = (odd.index.to_series().diff().dt.days.fillna(99) > 3).sum()
rep.fig(fig, "odd_days_timeline", f"{len(odd)} days sit more than 4 robust standard deviations (one is {mad:.1f} kWh) from the pattern: {low} are lower than expected and {len(odd)-low} higher, grouped into {runs} separate episodes. {int((odd['why guess']=='holiday or break period').sum())} of them fall in a holiday or break period.", "5. Odd days")
rep.result("odd days", int(len(odd))); rep.result("odd days lower than expected", low)
odd.sort_values("z", key=abs, ascending=False)[["kwh", "remainder", "z", "dow", "period"]].head(10)

# %%
top = odd.reindex(odd.z.abs().sort_values(ascending=False).index).head(6)
fig, axs = plt.subplots(2, 3, figsize=(12, 5.8), sharey=True, layout="constrained")
for a, (day, row) in zip(axs.ravel(), top.iterrows()):
    prof_d = hs[day: day + pd.Timedelta(hours=23)]
    same = [hs[day - pd.Timedelta(days=7 * k): day - pd.Timedelta(days=7 * k) + pd.Timedelta(hours=23)].values for k in (-2, -1, 1, 2)]
    typ = np.nanmedian(np.vstack([x for x in same if len(x) == 24]), axis=0) if any(len(x) == 24 for x in same) else np.full(24, np.nan)
    a.plot(range(24), typ, color="grey", label="typical (same weekday, +-1 and 2 weeks)"); a.plot(range(len(prof_d)), prof_d.values, color="#c0504d", label="that day")
    a.set_title(f"{day.date()} ({DOW[day.dayofweek]}), {row.kwh:.0f} kWh", fontsize=9)
axs[0, 0].legend(fontsize=6); axs[0, 0].set_ylabel("kW"); axs[1, 0].set_ylabel("kW")
rep.fig(fig, "odd_day_profiles", f"The six oddest days against a typical profile (median of the same weekday one and two weeks either side). The biggest gap is {top.kwh.iloc[0]:.0f} kWh against a usual level near {top.kwh.iloc[0]-top.remainder.iloc[0]:.0f} kWh on {top.index[0].date()}. Low days show a flat line, which looks like an empty home.", "5. Odd days")

# %% [markdown]
# **Note 3.** Part 3 checks whether the final forecast fails on these days. Models cannot know that the family left for a week, so I expect the largest misses there, and the interval coverage on odd days will show how honest the ranges are.
#
# ## What I take into part 2
# 1. The weekly rhythm is strong and the yearly rhythm is strong, so rules that use the same weekday and models with year information are both worth testing.
# 2. The remainder still correlates with recent days, so lag features should help over pure calendar rules.
# 3. Unknown days clump, so every forecast must say what it does when an input day is unknown.
# 4. Odd days are saved to `reports/odd_days.csv` for the error analysis in part 3.

# %%
print("figures so far:", rep.count())
