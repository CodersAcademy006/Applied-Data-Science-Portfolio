# %% [markdown]
# # Ethereum forecast, part 0: what we have
#
# **The question of this study.** Can a forecast of tomorrow's Ethereum price (or return) beat the lazy rule "tomorrow equals today", once it is tested honestly in time order?
#
# This first notebook only looks at the raw file: what each column means, whether the days are complete, whether the numbers make sense, and what the file's name promises compared with what is inside.
#
# **Words used here**
# * **OHLC**: the open, high, low and close price of one day.
# * **Close**: the last price of the day. Here a "day" runs from 00:00 to 23:59 UTC.
# * **Market cap**: price times the number of coins in circulation.
# * **Log scale**: a chart axis where equal distances mean equal percentage moves, which suits a price that went from 100 to 4,800 dollars.
#
# **Source.** A CoinMarketCap daily export of Ethereum (one row per day). The file ships with this repository under `Featured Projects/Ethereum_LSTM_Forecasting/data/`. The original project description called it "April to June 2018". We check that claim below. I could not find a licence statement for the export, so the study stays inside the repository and republishes none of the rows; only summary numbers and charts are published.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report
from data import OUT_DIR, load_daily, file_facts
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(OUT_DIR)
facts = file_facts(); d = load_daily()
raw = pd.read_csv(PROJ / "data" / "eth_daily.csv")
print(facts)

# %% [markdown]
# ## 1. The raw rows
# **Why:** read the actual lines before any maths. The file lists the newest day first, so I sort it oldest first and nothing else is changed.

# %%
raw.head(4).T

# %%
for k in ["rows", "first_day", "last_day", "duplicate_days", "missing_calendar_days", "null_cells"]:
    rep.result("file: " + k, facts[k])
rep.result("file name claims", "4_7_2018 to 6_6_2018")
rep.result("years covered", round((d.index.max() - d.index.min()).days / 365.25, 2))
print(f"The file name says April to June 2018, the rows run {facts['first_day']} to {facts['last_day']}: {facts['rows']:,} days, {(d.index.max()-d.index.min()).days/365.25:.1f} years.")

# %% [markdown]
# ## 2. The whole price history
# **Why:** one look shows the scale of what we will try to forecast. A forecast of a 100 dollar coin and a forecast of a 4,000 dollar coin are very different jobs in dollars, which is why later notebooks also score on the log scale.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(d.index, d.close, lw=.8, color="#4c78a8"); ax[0].set_ylabel("close (USD)"); ax[0].set_title("Linear axis")
ax[1].plot(d.index, d.close, lw=.8, color="#4c78a8"); ax[1].set_yscale("log"); ax[1].set_ylabel("close (USD, log axis)"); ax[1].set_title("Log axis")
pk = d.close.idxmax(); lo = d.close.idxmin()
rep.fig(fig, "price_history", f"Ethereum closed between {d.close.min():,.0f} dollars ({lo.date()}) and {d.close.max():,.0f} dollars ({pk.date()}), a {d.close.max()/d.close.min():.0f}-fold range over {len(d):,} days. On the log axis the big swings look more even.", "1. The file")
rep.result("close min (USD)", d.close.min()); rep.result("close max (USD)", d.close.max())

# %% [markdown]
# ## 3. Are all days present?
# **Why:** a forecast for "tomorrow" assumes every day exists. A missing day would silently turn a 1-day forecast into a 2-day one.

# %%
per_year = d.groupby(d.index.year).size()
full = pd.Series({y: (366 if pd.Timestamp(y, 1, 1).is_leap_year else 365) for y in per_year.index})
exp_ = pd.Series({y: len(pd.date_range(max(d.index.min(), pd.Timestamp(y, 1, 1)), min(d.index.max(), pd.Timestamp(y, 12, 31)))) for y in per_year.index})
fig, ax = plt.subplots(figsize=(8, 3.4))
ax.bar(per_year.index.astype(str), per_year.values, color="#9ecae1", label="rows in file")
ax.plot(per_year.index.astype(str), exp_.values, "o", color="#e6550d", label="days that should exist")
ax.set_ylabel("days"); ax.legend()
rep.fig(fig, "days_per_year", f"Every calendar day from {d.index.min().date()} to {d.index.max().date()} is present once: {facts['missing_calendar_days']} missing and {facts['duplicate_days']} duplicated days. So a row is exactly one day apart from the next.", "1. The file")

# %% [markdown]
# ## 4. Do the OHLC numbers make sense?
# **Why:** the high must be the largest of the four prices and the low the smallest. A broken row would make a daily range or a return meaningless.

# %%
checks = {"high >= open": (d.high >= d.open), "high >= close": (d.high >= d.close), "low <= open": (d.low <= d.open),
          "low <= close": (d.low <= d.close), "high >= low": (d.high >= d.low), "prices > 0": (d[["open", "high", "low", "close"]] > 0).all(axis=1),
          "volume > 0": (d.volume > 0)}
share = pd.Series({k: v.mean() for k, v in checks.items()})
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(share.index, share.values * 100, color=["#31a354" if v == 1 else "#e6550d" for v in share.values]); ax.invert_yaxis(); ax.set_xlim(95, 100.2); ax.set_xlabel("rows passing (%)")
bad = int((~pd.concat(checks.values(), axis=1).all(axis=1)).sum())
rep.fig(fig, "sanity_checks", f"{len(checks)} basic checks on every row: {bad} rows break any of them. Lowest pass rate is '{share.idxmin()}' at {share.min()*100:.2f}%.", "1. The file")
rep.result("rows failing a sanity check", bad)

# %% [markdown]
# ## 5. Does one day's open continue where the last close stopped?
# **Why:** the naive rule says "tomorrow equals today's close". Crypto trades around the clock, so the next open should sit right at the last close. If there were gaps, today's close would be a poor anchor.

# %%
gap = (np.log(d.open.shift(-1) / d.close)).dropna()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].hist(gap.clip(-.02, .02) * 100, bins=80, color="#4c78a8"); ax[0].set_xlabel("next open vs this close (%, clipped at +-2)"); ax[0].set_ylabel("days")
dd = np.log(d.close.shift(-1) / d.close).dropna()
ax[1].hist(dd.clip(-.15, .15) * 100, bins=80, color="#9ecae1"); ax[1].set_xlabel("next close vs this close (%, clipped at +-15)")
rep.fig(fig, "overnight_gap", f"The next open is within 0.5% of the last close on {(gap.abs()<.005).mean()*100:.0f}% of days (median gap {gap.abs().median()*100:.2f}%), while the next close is typically {dd.abs().median()*100:.1f}% away. Markets never close, so 'today's close' is a fair anchor.", "1. The file")
rep.result("median |next open - close| (%)", gap.abs().median() * 100)

# %% [markdown]
# ## 6. Volume and market cap
# **Why:** volume is the one extra signal in the file; market cap is price times supply and should move with the price.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].plot(d.index, d.volume / 1e9, lw=.7, color="#756bb1"); ax[0].set_ylabel("volume (billion USD per day)"); ax[0].set_yscale("log")
ax[1].plot(d.index, d.mcap / 1e9, lw=.8, color="#31a354"); ax[1].set_ylabel("market cap (billion USD)")
vm = d.volume.resample("YS").median() / 1e9
rep.fig(fig, "volume_marketcap", f"Median daily volume went from {vm.iloc[0]:.1f} billion dollars in {vm.index[0].year} to {vm.max():.1f} billion at its peak year ({vm.idxmax().year}). Volume has its own big level shifts, so it is only useful after taking changes or comparing with its own recent average.", "1. The file")

# %% [markdown]
# ## 7. Implied coin supply
# **Why:** market cap divided by price is the number of coins. If it jumps around, the market cap column is unreliable; if it drifts up smoothly, it is consistent.

# %%
supply = d.mcap / d.close / 1e6
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(d.index, supply, lw=.9, color="#e6550d"); ax.set_ylabel("implied coins (millions)")
jump = supply.pct_change().abs().max()
rep.fig(fig, "implied_supply", f"Market cap divided by price gives {supply.iloc[0]:.1f} million coins at the start and {supply.iloc[-1]:.1f} million at the end, a rise of {(supply.iloc[-1]/supply.iloc[0]-1)*100:.0f}%. The biggest one-day change is {jump*100:.1f}%, so the column is smooth and consistent with the price.", "1. The file")
rep.result("implied supply start (M)", supply.iloc[0]); rep.result("implied supply end (M)", supply.iloc[-1])

# %% [markdown]
# ## 8. When in the day do highs and lows happen?
# **Why:** the file stores the time of each day's high and low. If they pile up at one hour, the day's range is shaped by something regular (like a news time or a data cut-off).

# %%
th = pd.to_datetime(raw.timeHigh, utc=True).dt.hour; tl_ = pd.to_datetime(raw.timeLow, utc=True).dt.hour
fig, ax = plt.subplots(figsize=(10, 3.4))
w = .4
ax.bar(np.arange(24) - w / 2, th.value_counts().reindex(range(24)).fillna(0), w, label="time of high", color="#31a354")
ax.bar(np.arange(24) + w / 2, tl_.value_counts().reindex(range(24)).fillna(0), w, label="time of low", color="#e6550d")
ax.set_xlabel("hour of day (UTC)"); ax.set_ylabel("days"); ax.legend()
rep.fig(fig, "high_low_hour", f"Highs happen most often in hour {int(th.mode()[0])} UTC and lows in hour {int(tl_.mode()[0])} UTC (hour 0 is the first hour of the day), but the busiest hour holds only {th.value_counts().max()/len(th)*100:.0f}% (highs) and {tl_.value_counts().max()/len(tl_)*100:.0f}% (lows) of days, so no hour dominates.", "1. The file")

# %% [markdown]
# ## 9. Price level by year
# **Why:** a model trained on 2018 to 2021 prices has never seen a 4,000 dollar coin and a model that has seen only one price range will be asked to forecast another. This is why the study forecasts returns (percent changes) and converts them back to prices afterwards.

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
sns.boxplot(x=d.index.year, y=d.close, ax=ax, color="#9ecae1", fliersize=1); ax.set_yscale("log"); ax.set_xlabel("year"); ax.set_ylabel("close (USD, log axis)")
yr_med = d.close.groupby(d.index.year).median()
early_max = d.close[d.index.year <= 2019].max(); late_share = (d.close[(d.index.year >= 2020) & (d.index.year <= 2022)] > early_max).mean()
rep.fig(fig, "price_by_year", f"Median close per year ranges from {yr_med.min():,.0f} dollars ({yr_med.idxmin()}) to {yr_med.max():,.0f} dollars ({yr_med.idxmax()}). The highest close of 2018 and 2019 was {early_max:,.0f} dollars; {late_share*100:.0f}% of the closes in 2020 to 2022 are above that, so a model trained on the early years would face prices it never saw.", "1. The file")

# %% [markdown]
# ## What this notebook settled
# * One clean row per calendar day, 2018-04-08 to 2024-08-29. The old project text (April to June 2018, about 60 days) described a different, much smaller table.
# * OHLC rows are consistent, volume and market cap are usable.
# * Prices span a wide range, so the later notebooks forecast the log return and also report dollar errors.
