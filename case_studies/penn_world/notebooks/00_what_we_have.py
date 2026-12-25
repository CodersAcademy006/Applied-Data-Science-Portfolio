# %% [markdown]
# # Penn World Table, part 0: what is actually in this file?
#
# **The job.** Rich countries and poor countries started the 1950s very far apart. The big question in economics is **convergence**: do poorer countries grow faster and close the gap, or does the gap stay the same or widen? A second, practical question sits behind it: **how well can we forecast a country's growth over the next five years, and how do we score such a forecast honestly?**
#
# **The data.** The Penn World Table (PWT) version 11.0, published on 7 October 2025 by the Groningen Growth and Development Centre (Feenstra, Inklaar and Timmer), licence CC BY 4.0. It has one row per country per year: 185 countries, 1950 to 2023, 13,690 rows. It holds income per country in comparable prices (so a dollar in Chad and a dollar in Norway buy the same basket, called PPP, purchasing power parity), population, workers, hours, an index of human capital (schooling), capital stock, productivity (TFP, how much output we get from the same inputs), price levels and spending shares.
#
# **What is different about this study.** The usual public notebook runs one regression of growth on starting income and reads the slope. Many also fit a model and quote one score from a random split of rows. In a country-year table that score is inflated, because each country's rows overlap in time. This study **measures that inflation**, compares four ways of validating the same model, and then checks which one predicted the score on a sealed exam of the final years (2014 to 2023, which contain the 2020 shock). Nothing is modelled in this notebook; it only looks.
#
# Plain-word glossary: **income per person** = real GDP (output side) divided by population. **Relative income** = log of a country's income per person minus the same for the USA. **Growth** = average yearly change in log income per person (0.02 means about 2% a year).

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from nbutil import paths, say, verdict, style, BLUE, RED, GREY, GREEN, ORANGE
import pw
style(); PROJ = paths(HERE); rep = Report(PROJ)
raw = pw.load_raw(); d = pw.long_panel(raw)
print("raw rows", len(raw), "columns", raw.shape[1])

# %% [markdown]
# ## 1. First look: ten real rows
# **Why:** charts hide strange values, so I read real rows first.

# %%
show = raw.sample(10, random_state=1)[["countrycode", "country", "year", "rgdpo", "pop", "emp", "hc", "cn", "ctfp", "csh_i", "pl_gdpo"]].copy()
show["rgdpo"] = show.rgdpo.round(0); show["cn"] = show.cn.round(0)
rep.result("rows", len(raw)); rep.result("countries", int(raw.countrycode.nunique())); rep.result("columns", raw.shape[1])
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.axis("off")
t = ax.table(cellText=show.round(3).astype(str).values, colLabels=list(show.columns), loc="center", cellLoc="left")
t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.3)
rep.fig(fig, "raw_rows", f"Ten raw rows out of {len(raw):,}. Each row is one country in one year. Some blanks appear (for example workers or productivity), which the next figures count.", "0. What we have")
show

# %% [markdown]
# ## 2. Which numbers are missing, and when?
# **Why:** the table has 51 columns and many are only filled for some years or countries. Which columns I can use at all depends on this.

# %%
cols = [c for c in raw.columns if c not in ("countrycode", "country", "currency_unit", "year")]
dec = (raw.year // 10 * 10)
miss = raw[cols].isna().groupby(dec).mean().T
miss = miss.loc[miss.mean(axis=1).sort_values().index]
rep.result("columns missing over half the time", int((raw[cols].isna().mean() > 0.5).sum()))
fig, ax = plt.subplots(figsize=(7.5, 10))
im = ax.imshow(miss.values, aspect="auto", cmap="Reds", vmin=0, vmax=1)
ax.set_yticks(range(len(miss))); ax.set_yticklabels(miss.index, fontsize=7); ax.set_xticks(range(miss.shape[1])); ax.set_xticklabels([f"{c}s" for c in miss.columns])
ax.grid(False); plt.colorbar(im, label="share of rows missing")
worst = miss.mean(axis=1).idxmax()
rep.fig(fig, "missing_by_decade", f"Share of missing values by column and decade. The emptiest column is {worst} ({raw[worst].isna().mean():.0%} missing overall). {int((raw[cols].isna().mean() > 0.5).sum())} of {len(cols)} columns are missing more than half the time, mostly the early decades.", "0. What we have")

# %% [markdown]
# ## 3. How many countries have an income number each year?
# **Why:** the study compares countries over time. If countries enter the table at different dates, "average of all countries" changes meaning from year to year.

# %%
n_by_year = d.groupby("year").ly.apply(lambda s: s.notna().sum())
first = d[d.ly.notna()].groupby("countrycode").year.min()
rep.result("countries with income in 1950", int(n_by_year[1950])); rep.result("countries with income in 2023", int(n_by_year[2023]))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].plot(n_by_year.index, n_by_year.values, color=BLUE); ax[0].set_ylabel("countries with income per person"); ax[0].set_xlabel("year")
ax[1].hist(first.values, bins=np.arange(1950, 2000, 2), color=BLUE); ax[1].set_xlabel("first year with data"); ax[1].set_ylabel("countries")
rep.fig(fig, "coverage_over_time", f"Only {n_by_year[1950]} countries have an income number in 1950, rising to {n_by_year[2023]} in 2023. {int((first <= 1960).sum())} countries start by 1960 and {int((first >= 1990).sum())} start in 1990 or later.", "0. What we have")

# %% [markdown]
# ## 4. How different are countries in income?
# **Why:** the whole study is about the gap between rich and poor, so I want to see its size and shape first.

# %%
fig, ax = plt.subplots(figsize=(8.5, 4))
for yr, c in [(1970, GREY), (1995, ORANGE), (2023, BLUE)]:
    v = d[(d.year == yr)].y.dropna()
    ax.hist(np.log10(v), bins=np.linspace(2.5, 5.2, 28), alpha=0.55, color=c, label=f"{yr} ({len(v)} countries)")
ax.set_xlabel("log10 of income per person (2021 US dollars, PPP)"); ax.set_ylabel("countries"); ax.legend()
v23 = d[d.year == 2023].y.dropna(); ratio = v23.quantile(.9) / v23.quantile(.1)
rep.result("2023 ratio of 90th to 10th percentile income", float(ratio))
rep.fig(fig, "income_distribution", f"In 2023 the 90th percentile country earns {ratio:.1f} times the 10th percentile country per person. The poorest 2023 country has {v23.min():,.0f} dollars per person, the richest {v23.max():,.0f}.", "0. What we have")

# %% [markdown]
# ## 5. Eight countries along the income ladder
# **Why:** one line per country shows what "catching up" or "falling behind" looks like. To avoid hand-picking, I take the countries sitting at evenly spaced places in the 2019 income ranking.

# %%
r19 = d[d.year == 2019].set_index("countrycode").rel.dropna().sort_values()
pick = [r19.index[int(q * (len(r19) - 1))] for q in np.linspace(0.05, 0.95, 8)]
fig, ax = plt.subplots(figsize=(9, 4.5))
for c in pick:
    s = d[d.countrycode == c].set_index("year").rel
    ax.plot(s.index, s.values, label=f"{c} {d[d.countrycode == c].country.iloc[0]}"[:22])
ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("year"); ax.set_ylabel("log income gap to the USA (0 = same as USA)"); ax.legend(fontsize=7, ncol=2)
rep.fig(fig, "ladder_paths", f"Eight countries at evenly spaced 2019 income ranks. Between 1970 and 2019 the gap to the USA moved by {', '.join(f'{c} {d[(d.countrycode==c)&(d.year==2019)].rel.iloc[0]-d[(d.countrycode==c)&(d.year==1970)].rel.iloc[0]:+.2f}' for c in pick[:4])} (log points) for the four poorest of the eight.", "0. What we have")

# %% [markdown]
# ## 6. Do the two GDP measures agree?
# **Why:** PWT has an expenditure-side and an output-side real GDP. If they disagree a lot, the choice matters. I use the output-side one (rgdpo) because it measures what a country produces.

# %%
b = d[["rgdpe", "rgdpo", "country", "year"]].dropna()
dif = np.log(b.rgdpe / b.rgdpo)
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].scatter(np.log10(b.rgdpo), np.log10(b.rgdpe), s=2, alpha=0.3, color=BLUE); ax[0].plot([0, 7], [0, 7], "k", lw=0.7); ax[0].set_xlabel("log10 output-side GDP"); ax[0].set_ylabel("log10 expenditure-side GDP")
ax[1].hist(dif, bins=np.linspace(-1, 1, 80), color=BLUE); ax[1].set_xlabel("log(expenditure GDP / output GDP)"); ax[1].set_ylabel("country-years")
rep.result("share of rows where the two GDP measures differ by over 10 %", float((dif.abs() > 0.1).mean() * 100))
rep.fig(fig, "gdp_measures_agree", f"The two GDP measures differ by more than 10% in {(dif.abs() > 0.1).mean():.1%} of rows; the middle half of differences lies within {dif.quantile(.25):+.3f} to {dif.quantile(.75):+.3f} log points. Output-side GDP is used from here on.", "0. What we have")

# %% [markdown]
# ## 7. How good is the price data behind each row?
# **Why:** PWT is built from price surveys (benchmarks) that happen only in some years; other years are filled by extrapolation. The column `i_cig` says which. Rows far from a benchmark are less reliable, and I should know how many there are.

# %%
EXTRA = ["Extrapolated", "ICP PPP timeseries: extrapolated"]
fl = raw.groupby("year").i_cig.value_counts(normalize=True).unstack().fillna(0)
order = ["Benchmark", "Interpolated", "ICP PPP timeseries: benchmark or interpolated", "ICP PPP timeseries: extrapolated", "Extrapolated"]
fl = fl.reindex(columns=[c for c in order if c in fl.columns]).fillna(0)
fig, ax = plt.subplots(figsize=(9, 3.8))
ax.stackplot(fl.index, fl.T.values, labels=list(fl.columns), alpha=0.85)
ax.set_xlim(1950, 2023); ax.set_ylabel("share of rows"); ax.legend(fontsize=7, loc="upper left", ncol=2); ax.set_xlabel("year")
ex = raw[raw.year.between(2014, 2023)].i_cig.isin(EXTRA).mean()
rep.result("share of 2014-2023 rows with extrapolated prices %", float(ex * 100))
rep.fig(fig, "price_data_quality", f"Price levels come from extrapolation (no survey in or near that year) in {raw.i_cig.isin(EXTRA).mean():.0%} of all rows and in {ex:.0%} of rows in 2014 to 2023. Growth numbers in the final years therefore rest on more estimated prices than those of the middle decades.", "0. What we have")

# %% [markdown]
# ## 8. The biggest falls and rises in income
# **Why:** wars and collapses are in the data. They will dominate any squared-error score, so I want to see them and decide, before modelling, whether to keep them.

# %%
p = pw.build()
big = pd.concat([p.nsmallest(6, "g5"), p.nlargest(4, "g5")])[["country", "year", "g5"]]
big["window"] = big.year.astype(str) + "-" + (big.year + 5).astype(str); big["growth per year"] = (big.g5 * 100).round(1).astype(str) + " %"
fig, ax = plt.subplots(figsize=(8, 3.2)); ax.axis("off")
t = ax.table(cellText=big[["country", "window", "growth per year"]].values, colLabels=["country", "five-year window", "growth per year"], loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.25)
rep.result("forecast rows", len(p)); rep.result("worst five-year growth %", float(p.g5.min() * 100)); rep.result("best five-year growth %", float(p.g5.max() * 100))
rep.fig(fig, "extreme_windows", f"Extreme five-year windows. The worst is {big.iloc[0]['country']} ({big.iloc[0]['window']}, {big.iloc[0]['growth per year']} a year). Such collapses are kept: a forecast that ignores wars looks good only on paper.", "0. What we have")

# %% [markdown]
# ## 9. Which features can I build, and how full are they?
# **Why:** from year t I can use only numbers known at t. The table below shows, for the 14 features I will use, how much is missing in the forecasting rows (all origin years 1955 to 2018).

# %%
feat_miss = p[p.year >= 1955][pw.FEATS].isna().mean().sort_values()
fig, ax = plt.subplots(figsize=(8, 4.5))
ax.barh([pw.NAMES[c] for c in feat_miss.index], feat_miss.values * 100, color=BLUE); ax.set_xlabel("% of forecasting rows missing")
rep.result("rows usable for forecasting (origin 1955-2018)", int((p.year >= 1955).sum()))
rep.fig(fig, "feature_missing", f"Hours worked is missing in {feat_miss.max():.0%} of rows and {feat_miss.index[-2]} in {feat_miss.iloc[-2]:.0%}; income gap, investment and price levels are always present. The models must cope with blanks, so the boosted trees take blanks natively and the line models fill with the median plus a flag column.", "0. What we have")

# %% [markdown]
# ## 10. Rows are not independent: a picture of the overlap
# **Why:** the target for origin year t is growth over t to t+5. The target for t+1 is growth over t+1 to t+6. Four of five years are shared. This is the key to the validation part of the study, so I show it at once.

# %%
c0 = "KOR"; s = p[p.countrycode == c0].set_index("year")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for t0 in [1975, 1976, 1977]:
    ax[0].plot([t0, t0 + 5], [t0 - 1974 + 0.0] * 2, lw=6, alpha=0.7)
ax[0].set_xlabel("year"); ax[0].set_yticks([1, 2, 3]); ax[0].set_yticklabels(["origin 1975", "origin 1976", "origin 1977"]); ax[0].set_title("three neighbouring target windows")
ax[1].plot(s.index, s.g5 * 100, color=BLUE); ax[1].set_xlabel("origin year t"); ax[1].set_ylabel(f"{c0}: growth over t to t+5 (% a year)")
a = np.corrcoef(s.g5.iloc[:-1], s.g5.iloc[1:])[0, 1]
rep.result("overlap shared share of window between neighbouring origins %", 80.0)
rep.fig(fig, "overlapping_windows", f"Neighbouring origin years share 4 of their 5 target years, so their targets move together: for {c0} the correlation between the target at t and at t+1 is {a:.2f}. A random split puts such near-copies on both sides of the line.", "0. What we have")
say(f"**Read-out.** {len(raw):,} rows in the raw table, {len(p):,} usable forecasting rows. Next notebook: audit the numbers and test written-down guesses about convergence.")
