# %% [markdown]
# # India air quality, part 1: the holes, guesses about them, and what they do to the two headlines
#
# 1. Where and when readings are missing, and whether the holes happen on unusual days.
# 2. How the city ranking moves when the holes are treated differently.
# 3. How the 2020 lockdown drop moves under the same kind of choices.
#
# **Words used here**
# * **Gap**: a run of missing days in a row at one station.
# * **Informative missingness**: readings tend to go missing on days that differ from normal ones. Then an average of what remains is tilted.
# * **Specification**: one complete set of choices (which file, mean or median, how much data a station needs, what 2020 is compared with).
#
# Guesses H1 to H5 are written before their tests. I had already counted stations and missing shares while reading the files, so no guess is about those.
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
# ## 1. Where the holes are

# %%
S = "1. The holes"
m = w.notna().where(alive).resample("MS").mean()
order = w.apply(pd.Series.first_valid_index).sort_values().index
fig, ax = new(10, 7)
im = ax.imshow(m[order].T.to_numpy(float), aspect="auto", cmap="viridis", vmin=0, vmax=1, interpolation="none")
ticks = [i for i, d in enumerate(m.index) if d.month == 1]
ax.set_xticks(ticks, [m.index[i].year for i in ticks]); ax.set_ylabel("station, ordered by first reading"); ax.grid(False)
fig.colorbar(im, ax=ax, label="share of the month with PM2.5")
rep.fig(fig, "availability_map", f"Each row is a station and each column a month: blank means the station had no rows yet, dark means rows with no PM2.5. {(m.stack() < 0.5).mean():.0%} of open station-months have under half of their days.", S)

# %%
gaps = gap_table(w, alive)
share = (w.isna() & alive).to_numpy().sum() / alive.to_numpy().sum()
fig, ax = new(8, 3.6)
ax.hist(np.minimum(gaps.length, 60), bins=np.arange(1, 62)); ax.set_yscale("log"); ax.set_xlabel("gap length in days (60 means 60 or more)"); ax.set_ylabel("number of gaps")
rep.fig(fig, "gap_lengths", f"There are {len(gaps):,} gaps; {(gaps.length == 1).mean():.0%} last a single day and the longest runs {gaps.length.max()} days.", S)

# %%
cls = pd.cut(gaps.length, [0, 1, 6, 29, 89, 10**5], labels=["1 day", "2 to 6", "7 to 29", "30 to 89", "90 or more"])
vol = gaps.groupby(cls, observed=False).length.sum() / gaps.length.sum() * 100
fig, ax = new(8, 3.4)
ax.bar(vol.index.astype(str), vol.values); ax.set_ylabel("share of all missing station-days (%)")
long7 = vol[["7 to 29", "30 to 89", "90 or more"]].sum()
rep.fig(fig, "gap_volume", f"{long7:.0f}% of all missing station-days sit inside gaps of a week or longer, although most gaps are short.", S)
rep.result("H1 missing days in gaps of 7+ days (%)", float(long7))
print("H1: more than half of missing station-days sit in gaps of 7 days or more ->", "held" if long7 > 50 else "failed")

# %%
long = pd.DataFrame({"miss": (w.isna() & alive).stack(), "alive": alive.stack()})
long = long[long.alive]
d = long.index.get_level_values(0)
for name, key, lab in [("missing_by_year", d.year, "year"), ("missing_by_month", d.month, "month"), ("missing_by_weekday", d.dayofweek, "day of week (0 is Monday)")]:
    g = long.miss.groupby(key).mean() * 100
    fig, ax = new(8, 3.2)
    ax.bar(g.index.astype(str), g.values); ax.set_xlabel(lab); ax.set_ylabel("station-days missing PM2.5 (%)")
    rep.fig(fig, name, f"By {lab.split(' (')[0]}, the missing share runs from {g.min():.1f}% ({g.idxmin()}) to {g.max():.1f}% ({g.idxmax()}).", S)

# %%
bc = long.miss.groupby(city.reindex(long.index.get_level_values(1)).to_numpy()).mean().sort_values(ascending=False) * 100
fig, ax = new(8, 6)
barh(ax, bc, "station-days missing PM2.5 (%)")
rep.fig(fig, "missing_by_city", f"{bc.index[0]} is missing {bc.iloc[0]:.0f}% of its station-days and {bc.index[-1]} only {bc.iloc[-1]:.1f}%, so cities are compared on very unequal records.", S)

# %% [markdown]
# ## 2. Do readings go missing on unusual days?
# **Guess H2:** on days when a station is missing, the other stations in the same city read at least 5% differently (higher or lower) than on the days it reported, comparing within the same station and calendar month.

# %%
L = np.log1p(w)
other = pd.DataFrame(index=w.index, columns=w.columns, dtype=float)
for c, cols in city.groupby(city).groups.items():
    tot, cnt = L[cols].sum(axis=1), L[cols].notna().sum(axis=1)
    for s in cols:
        k = cnt - L[s].notna()
        other[s] = (tot - L[s].fillna(0)) / k.replace(0, np.nan)
p = pd.DataFrame({"other": other.stack(), "miss": (w.isna() & alive).stack()}).dropna()
p["station"] = p.index.get_level_values(1); p["month"] = p.index.get_level_values(0).month
cell = p.groupby(["station", "month", "miss"]).other.agg(["mean", "size"]).unstack("miss").dropna()
cell["d"] = cell[("mean", True)] - cell[("mean", False)]
cell["w"] = cell[("size", True)]
cell["City"] = city.reindex(cell.index.get_level_values(0)).to_numpy()
overall = 100 * (np.exp(np.average(cell.d, weights=cell.w)) - 1)
bycity = cell.groupby("City").apply(lambda g: 100 * (np.exp(np.average(g.d, weights=g.w)) - 1)).sort_values()
lo, hi = boot_ci(np.repeat(cell.d.to_numpy(), cell.w.astype(int)), np.repeat(cell.index.get_level_values(0), cell.w.astype(int)))
fig, ax = new(8, 5.5)
barh(ax, bycity, "neighbours on missing days against reporting days (%)")
rep.fig(fig, "informative_by_city", f"On a station's missing days its neighbours read {overall:+.1f}% compared with its reporting days (95% range {100*(np.exp(lo)-1):+.1f} to {100*(np.exp(hi)-1):+.1f}); cities run from {bycity.iloc[0]:+.0f}% to {bycity.iloc[-1]:+.0f}%. Only cities with 2 or more stations can be checked.", S)
rep.result("H2 neighbours on missing days (%)", float(overall))
print("H2: at least 5% different ->", "size", "passes" if abs(overall) >= 5 else "fails", "; range excludes zero:", bool(lo > 0 or hi < 0))

# %%
p["level"] = p.groupby("station").other.rank(pct=True)
g = p.groupby(np.minimum((p.level * 10).astype(int), 9)).miss.mean() * 100
fig, ax = new(8, 3.4)
ax.bar((g.index + 1).astype(str), g.values); ax.set_xlabel("tenth of neighbour level (1 cleanest, 10 dirtiest)"); ax.set_ylabel("station missing (%)")
rep.fig(fig, "missing_vs_level", f"A station is missing on {g.iloc[0]:.1f}% of its city's cleanest tenth of days and {g.iloc[-1]:.1f}% of the dirtiest tenth.", S)

# %%
both = pd.crosstab(sd["PM2.5"].isna().map({True: "PM2.5 missing", False: "PM2.5 present"}), sd["NO2"].isna().map({True: "NO2 missing", False: "NO2 present"}), normalize="index") * 100
fig, ax = new(8, 3)
both.plot.barh(ax=ax, stacked=True); ax.set_xlabel("share of station-days (%)"); ax.set_ylabel("")
rep.fig(fig, "missing_together", f"When PM2.5 is missing, NO2 is also missing {both.loc['PM2.5 missing', 'NO2 missing']:.0f}% of the time, against {both.loc['PM2.5 present', 'NO2 missing']:.0f}% otherwise, so whole-station outages are common and other sensors at the same site are a weak backup.", S)

# %% [markdown]
# ## 3. Can a neighbour stand in?

# %%
pairs = []
for c, cols in city.groupby(city).groups.items():
    if len(cols) > 1:
        C = L[cols].corr(min_periods=90).to_numpy()
        pairs += [(c, v) for v in C[np.triu_indices(len(cols), 1)] if np.isfinite(v)]
pairs = pd.DataFrame(pairs, columns=["City", "r"])
top = pairs.City.value_counts().head(8).index
fig, ax = new(9, 4)
ax.boxplot([pairs.r[pairs.City == c] for c in top]); ax.set_xticks(range(1, len(top) + 1), top, rotation=20); ax.set_ylabel("correlation of two stations")
rep.fig(fig, "station_correlation", f"Two stations in one city move together with a median correlation of {pairs.r.median():.2f}, from {pairs.groupby('City').r.median().min():.2f} to {pairs.groupby('City').r.median().max():.2f} across cities.", S)

# %%
sm = w.loc["2019"].mean().where(w.loc["2019"].count() > 270).dropna()
many = city[sm.index].value_counts(); many = many[many >= 3].index
fig, ax = new(9, 4)
for i, c in enumerate(many):
    ax.scatter(np.full((city[sm.index] == c).sum(), i), sm[city[sm.index] == c], alpha=.6)
ax.set_xticks(range(len(many)), many, rotation=20); ax.set_ylabel("station mean PM2.5 in 2019")
sp = sm.groupby(city[sm.index]).agg(["min", "max"]).loc[many]
r = (sp["max"] / sp["min"]).sort_values()
rep.fig(fig, "station_spread", f"Inside one city, station averages for 2019 differ by up to {r.iloc[-1]:.1f} times ({r.index[-1]}), so which stations report matters as much as how many.", S)

# %%
mm = L.stack().groupby([L.stack().index.get_level_values(0).month, city.reindex(L.stack().index.get_level_values(1)).to_numpy()]).mean().unstack()
show = [c for c in ["Delhi", "Lucknow", "Kolkata", "Mumbai", "Hyderabad", "Bengaluru"] if c in mm]
fig, ax = new(8, 4)
for c in show:
    ax.plot(mm.index, np.expm1(mm[c]), marker="o", label=c)
ax.set_xlabel("month"); ax.set_ylabel("typical PM2.5 (ug/m3)"); ax.legend(ncol=2)
sw = np.expm1(mm[show]).max() / np.expm1(mm[show]).min()
rep.fig(fig, "season", f"The season is large: the dirtiest month is {sw.max():.1f} times the cleanest in {sw.idxmax()}, so a station missing its winter looks far cleaner than it is.", S)

# %% [markdown]
# ## 4. Headline one: which city is dirtiest?
# **Why:** the usual notebook sorts the city file's averages over all years. I compute 2019 (the last full year) under ten rules, each defensible.
# **Guess H3:** at least 3 cities move by 3 or more places between rules.

# %%
S = "2. City ranking under different rules"
naive = cd.groupby("City")["PM2.5"].mean().sort_values(ascending=False)
fig, ax = new(8, 6)
barh(ax, naive, "average of the city file, all years (ug/m3)")
rep.fig(fig, "naive_ranking", f"The usual chart puts {naive.index[0]} first at {naive.iloc[0]:.0f} and {naive.index[-1]} last at {naive.iloc[-1]:.0f}, mixing cities with 5 months of data and cities with 5 years.", S)

# %%
T = city_rules(w, alive, city, cd)
R = T.rank(ascending=False)
# compare ranks among cities every rule can score, so a dropped city does not shift the others
common = T.dropna().index
Rc = T.loc[common].rank(ascending=False)
ordc = Rc.median(axis=1).sort_values().index
fig, ax = new(10, 6.5)
ax.imshow(Rc.loc[ordc].to_numpy(), aspect="auto", cmap="viridis_r")
for i in range(len(ordc)):
    for j in range(Rc.shape[1]):
        v = Rc.loc[ordc].iat[i, j]
        ax.text(j, i, int(round(v)), ha="center", va="center", fontsize=8, color="white" if v > len(common) / 2 else "black")
ax.set_xticks(range(Rc.shape[1]), Rc.columns, rotation=35, ha="right"); ax.set_yticks(range(len(ordc)), ordc); ax.grid(False)
span = (Rc.max(1) - Rc.min(1)).sort_values(ascending=False)
moved = int((span >= 3).sum())
rep.fig(fig, "rank_under_rules", f"Rank among the {len(common)} cities that every rule can score (1 is dirtiest): {moved} cities move by 3 or more places between rules; {span.index[0]} moves the most ({int(Rc.loc[span.index[0]].min())} to {int(Rc.loc[span.index[0]].max())}).", S)
rep.result("H3 cities moving 3+ rank places", moved)
rep.result("cities ranked under every rule", int(len(common)))
print("H3 ->", "held" if moved >= 3 else "failed")
print("cities dropped by at least one rule:", sorted(set(T.index) - set(common)))

# %%
Ty = T.drop(columns="city file, all years mixed")  # same year only for the spread
v = Ty.loc[Ty.mean(axis=1).sort_values(ascending=False).index]
fig, ax = new(8, 7)
y = np.arange(len(v))
ax.hlines(y, v.min(1), v.max(1), color="C0", lw=3)
ax.plot(v["all station-days"], y, "ko", ms=4, label="all station-days, 2019")
ax.set_yticks(y, v.index); ax.invert_yaxis(); ax.set_xlabel("PM2.5 across rules (ug/m3)"); ax.legend()
wide_ = (v.max(1) - v.min(1)) / v["all station-days"] * 100
rep.fig(fig, "value_range_by_rule", f"Using 2019 data only, the same city can still read very differently: {wide_.idxmax()} spans {v.loc[wide_.idxmax()].min():.0f} to {v.loc[wide_.idxmax()].max():.0f} ug/m3, and the median city spans {wide_.median():.0f}% of its value.", S)

# %%
eff = (Rc.sub(Rc["all station-days"], axis=0)).abs().mean().drop("all station-days").sort_values(ascending=False)
fig, ax = new(8, 4)
barh(ax, eff, "average places moved, against using all 2019 station-days")
rep.fig(fig, "which_rule_moves_ranks", f"The choice that moves ranks most is '{eff.index[0]}' ({eff.iloc[0]:.1f} places on average); the smallest is '{eff.index[-1]}' ({eff.iloc[-1]:.1f}).", S)

# %%
cov = (w.loc["2019"].count().groupby(city).sum() / alive.loc["2019"].sum().groupby(city).sum()).reindex(T.index) * 100
fig, ax = new(8, 4)
ax.scatter(cov, (Ty.max(1) - Ty.min(1)))
for c in (Ty.max(1) - Ty.min(1)).sort_values().tail(4).index:
    ax.annotate(c, (cov[c], Ty.loc[c].max() - Ty.loc[c].min()), fontsize=8)
ax.set_xlabel("station-days with PM2.5 in 2019 (%)"); ax.set_ylabel("spread across rules (ug/m3)")
rc = cov.corr(Ty.max(1) - Ty.min(1), method="spearman")
rep.fig(fig, "coverage_vs_spread", f"Rank correlation between a city's 2019 coverage and its spread across rules is {rc:+.2f} over {cov.notna().sum()} cities.", S)

# %%
since = w.apply(pd.Series.first_valid_index)
old = (since <= "2016-12-31").to_numpy()
fig, ax = new(10, 3.6, 1, 3)
comp = {}
for a, c in zip(ax, ["Delhi", "Bengaluru", "Hyderabad"]):
    cols = city.index[city == c]
    allm = w[cols].resample("YS").mean().mean(axis=1)
    fix = w[[s for s in cols if since[s] <= pd.Timestamp("2016-12-31")]].resample("YS").mean().mean(axis=1)
    a.plot(allm.index.year, allm, marker="o", label="every station"); a.plot(fix.index.year, fix, marker="o", label="stations open by 2016"); a.set_title(c)
    comp[c] = float(100 * (allm.iloc[-2] / fix.iloc[-2] - 1))
ax[0].set_ylabel("PM2.5 (ug/m3)"); ax[0].legend(fontsize=8)
rep.fig(fig, "network_growth", "In 2019 the full network differs from the stations already open by 2016 by " + ", ".join(f"{v:+.1f}% in {k}" for k, v in comp.items()) + ": part of any multi-year trend is the network changing.", S)

# %% [markdown]
# ## 5. Headline two: how big was the lockdown drop?
# India's first national lockdown started on 25 March 2020. The window used here is 25 March to 31 May.
# **Guess H4:** Delhi's PM2.5 drop is between 20% and 60% under every specification.
# **Guess H5:** for at least a third of cities, the estimates from different specifications span more than 10 percentage points.

# %%
S = "3. The lockdown drop"
day = w.T.groupby(city).mean().T
fig, ax = new(10, 3.8)
for yr, col in [(2019, "0.6"), (2020, "C3")]:
    x = day.loc[f"{yr}-01-01":f"{yr}-06-30", "Delhi"].rolling(7, min_periods=3).mean()
    ax.plot(x.index.dayofyear, x, color=col, label=str(yr))
ax.axvline(LOCK.dayofyear, ls="--", color="k"); ax.set_xlabel("day of year (dashed line: 25 March 2020)"); ax.set_ylabel("Delhi PM2.5, 7-day mean"); ax.legend()
b = day.loc[window(2020), "Delhi"].mean(); a = day.loc[window(2019), "Delhi"].mean()
rep.fig(fig, "delhi_two_years", f"Delhi averaged {b:.0f} ug/m3 in the 2020 window against {a:.0f} in the same days of 2019, a change of {100*(b/a-1):+.0f}%.", S)

# %%
pre = day.loc["2020-01-01":"2020-03-24"].mean(); post = day.loc[window(2020)].mean()
ba = (100 * (post / pre - 1)).dropna()
yy = (100 * (day.loc[window(2020)].mean() / day.loc[window(2019)].mean() - 1)).dropna()
both = pd.concat([ba, yy], axis=1, keys=["before and after, 2020", "same window, 2019 to 2020"]).dropna().sort_values("same window, 2019 to 2020")
fig, ax = new(8, 6)
both.plot.barh(ax=ax, legend=False); ax.set_xlabel("change in PM2.5 (%)"); ax.set_ylabel(""); fig.legend(loc="outside upper center", ncol=2, fontsize=8)
gapm = (both.iloc[:, 0] - both.iloc[:, 1]).median()
rep.fig(fig, "before_after_vs_year", f"Comparing before and after 25 March mixes in the normal spring clean-up: the median city looks {abs(gapm):.0f} points {'better' if gapm < 0 else 'worse'} that way than against the same days of 2019.", S)

# %%
spec = lockdown_specs(w, city, cd)
g = spec.groupby("City").change
summ = g.agg(["median", "min", "max", "count"]).sort_values("median")
summ = summ[summ["count"] >= 30]
fig, ax = new(8, 6.5)
y = np.arange(len(summ))
ax.hlines(y, summ["min"], summ["max"], lw=3); ax.plot(summ["median"], y, "ko", ms=4); ax.axvline(0, color="k", lw=.8)
ax.set_yticks(y, summ.index); ax.invert_yaxis(); ax.set_xlabel("PM2.5 change across specifications (%)")
rng = summ["max"] - summ["min"]
share10 = float((rng > 10).mean())
rep.fig(fig, "lockdown_spec_range", f"Across up to {int(summ['count'].max())} specifications per city, the median span of the lockdown estimate is {rng.median():.0f} points and {share10:.0%} of the {len(summ)} cities span more than 10; {int(((summ['min'] < 0) & (summ['max'] > 0)).sum())} cities can be shown either improving or worsening.", S)
rep.result("H5 cities spanning over 10 points (%)", 100 * share10)
rep.result("lockdown cities whose sign depends on choices", int(((summ["min"] < 0) & (summ["max"] > 0)).sum()))
print("H5 ->", "held" if share10 >= 1 / 3 else "failed")

# %% [markdown]
# **Why the longest bar belongs to Mumbai.** Only one Mumbai station reported in the 2019 window, so "same stations both years" rests on that single monitor.

# %%
mum = spec[(spec.City == "Mumbai") & (spec.statistic == "mean") & (spec.coverage == 0.75) & (spec.baseline == "2019")].set_index("source").change
rep.result("Mumbai change, the one matched station (%)", float(mum["same stations both years"]))
rep.result("Mumbai change, city file (%)", float(mum["city file"]))
print(mum)

# %%
dl = spec[spec.City == "Delhi"].sort_values("change").reset_index(drop=True)
fig, ax = new(9, 4)
for s, gg in dl.groupby("source"):
    ax.scatter(gg.index, gg.change, s=14, label=s)
ax.set_xlabel("specification, sorted"); ax.set_ylabel("Delhi change (%)"); ax.legend(fontsize=8)
held = bool((dl.change.between(-60, -20)).all())
rep.fig(fig, "delhi_spec_curve", f"Delhi's drop runs from {-dl.change.max():.0f}% to {-dl.change.min():.0f}% over {len(dl)} specifications, median {-dl.change.median():.0f}%.", S)
rep.result("Delhi lockdown drop median (%)", float(-dl.change.median()))
rep.result("Delhi lockdown drop smallest (%)", float(-dl.change.max()))
rep.result("Delhi lockdown drop largest (%)", float(-dl.change.min()))
print("H4 ->", "held" if held else "failed")

# %%
dims = ["source", "statistic", "coverage", "baseline"]
mv = {}
for d_ in dims:
    keys = ["City"] + [k for k in dims if k != d_]
    s = spec.groupby(keys).change.agg(["max", "min"])
    mv[d_] = float((s["max"] - s["min"]).median())
mv = pd.Series(mv).sort_values(ascending=False)
fig, ax = new(8, 3.2)
barh(ax, mv, "typical movement when only this choice changes (points)")
rep.fig(fig, "which_choice_moves_lockdown", f"Changing only the {mv.index[0]} moves a city's estimate by a typical {mv.iloc[0]:.1f} points; changing only the {mv.index[-1]} moves it {mv.iloc[-1]:.1f}.", S)

# %%
fig, ax = new(9, 3.8)
bb = spec.groupby(["baseline", "City"]).change.median().unstack(0)
bb = bb.loc[summ.index.intersection(bb.index)]
bb.plot.bar(ax=ax, legend=False); ax.set_ylabel("change (%)"); ax.set_xlabel(""); fig.legend(loc="outside upper center", ncol=3, fontsize=8)
md = bb.median()
rep.fig(fig, "lockdown_by_baseline", "The median city's change is " + ", ".join(f"{v:+.0f}% against {k}" for k, v in md.items()) + ".", S)

# %%
n20 = w.loc[window(2020)].count().gt(0).groupby(city).sum(); n19 = w.loc[window(2019)].count().gt(0).groupby(city).sum()
nn = pd.DataFrame({"2019 window": n19, "2020 window": n20})
nn = nn[nn["2019 window"] + nn["2020 window"] > 0].sort_values("2020 window", ascending=False)
fig, ax = new(9, 3.8)
nn.plot.bar(ax=ax); ax.set_ylabel("stations reporting"); ax.set_xlabel("")
rep.fig(fig, "lockdown_station_mix", f"The two windows are not the same network: {int(((nn['2020 window'] != nn['2019 window']) & (nn['2019 window'] > 0)).sum())} cities changed their number of reporting stations and {int((nn['2019 window'] == 0).sum())} had none in 2019.", S)

# %% [markdown]
# ## 6. Verdicts

# %%
for k in ["H1 missing days in gaps of 7+ days (%)", "H2 neighbours on missing days (%)", "H3 cities moving 3+ rank places", "H5 cities spanning over 10 points (%)"]:
    print(k, "=", round(rep.res[k], 2))
rep.result("H1 verdict", "held" if rep.res["H1 missing days in gaps of 7+ days (%)"] > 50 else "failed")
h2_clear = lo > 0 or hi < 0
rep.result("H2 verdict", "failed" if abs(overall) < 5 else ("held" if h2_clear else "split: size passes, range includes zero"))
rep.result("H3 verdict", "held" if rep.res["H3 cities moving 3+ rank places"] >= 3 else "failed")
rep.result("H4 verdict", "held" if held else "failed")
rep.result("H5 verdict", "held" if rep.res["H5 cities spanning over 10 points (%)"] >= 100 / 3 else "failed")
{k: v for k, v in rep.res.items() if k.endswith("verdict")}
