# %% [markdown]
# # US air pollution, part 1: trend, season and the monitor-churn gap
#
# Only months before 2014 are loaded here. The final exam months stay sealed until notebook 3.
#
# **The central idea of this study.** Monitors open and close. A plain "average of whatever reported" for a city or a state moves when the set of monitors moves, even if the air did not. The usual fix in price statistics is a **like-for-like index** (also called a matched-model index): compare each monitor only with itself and let the month effects carry the common movement. Here that means fitting `log(value) = monitor level + month effect`. The month effects are the like-for-like index. We then ask how far the plain average and the like-for-like index disagree, and whether the answer changes any conclusion.
#
# **Words used here**
# * **Trend**: the slow movement over years. **Season**: the part that repeats every calendar year. **Leftover (remainder)**: what is neither.
# * **STL**: a standard recipe that splits a monthly series into those three parts. We use its robust version, so one odd month does not bend the trend.
# * **Churn gap**: plain-average change minus like-for-like change over the same years, in percentage points.
#
# ## Hypotheses written before looking (verdicts come at the end of this notebook)
# * **H1 (churn matters).** For the whole country, the plain average and the like-for-like index disagree on the total 2000 to 2013 change by more than 5 percentage points for at least 2 of the 4 gases.
# * **H2 (season dominates ozone).** Season explains more than half of the monthly variation in O3, NO2 and CO, and less than half for SO2.
# * **H3 (who cleaned up most).** SO2 falls the most (more than 40% over the period), CO second, and O3 moves the least (less than 20% in either direction).
# * **H4 (peak months).** O3 peaks in June, July or August; NO2, CO and SO2 peak in December, January or February.
# * **H5 (multi-monitor cities).** In cities with two or more monitors the median churn gap is larger than in the country as a whole (more than 3 percentage points in size).
# * **H6 (dirtier cleans faster).** Cities that started dirtier lost more pollution (negative correlation between starting level and change) for NO2 and SO2.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from statsmodels.tsa.stattools import acf
from reportkit import Report
from data import OUT_DIR, POLS, UNITS, site_month, dev_exam
from analysis import *
sns.set_palette("deep")
rep = Report(OUT_DIR)
t, _sealed = dev_exam(site_month()); del _sealed          # the exam rows are dropped right here
assert t.month.max() < pd.Timestamp("2014-01-01")
FL = floors(t); rep.result("floor per pollutant", {p: round(v, 4) for p, v in FL.items()})
PC = dict(zip(POLS, sns.color_palette("deep", 4)))
pct = lambda d: (np.exp(d) - 1) * 100
rawN, adjN, nsN = group_indices(t, DEV_MONTHS, FL, None)
rawS, adjS, nsS = group_indices(t, DEV_MONTHS, FL, "State")
rawC, adjC, nsC = group_indices(t, DEV_MONTHS, FL, "city")
print(rawN.shape, rawS.shape, rawC.shape)

# %% [markdown]
# ## 1. The whole country: plain average against like-for-like
# **Why:** this is the main picture of the study. Both lines start at zero (log units, so -0.7 means about half). Thin lines are monthly, thick lines are 12-month averages.

# %%
fig, ax = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True)
G = {}
for a, p in zip(ax.ravel(), POLS):
    r, d = rawN[("US", p)], adjN[("US", p)]
    for s, c, lab in ((r, "#e15759", "plain average"), (d, "#4e79a7", "like-for-like")):
        a.plot(s.index, s, color=c, lw=.5, alpha=.4); a.plot(s.index, s.rolling(12, center=True, min_periods=6).mean(), color=c, lw=2, label=lab)
    G[p] = (net_change(r), net_change(d)); a.set_title(f"{p}: {pct(G[p][0]):+.0f}% plain, {pct(G[p][1]):+.0f}% like-for-like"); a.legend(fontsize=8)
ax[0, 0].set_ylabel("log change since 2000"); ax[1, 0].set_ylabel("log change since 2000")
gaps = {p: pct(G[p][0]) - pct(G[p][1]) for p in POLS}
big = max(gaps, key=lambda k: abs(gaps[k]))
rep.fig(fig, "national_raw_vs_adjusted", f"Over 2000 to 2013 the plain national average and the like-for-like index disagree most for {big} ({pct(G[big][0]):+.0f}% against {pct(G[big][1]):+.0f}%, a gap of {gaps[big]:+.0f} points); the gaps for the four gases are " + ", ".join(f"{p} {gaps[p]:+.0f}" for p in POLS) + " points.", "1. Churn")
for p in POLS:
    rep.result(f"national change plain {p} (%)", float(pct(G[p][0]))); rep.result(f"national change like-for-like {p} (%)", float(pct(G[p][1]))); rep.result(f"national churn gap {p} (points)", float(gaps[p]))

# %% [markdown]
# ## 2. Which kind of monitor joined or left?
# **Why:** the gap exists because reporting monitors are not a random sample of all monitors. The difference between the plain average's log and the like-for-like index equals, roughly, the average "usual dirtiness" of the monitors that reported that month. If it drifts down, cleaner places are being added (or dirty ones dropped).

# %%
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3), sharex=True)
drift = {}
for a, p in zip(ax, POLS):
    d = (rawN[("US", p)] - adjN[("US", p)]); a.plot(d.index, d, color=PC[p], lw=.6); a.plot(d.index, d.rolling(12, center=True, min_periods=6).mean(), color="k", lw=1.8)
    a.set_title(p); drift[p] = net_change(d)
ax[0].set_ylabel("plain minus like-for-like (log)")
rep.fig(fig, "composition_drift", "The average usual dirtiness of reporting monitors moved by " + ", ".join(f"{p} {pct(drift[p]):+.0f}%" for p in POLS) + " between the first and last year. A negative number means the reporting set became cleaner and made the plain average fall faster than the air.", "1. Churn")

# %% [markdown]
# ## 3. State by state
# **Why:** are national numbers a fluke of averaging 200 places together? We repeat the comparison for every state with at least 3 monitors and see how spread the gap is.

# %%
rows = []
for (s, p) in rawS.columns:
    if nsS[(s, p)] >= 3:
        rows.append((s, p, nsS[(s, p)], pct(net_change(rawS[(s, p)])) - pct(net_change(adjS[(s, p)])), pct(net_change(adjS[(s, p)]))))
st = pd.DataFrame(rows, columns=["state", "pol", "n", "gap", "adj"]).dropna()
fig, ax = plt.subplots(figsize=(8.5, 4))
sns.boxplot(data=st, x="pol", y="gap", order=POLS, ax=ax, palette=PC); sns.stripplot(data=st, x="pol", y="gap", order=POLS, ax=ax, color="k", size=2.5, alpha=.6)
ax.axhline(0, color="grey"); ax.set_ylabel("plain minus like-for-like change (points)"); ax.set_xlabel("")
med = st.groupby("pol").gap.median()
rep.fig(fig, "state_churn_gap", f"Across {st.state.nunique()} states with 3 or more monitors the median gap is " + ", ".join(f"{p} {med[p]:+.1f}" for p in POLS) + f" points; the widest single gap is {st.gap.abs().max():.0f} points ({st.loc[st.gap.abs().idxmax(),'state']}, {st.loc[st.gap.abs().idxmax(),'pol']}).", "1. Churn")
rep.result("state churn gap: states used", int(st.state.nunique())); rep.result("state churn gap: share |gap| above 10 points", float((st.gap.abs() > 10).mean()))
for p in POLS: rep.result(f"state churn gap median {p} (points)", float(med[p]))

# %% [markdown]
# ## 4. Cities with more than one monitor
# **Why:** inside one city the monitors measure the same air, so a gap there is mostly about *which* monitor was on. Only a few cities qualify, so this is a small but clean test.

# %%
multi = [(c, p) for (c, p) in rawC.columns if nsC[(c, p)] >= 2]
mc = pd.DataFrame([(c, p, nsC[(c, p)], pct(net_change(rawC[(c, p)])), pct(net_change(adjC[(c, p)]))) for c, p in multi], columns=["city", "pol", "n", "raw", "adj"]).dropna()
mc["gap"] = mc.raw - mc.adj
fig, ax = plt.subplots(figsize=(6.6, 5.4))
for p in POLS:
    q = mc[mc.pol == p]; ax.scatter(q.adj, q.raw, s=18 + 10 * q.n, color=PC[p], alpha=.75, label=p)
lim = [mc[["raw", "adj"]].min().min() - 5, mc[["raw", "adj"]].max().max() + 5]; ax.plot(lim, lim, color="grey", ls="--"); ax.set_xlabel("like-for-like change 2000 to 2013 (%)"); ax.set_ylabel("plain average change (%)"); ax.legend()
rep.fig(fig, "multi_city_scatter", f"In {mc.city.nunique()} cities with 2 or more monitors, {(mc.gap.abs()>5).mean()*100:.0f}% of city-gas pairs differ by more than 5 points between plain and like-for-like change (median size {mc.gap.abs().median():.1f} points, largest {mc.gap.abs().max():.0f}). Points on the dashed line agree.", "1. Churn")
rep.result("multi-monitor cities: count", int(mc.city.nunique())); rep.result("multi-monitor cities: median |gap| (points)", float(mc.gap.abs().median())); rep.result("multi-monitor cities: share |gap| above 5", float((mc.gap.abs() > 5).mean()))

# %%
ex = mc.assign(a=mc.gap.abs()).sort_values("a", ascending=False).head(4)
fig, ax = plt.subplots(2, 2, figsize=(11, 6), sharex=True)
for a, (_, r) in zip(ax.ravel(), ex.iterrows()):
    for s, c, lab in ((rawC[(r.city, r.pol)], "#e15759", "plain average"), (adjC[(r.city, r.pol)], "#4e79a7", "like-for-like")):
        a.plot(s.index, s.rolling(6, center=True, min_periods=3).mean(), color=c, lw=1.8, label=lab)
    a.set_title(f"{r.city} ({r.pol}, {int(r.n)} monitors)", fontsize=9); a.legend(fontsize=8)
rep.fig(fig, "multi_city_examples", f"The four widest gaps among multi-monitor cities are " + "; ".join(f"{r.city} {r.pol} ({r.gap:+.0f} points)" for _, r in ex.iterrows()) + ". Lines are 6-month averages in log units.", "1. Churn")

# %% [markdown]
# ## 5. Splitting trend from season
# **Why:** the study's question is about separating the slow part from the repeating part. We apply the STL recipe to the national like-for-like index of each gas: top row is the series, then trend, season, leftover.

# %%
dec = {p: stl(adjN[("US", p)]) for p in POLS}
fig, ax = plt.subplots(4, 4, figsize=(14, 8), sharex=True)
for j, p in enumerate(POLS):
    y = adjN[("US", p)]; tr, se, re = dec[p]
    for i, (s, nm) in enumerate(((y, "series"), (tr, "trend"), (se, "season"), (re, "leftover"))):
        ax[i, j].plot(s.index, s, color=PC[p], lw=1); ax[i, 0].set_ylabel(nm)
    ax[0, j].set_title(p)
vs = {p: (dec[p][0].var(), dec[p][1].var(), dec[p][2].var()) for p in POLS}
rep.fig(fig, "stl_national", "National like-for-like index split by STL. Seasonal swing (max minus min of the season part, log units): " + ", ".join(f"{p} {dec[p][1].max()-dec[p][1].min():.2f}" for p in POLS) + ".", "2. Trend and season")

# %% [markdown]
# ## 6. Season shapes
# **Why:** the calendar pattern of each gas, average for the first and second half of the period.

# %%
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3), sharey=False)
peak = {}
for a, p in zip(ax, POLS):
    se = dec[p][1]; h = len(se) // 2
    for part, c, lab in ((se.iloc[:h], "#9ecae1", "2000 to 2006"), (se.iloc[h:], "#08519c", "2007 to 2013")):
        m = part.groupby(part.index.month).mean(); a.plot(m.index, m.values, color=c, marker="o", ms=3, label=lab)
    m = se.groupby(se.index.month).mean(); peak[p] = int(m.idxmax()); a.set_title(p); a.set_xticks(range(1, 13)); a.set_xlabel("month")
ax[0].set_ylabel("season part (log units)"); ax[0].legend(fontsize=8)
mn = "JFMAMJJASOND"
rep.fig(fig, "season_shapes", "National peak month: " + ", ".join(f"{p} {['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][peak[p]-1]}" for p in POLS) + ". Light line is the first half of the years, dark line the second half.", "2. Trend and season")
for p in POLS: rep.result(f"national peak month {p}", peak[p])

# %% [markdown]
# ## 7. Does each city peak in the same month?
# **Why:** a national average can hide cities that peak at other times of year.

# %%
cities = [(c, p) for (c, p) in adjC.columns if usable(adjC[(c, p)])]
rep.result("series: usable city-gas series", len(cities)); rep.result("series: all city-gas series", int(adjC.shape[1]))
dc = {k: stl(adjC[k]) for k in cities}
pk = pd.DataFrame([(k[1], int(dc[k][1].groupby(dc[k][1].index.month).mean().idxmax())) for k in cities], columns=["pol", "m"])
fig, ax = plt.subplots(1, 4, figsize=(14, 3.2), sharey=False)
for a, p in zip(ax, POLS):
    c = pk[pk.pol == p].m.value_counts().reindex(range(1, 13), fill_value=0); a.bar(c.index, c.values, color=PC[p]); a.set_title(p); a.set_xticks(range(1, 13)); a.set_xlabel("peak month")
ax[0].set_ylabel("city series")
mode = {p: int(pk[pk.pol == p].m.mode().iloc[0]) for p in POLS}; share = {p: float((pk[pk.pol == p].m == mode[p]).mean()) for p in POLS}
rep.fig(fig, "peak_month_by_city", "Most common peak month by gas (month number, share of city series): " + ", ".join(f"{p} {mode[p]} ({share[p]*100:.0f}%)" for p in POLS) + f". {len(cities)} city-gas series were long and complete enough to use.", "2. Trend and season")

# %% [markdown]
# ## 8. How much of the variation is season?
# **Why:** H2. For each city series we compute the share of variance carried by trend, season and leftover (the three parts of STL add up to the series, but their variances do not exactly, so we divide by their sum).

# %%
vsh = []
for k in cities:
    tr, se, re = dc[k]; v = np.array([tr.var(), se.var(), re.var()]); vsh.append([k[1], *(v / v.sum())])
vsh = pd.DataFrame(vsh, columns=["pol", "trend", "season", "leftover"]); mv = vsh.groupby("pol").mean().loc[POLS]
fig, ax = plt.subplots(figsize=(7, 3.8)); b = np.zeros(4)
for c, col in zip(mv.columns, ["#4e79a7", "#f28e2b", "#bab0ac"]):
    ax.bar(mv.index, mv[c] * 100, bottom=b, color=col, label=c); b += mv[c].values * 100
ax.set_ylabel("% of variance (city series average)"); ax.legend(ncol=3, fontsize=8)
rep.fig(fig, "variance_share", "Average share of variance: " + "; ".join(f"{p} trend {mv.loc[p,'trend']*100:.0f}%, season {mv.loc[p,'season']*100:.0f}%, leftover {mv.loc[p,'leftover']*100:.0f}%" for p in POLS) + ".", "2. Trend and season")
for p in POLS: rep.result(f"season share {p}", float(mv.loc[p, "season"])); rep.result(f"trend share {p}", float(mv.loc[p, "trend"]))

# %% [markdown]
# ## 9. Is the season changing over the years?
# **Why:** H-extra. STL lets the seasonal shape drift slowly. If yearly swings shrink, then "same month last year" gets less reliable as a forecast anchor.

# %%
fig, ax = plt.subplots(figsize=(9, 3.8)); amp = {}
for p in POLS:
    se = dec[p][1]; y = se.groupby(se.index.year).agg(lambda x: x.max() - x.min()); amp[p] = y; ax.plot(y.index, y.values / y.iloc[0], marker="o", ms=3, color=PC[p], label=p)
ax.axhline(1, color="grey"); ax.set_ylabel("seasonal swing relative to 2000"); ax.legend(ncol=4)
ch = {p: float(amp[p].iloc[-3:].mean() / amp[p].iloc[:3].mean() - 1) for p in POLS}
rep.fig(fig, "season_amplitude", "Seasonal swing, last three years against first three: " + ", ".join(f"{p} {ch[p]*100:+.0f}%" for p in POLS) + ".", "2. Trend and season")
for p in POLS: rep.result(f"season swing change {p}", ch[p])

# %% [markdown]
# ## 10. The trend itself, city by city
# **Why:** H3 and a picture of how much places differ. Each city's like-for-like change between its first and last 12 months.

# %%
chg = pd.DataFrame([(k[0], k[1], pct(net_change(adjC[k]))) for k in cities], columns=["city", "pol", "chg"]).dropna()
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
for a, p in zip(ax, POLS):
    v = chg[chg.pol == p].chg; a.hist(v, bins=25, color=PC[p]); a.axvline(0, color="k", lw=1); a.axvline(v.median(), color="crimson", ls="--"); a.set_title(f"{p}: median {v.median():+.0f}%"); a.set_xlabel("% change 2000 to 2013")
ax[0].set_ylabel("cities")
medc = chg.groupby("pol").chg.median()
rep.fig(fig, "city_change_hist", "City medians of change over the period: " + ", ".join(f"{p} {medc[p]:+.0f}%" for p in POLS) + f". Share of cities where the gas fell: " + ", ".join(f"{p} {(chg[chg.pol==p].chg<0).mean()*100:.0f}%" for p in POLS) + ".", "3. Who changed")
for p in POLS: rep.result(f"city median change {p} (%)", float(medc[p]))

# %% [markdown]
# ## 11. Do the dirtiest places clean up fastest?
# **Why:** H6. If starting level and change are linked, a single national slope hides two stories.

# %%
lev = {}
for pol in POLS:
    Ws = make_wide(t, pol, DEV_MONTHS); site_city = t.drop_duplicates("site").set_index("site").city.reindex(Ws.columns)
    for c, cols in site_city.groupby(site_city).groups.items():
        v = Ws[list(cols)].iloc[:36].stack()
        if len(v) >= 12: lev[(c, pol)] = float(np.log(max(v.mean(), FL[pol])))
lv = pd.Series(lev).rename("lvl").reset_index().rename(columns={"level_0": "city", "level_1": "pol"}).merge(chg, on=["city", "pol"])
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4)); rho = {}
for a, p in zip(ax, POLS):
    q = lv[lv.pol == p]; a.scatter(q.lvl, q.chg, s=14, color=PC[p], alpha=.7); rho[p] = float(q[["lvl", "chg"]].corr(method="spearman").iloc[0, 1]); a.set_title(f"{p}: rank correlation {rho[p]:+.2f}"); a.set_xlabel("starting level (log)")
ax[0].set_ylabel("% change")
rep.fig(fig, "start_vs_change", "Rank correlation between a city's starting level (its first 3 years) and its later change: " + ", ".join(f"{p} {rho[p]:+.2f}" for p in POLS) + ". Negative means dirtier cities fell more.", "3. Who changed")
for p in POLS: rep.result(f"start-vs-change rank correlation {p}", rho[p])

# %% [markdown]
# ## 12. Do the gases move together?
# **Why:** gives a feel for whether one policy would show up in several gases at once.

# %%
cw = chg.pivot(index="city", columns="pol", values="chg")[POLS]
fig, ax = plt.subplots(figsize=(4.8, 4)); cm_ = cw.corr(method="spearman")
sns.heatmap(cm_, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, ax=ax); ax.grid(False)
off = cm_.where(~np.eye(4, dtype=bool)).stack(); pair = off.abs().idxmax()
rep.fig(fig, "trend_correlation", f"Across {len(cw.dropna())} cities with all four gases, the strongest link between trends is {pair[0]} with {pair[1]} ({off[pair]:+.2f}); the weakest absolute link is {off.abs().min():.2f}.", "3. Who changed")

# %% [markdown]
# ## 13. What the leftover looks like
# **Why:** the leftover decides how we must test for change points later. If leftovers in neighbouring months are strongly linked, a naive test sees breaks that are not there.

# %%
fig, ax = plt.subplots(1, 4, figsize=(14, 3), sharey=True); a1 = {}
for a, p in zip(ax, POLS):
    ac = acf(dec[p][2], nlags=12); a.bar(range(13), ac, color=PC[p]); a.set_title(p); a.set_xlabel("lag (months)"); a1[p] = float(ac[1])
ax[0].set_ylabel("correlation with the leftover n months earlier")
rep.fig(fig, "leftover_acf", "Correlation of each month's leftover with the previous month: " + ", ".join(f"{p} {a1[p]:+.2f}" for p in POLS) + ". Values this far from zero mean neighbouring months are not independent, so the change-point test in notebook 2 is calibrated on correlated noise.", "2. Trend and season")
for p in POLS: rep.result(f"leftover lag-1 correlation {p}", a1[p])

# %% [markdown]
# ## 14. Verdicts on the hypotheses
# Computed from the numbers above. Where a hypothesis fails, it says so.

# %%
H = []
H.append(("H1 churn matters nationally", f"|gap| above 5 points for {sum(abs(gaps[p])>5 for p in POLS)} of 4 gases", sum(abs(gaps[p]) > 5 for p in POLS) >= 2))
H.append(("H2 season dominates O3, NO2, CO but not SO2", "season share " + ", ".join(f"{p} {mv.loc[p,'season']*100:.0f}%" for p in POLS), all(mv.loc[p, "season"] > .5 for p in ["O3", "NO2", "CO"]) and mv.loc["SO2", "season"] < .5))
nat = {p: pct(G[p][1]) for p in POLS}
H.append(("H3 SO2 falls most, CO next, O3 under 20%", ", ".join(f"{p} {nat[p]:+.0f}%" for p in POLS), nat["SO2"] < -40 and nat["CO"] < nat["NO2"] and abs(nat["O3"]) < 20))
sm_ = lambda p: peak[p] in (6, 7, 8); wm = lambda p: peak[p] in (12, 1, 2)
H.append(("H4 O3 peaks in summer; NO2, CO, SO2 in winter", ", ".join(f"{p} peak {peak[p]}" for p in POLS), sm_("O3") and all(wm(p) for p in ["NO2", "CO", "SO2"])))
H.append(("H5 multi-monitor cities have larger gaps than the country", f"median |gap| {mc.gap.abs().median():.1f} points", mc.gap.abs().median() > 3))
H.append(("H6 dirtier cities clean faster (NO2 and SO2)", f"NO2 {rho['NO2']:+.2f}, SO2 {rho['SO2']:+.2f}", rho["NO2"] < 0 and rho["SO2"] < 0))
for h in H: rep.result("verdict: " + h[0], {"evidence": h[1], "held": bool(h[2])})
fig = verdict_fig(H)
rep.fig(fig, "hypothesis_verdicts", f"{sum(h[2] for h in H)} of {len(H)} hypotheses held: " + ", ".join(f"{h[0].split()[0]} {'held' if h[2] else 'failed'}" for h in H) + ".", "4. Verdicts")
