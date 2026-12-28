# %% [markdown]
# # Penn World Table, part 1: audit, clean, explore, and test written-down guesses
#
# **The job of this notebook.** Check the numbers, look at convergence the classic way, and test nine guesses that I write down **before** looking at the evidence. Each verdict is computed from the data, so the text cannot drift from the numbers.
#
# **The key words.** **Beta convergence**: poorer countries grow faster, so the slope of growth on starting income is negative. **Sigma convergence**: the spread of incomes across countries shrinks over time. **Conditional convergence**: poorer countries grow faster once we hold other things (saving, schooling, population growth) equal. **Catching up**: growing faster than the USA over the same period.
#
# **Sealed data rule.** Only the development part is used for any model later. For this exploration I use the whole table for the descriptive convergence pictures (they only describe the past and train nothing), and I use the development part for anything that feeds a model.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy.stats import spearmanr
from reportkit import Report
from nbutil import paths, say, verdict, style, BLUE, RED, GREY, GREEN, ORANGE
import pw
style(); PROJ = paths(HERE); rep = Report(PROJ)
d = pw.long_panel(); p = pw.build(); dev, exam, hid = pw.split(p)
rng = np.random.default_rng(0)
print("country-years", len(d), "| forecast rows", len(p), "| dev rows", len(dev), "| exam rows", len(exam), "| hidden countries", len(hid))

# %% [markdown]
# ## Guesses, written before any test
# 1. **H1.** From 1960 to 1990 there was no unconditional convergence: the slope of growth on starting income is zero or positive.
# 2. **H2.** From 1990 to 2019 the slope turns negative (poorer countries grew faster).
# 3. **H3.** Controlling for investment, human capital and population growth makes the slope more negative than without controls (conditional convergence is stronger).
# 4. **H4.** The spread of log income across countries (sigma) fell between 2000 and 2019 by more than 5%.
# 5. **H5.** Past growth predicts future growth: the correlation of growth over the last 5 years with growth over the next 5 is above 0.3.
# 6. **H6.** Neighbouring origin years are near copies: the correlation of the 5-year target at t and t+1 within a country is above 0.8.
# 7. **H7.** Common world shocks matter: origin-year averages alone explain more than 15% of the variance of 5-year growth.
# 8. **H8.** Countries in the poorest quarter in 1990 were not more likely to catch up the USA than countries in the second poorest quarter.
# 9. **H9.** Investment share is positively related to later growth (rank correlation above 0.1).
#
# Verdicts come at the end of the notebook.

# %% [markdown]
# ## 1. Audit: duplicates, impossible values, units
# **Why:** before any chart I check that nothing is double counted or impossible.

# %%
checks = {
    "duplicate country-year rows": int(d.duplicated(["countrycode", "year"]).sum()),
    "rows with population <= 0": int((d["pop"] <= 0).sum()),
    "rows with income per person <= 0": int((d.y <= 0).sum()),
    "country codes with more than one name": int((d.groupby("countrycode").country.nunique() > 1).sum()),
    "rows where USA reference is missing": int(d.ly_usa.isna().sum()),
    "income per person above 200,000 dollars": int((d.y > 200000).sum()),
}
for k, v in checks.items(): rep.result("audit: " + k, v)
fig, ax = plt.subplots(figsize=(8, 3)); ax.axis("off")
t = ax.table(cellText=[[k, str(v)] for k, v in checks.items()], colLabels=["check", "count"], loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.4)
rep.fig(fig, "audit_checks", f"Audit counts: {sum(v>0 for v in checks.values())} of {len(checks)} checks find anything. Duplicate rows: {checks['duplicate country-year rows']}; non-positive income per person: {checks['rows with income per person <= 0']}; incomes above 200,000 dollars (small oil or finance economies): {checks['income per person above 200,000 dollars']} rows.", "1. Audit")

# %% [markdown]
# ## 2. The classic picture: sigma convergence
# **Why:** if rich and poor countries get closer, the spread of log incomes should shrink. I use a fixed set of countries (those with data in every year from 1970) so the set does not change under me.

# %%
cc = d[d.year >= 1970].groupby("countrycode").ly.apply(lambda s: s.notna().all()); keep = cc[cc].index
sig_all = d[d.year >= 1970].groupby("year").ly.std(); sig_fix = d[d.countrycode.isin(keep) & (d.year >= 1970)].groupby("year").ly.std()
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.plot(sig_all.index, sig_all.values, color=GREY, label="all countries with data that year"); ax.plot(sig_fix.index, sig_fix.values, color=BLUE, label=f"fixed set of {len(keep)} countries (data every year since 1970)")
ax.set_ylabel("standard deviation of log income per person"); ax.set_xlabel("year"); ax.legend(fontsize=8)
s00, s19 = sig_fix[2000], sig_fix[2019]; peak = sig_fix.idxmax()
rep.result("sigma fixed 2000", float(s00)); rep.result("sigma fixed 2019", float(s19)); rep.result("sigma fixed peak year", int(peak))
rep.fig(fig, "sigma_convergence", f"For the fixed set the spread peaks in {peak} at {sig_fix.max():.2f}, is {s00:.2f} in 2000 and {s19:.2f} in 2019 (a {100*(s19/s00-1):+.1f}% change). The all-country line moves differently because countries join the table over time.", "2. Convergence, the classic way")

# %% [markdown]
# ## 3. Beta convergence in three eras
# **Why:** the classic test. For each country take the average yearly growth over an era and compare it with log income at the start. A negative slope means poorer countries grew faster. I use bootstrap ranges (resample countries 400 times) so the range is honest about how few countries there are.

# %%
def era(y0, y1, df=d):
    a = df[df.year == y0].set_index("countrycode").ly; b = df[df.year == y1].set_index("countrycode").ly
    r = pd.DataFrame({"x": a, "g": (b - a) / (y1 - y0)}).dropna()
    r["rel0"] = r.x - df[(df.year == y0) & (df.countrycode == "USA")].ly.iloc[0]
    return r

def slope(r): return np.polyfit(r.rel0, r.g, 1)[0]
def slope_ci(r, B=400):
    ss = [slope(r.sample(len(r), replace=True, random_state=int(i))) for i in rng.integers(0, 10**9, B)]
    return np.percentile(ss, [2.5, 97.5])

eras = {"1960-1990": (1960, 1990), "1990-2019": (1990, 2019), "2000-2023": (2000, 2023)}
beta = {}
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
for ax, (nm, (a, b)) in zip(axs, eras.items()):
    r = era(a, b); s = slope(r); lo, hi = slope_ci(r); beta[nm] = (s, lo, hi, len(r), r)
    ax.scatter(r.rel0, r.g * 100, s=14, color=BLUE, alpha=0.7); xs = np.linspace(r.rel0.min(), r.rel0.max(), 20)
    ax.plot(xs, 100 * np.polyval(np.polyfit(r.rel0, r.g, 1), xs), color=RED)
    ax.set_title(f"{nm}: slope {s:+.4f}\n({lo:+.4f} to {hi:+.4f}), {len(r)} countries", fontsize=8.5); ax.set_xlabel(f"log income gap to USA in {a}")
    rep.result(f"beta {nm}", float(s)); rep.result(f"beta {nm} low", float(lo)); rep.result(f"beta {nm} high", float(hi)); rep.result(f"beta {nm} countries", len(r))
axs[0].set_ylabel("average growth per year (%)")
rep.fig(fig, "beta_three_eras", "Slope of average growth on starting income gap, by era: " + "; ".join(f"{k} {v[0]:+.4f} (range {v[1]:+.4f} to {v[2]:+.4f})" for k, v in beta.items()) + ". A negative slope means poorer countries grew faster.", "2. Convergence, the classic way")

# %% [markdown]
# ## 4. Does the slope depend on the start year? A rolling version
# **Why:** three eras are three choices of mine. Sliding a 20-year window over every start year shows whether the finding is stable or depends on those choices.

# %%
rows = []
for a in range(1960, 2004):
    r = era(a, a + 20); rows.append((a, slope(r), *slope_ci(r, 150), len(r)))
rb = pd.DataFrame(rows, columns=["start", "slope", "lo", "hi", "n"])
fig, ax = plt.subplots(figsize=(8.5, 4))
ax.fill_between(rb.start, rb.lo, rb.hi, color=BLUE, alpha=0.25); ax.plot(rb.start, rb.slope, color=BLUE); ax.axhline(0, color="k", lw=0.8)
ax.set_xlabel("start year of the 20-year window"); ax.set_ylabel("slope of growth on starting income gap")
neg = rb[rb.hi < 0].start
rep.result("rolling windows with a clearly negative slope", int(len(neg)))
rep.fig(fig, "beta_rolling", f"Out of {len(rb)} twenty-year windows, {len(neg)} have a slope whose whole range is below zero (clear convergence){' (first such start year ' + str(int(neg.min())) + ')' if len(neg) else ''}; {int((rb.lo > 0).sum())} have a range fully above zero. The slope was lowest ({rb.slope.min():+.4f}) for windows starting in {int(rb.loc[rb.slope.idxmin(), 'start'])}.", "2. Convergence, the classic way")

# %% [markdown]
# ## 5. Who converges? Growth by starting-income group
# **Why:** a single slope hides that some groups may converge and others not. I cut countries into four equal-sized groups by their income gap in 1990 (the same cut is used everywhere below) and compare average growth and catching up. **A caution:** the groups are fixed by 1990 income, which is itself the result of earlier growth. In the 1960 to 1990 column, countries that grew slowly are more likely to land in the poorest group, so that column is partly built in. The later columns are clean forward looks.

# %%
q = pd.qcut(d[d.year == 1990].set_index("countrycode").rel.dropna(), 4, labels=["poorest quarter", "second", "third", "richest quarter"])
grp = q.rename("grp")
periods = {"1960-1990": (1960, 1990), "1990-2005": (1990, 2005), "2005-2019": (2005, 2019), "2019-2023": (2019, 2023)}
tab = {}
for nm, (a, b) in periods.items():
    r = era(a, b); r = r.join(grp, how="inner"); usa = (d[(d.countrycode == "USA") & (d.year == b)].ly.iloc[0] - d[(d.countrycode == "USA") & (d.year == a)].ly.iloc[0]) / (b - a)
    r["gap"] = r.g - usa; tab[nm] = r.groupby("grp", observed=True).agg(growth=("g", "median"), gap=("gap", "median"), share=("gap", lambda s: (s > 0).mean()), n=("g", "size"))
gg = pd.DataFrame({k: v.growth * 100 for k, v in tab.items()}); sh = pd.DataFrame({k: v.share * 100 for k, v in tab.items()})
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for a_, M, ttl, vm in [(ax[0], gg, "median growth per year (%)", (-4, 4)), (ax[1], sh, "% of countries growing faster than the USA", (0, 100))]:
    a_.imshow(M.values, cmap="RdBu", vmin=vm[0], vmax=vm[1], aspect="auto"); a_.set_xticks(range(4)); a_.set_xticklabels(M.columns); a_.set_yticks(range(4)); a_.set_yticklabels(M.index); a_.grid(False); a_.set_title(ttl)
    for i in range(4):
        for j in range(4): a_.text(j, i, f"{M.values[i,j]:.1f}" if vm[1] == 4 else f"{M.values[i,j]:.0f}", ha="center", va="center", fontsize=9)
for nm in periods:
    for g_ in gg.index: rep.result(f"share catching up {nm} {g_}", float(sh.loc[g_, nm]))
rep.fig(fig, "group_by_period", "Share of countries growing faster than the USA, poorest quarter: " + ", ".join(f"{k} {sh.loc['poorest quarter', k]:.0f}%" for k in sh.columns) + ". Richest quarter: " + ", ".join(f"{k} {sh.loc['richest quarter', k]:.0f}%" for k in sh.columns) + ". Groups are fixed by 1990 income, so the 1960 to 1990 column is partly built in (slow growers end up poor).", "3. Who converges")

# %% [markdown]
# ## 6. Median income gap over time, by group
# **Why:** growth tables are averages; the path of the gap itself shows when a group stopped or started closing in.

# %%
dd = d.join(grp, on="countrycode")
med = dd.dropna(subset=["grp"]).groupby(["year", "grp"], observed=True).rel.median().unstack()
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for c, col in zip(med.columns, [RED, ORANGE, GREEN, BLUE]): ax.plot(med.index, med[c], color=col, label=c)
ax.set_xlabel("year"); ax.set_ylabel("median log income gap to the USA"); ax.axvline(1990, color="k", lw=0.5, ls=":"); ax.legend(fontsize=8)
ch = (med.loc[2023] - med.loc[1990])
rep.fig(fig, "median_gap_by_group", "Change in the median gap 1990 to 2023: " + ", ".join(f"{c} {ch[c]:+.2f}" for c in med.columns) + " (log points; positive means closer to the USA, groups defined by 1990 income and fixed).", "3. Who converges")

# %% [markdown]
# ## 7. Country by country: converging, stuck or falling behind?
# **Why:** groups hide individual countries. For each country with data 1990 to 2019, fit a straight line to its income gap to the USA against time. If the slope is clearly above zero (95% range), it is **converging**; clearly below, **diverging**; otherwise **stuck**. The range allows for year-to-year links (Newey-West errors), so a noisy country is called stuck.

# %%
cls = {}
for c, g in d[(d.year >= 1990) & (d.year <= 2019)].groupby("countrycode"):
    g = g.dropna(subset=["rel"])
    if len(g) < 30: continue
    m = sm.OLS(g.rel.values, sm.add_constant(g.year.values - 1990)).fit(cov_type="HAC", cov_kwds={"maxlags": 4})
    lo, hi = m.conf_int()[1]; sl = m.params[1]
    cls[c] = ("converging" if lo > 0 else "diverging" if hi < 0 else "stuck", sl)
C = pd.DataFrame(cls, index=["club", "slope"]).T.join(grp, how="inner"); C["slope"] = C.slope.astype(float)
ct = pd.crosstab(C.grp, C.club).reindex(columns=["converging", "stuck", "diverging"]).fillna(0)
fig, ax = plt.subplots(figsize=(8, 4)); ct.plot.barh(stacked=True, ax=ax, color=[GREEN, GREY, RED]); ax.set_xlabel("countries"); ax.set_ylabel("")
rep.result("clubs: converging", int((C.club == "converging").sum())); rep.result("clubs: stuck", int((C.club == "stuck").sum())); rep.result("clubs: diverging", int((C.club == "diverging").sum())); rep.result("clubs countries", len(C))
rep.fig(fig, "club_counts", f"Of {len(C)} countries with 1990 to 2019 data, {int((C.club=='converging').sum())} are clearly converging, {int((C.club=='stuck').sum())} stuck and {int((C.club=='diverging').sum())} diverging. Converging share by 1990 group: " + ", ".join(f"{g_} {ct.loc[g_,'converging']/ct.loc[g_].sum():.0%}" for g_ in ct.index) + ".", "3. Who converges")

# %%
rel90 = d[(d.year == 1990)].set_index("countrycode").rel
fig, ax = plt.subplots(figsize=(8, 4.2))
for k, col in [("converging", GREEN), ("stuck", GREY), ("diverging", RED)]:
    s = C[C.club == k]; ax.scatter(rel90.loc[s.index], s.slope * 100, s=16, color=col, label=f"{k} ({len(s)})")
ax.axhline(0, color="k", lw=0.8); ax.set_xlabel("log income gap to the USA in 1990"); ax.set_ylabel("trend of the gap, log points per year x 100"); ax.legend(fontsize=8)
r_ = spearmanr(rel90.loc[C.index], C.slope)[0]
rep.result("rank corr of 1990 gap and gap trend", float(r_))
rep.fig(fig, "club_vs_start", f"Rank correlation between 1990 income gap and the later trend of the gap is {r_:+.2f}: " + ("poorer countries tended to close the gap faster." if r_ < 0 else "poorer countries did not close the gap faster.") + " Colours show the three clubs.", "3. Who converges")

# %% [markdown]
# ## 8. What the growth numbers look like by decade
# **Why:** the target is five-year growth. Its spread and shape decide which score makes sense.

# %%
pp = p.copy(); pp["dec"] = (pp.year // 10 * 10).astype(str) + "s"; pp = pp[pp.year >= 1960]
fig, ax = plt.subplots(figsize=(9, 4.2)); order = sorted(pp.dec.unique())
ax.boxplot([pp[pp.dec == k].g5 * 100 for k in order], tick_labels=order, showfliers=False, patch_artist=True, boxprops=dict(facecolor="#cfe0ea")); ax.axhline(0, color="k", lw=0.7)
ax.set_xlabel("decade of origin year"); ax.set_ylabel("five-year growth (% a year)")
sd = pp.groupby("dec").g5.std() * 100
rep.fig(fig, "growth_by_decade", f"Median five-year growth by origin decade runs from {pp.groupby('dec').g5.median().min()*100:.1f}% to {pp.groupby('dec').g5.median().max()*100:.1f}% a year; the spread is widest in the {sd.idxmax()} ({sd.max():.1f} points sd) and narrowest in the {sd.idxmin()} ({sd.min():.1f}).", "4. The target")

# %%
w = p[p.year >= 1955].groupby("year").g5.agg(["mean", "std", "median"])
fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(w.index, w["mean"] * 100, color=BLUE, label="average across countries"); ax.fill_between(w.index, (w["mean"] - w["std"]) * 100, (w["mean"] + w["std"]) * 100, color=BLUE, alpha=0.2, label="plus or minus one sd")
ax.axvspan(pw.EXAM_FIRST, pw.EXAM_LAST, color=RED, alpha=0.12, label="sealed exam origins"); ax.set_xlabel("origin year t"); ax.set_ylabel("growth over t to t+5 (% a year)"); ax.legend(fontsize=8)
rep.fig(fig, "world_growth_by_year", f"Average five-year growth moves from {w['mean'].max()*100:.1f}% (origin {int(w['mean'].idxmax())}) to {w['mean'].min()*100:.1f}% (origin {int(w['mean'].idxmin())}). The sealed exam origins average {w.loc[pw.EXAM_FIRST:pw.EXAM_LAST,'mean'].mean()*100:.1f}%, against {w.loc[1955:pw.DEV_LAST,'mean'].mean()*100:.1f}% over the development years.", "4. The target")

# %% [markdown]
# ## 9. How much of the target is just the year, or just the country?
# **Why:** if the year alone explains a lot, global shocks dominate and a model that cannot see the future has a low ceiling. If the country alone explains a lot, a model that has seen the country has a big head start over one that has not.

# %%
def r2_group(df, key):
    m = df.groupby(key).g5.transform("mean"); return 1 - ((df.g5 - m) ** 2).sum() / ((df.g5 - df.g5.mean()) ** 2).sum()
dv = p[(p.year >= 1955) & (p.year <= pw.DEV_LAST)]
r_year, r_ctry = r2_group(dv, "year"), r2_group(dv, "countrycode")
two = sm.OLS(dv.g5, pd.get_dummies(dv[["year", "countrycode"]].astype(str), drop_first=True).astype(float).assign(c=1.0)).fit().rsquared
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.bar(["origin year alone", "country alone", "both together"], [r_year * 100, r_ctry * 100, two * 100], color=[BLUE, GREEN, GREY]); ax.set_ylabel("share of variance explained (%)")
rep.result("variance share explained by year", float(r_year)); rep.result("variance share explained by country", float(r_ctry)); rep.result("variance share explained by year and country", float(two))
rep.fig(fig, "variance_share", f"Origin year alone explains {r_year:.1%} of the variance of five-year growth, country alone {r_ctry:.1%}, both {two:.1%}. These are in-sample numbers (they overfit by design) and show how much is common shock and how much is a country's own style.", "4. The target")

# %% [markdown]
# ## 10. Persistence and overlap
# **Why:** two numbers matter for the validation study. First, does recent growth predict later growth (H5)? Second, how alike are neighbouring rows of the same country (H6)? Rows that are near copies make a random split look much better than the truth.

# %%
lagc = []
for L in range(0, 11):
    a = dv.copy(); a["next"] = a.groupby("countrycode").g5.shift(-L)
    lagc.append(a[["g5", "next"]].dropna().corr().iloc[0, 1])
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.plot(range(11), lagc, "o-", color=BLUE); ax.axvline(4.5, color=RED, ls="--", lw=0.8); ax.text(4.7, 0.5, "windows stop overlapping", color=RED, fontsize=8)
ax.set_xlabel("years between two origins of the same country"); ax.set_ylabel("correlation of their five-year growth")
rep.result("target correlation at lag 1", float(lagc[1])); rep.result("target correlation at lag 5", float(lagc[5])); rep.result("target correlation at lag 10", float(lagc[10]))
rep.fig(fig, "target_autocorrelation", f"The five-year growth of one country at origins one year apart correlates at {lagc[1]:.2f}, five years apart {lagc[5]:.2f}, ten years apart {lagc[10]:.2f}. The first four lags share years of the same window, which a random row split treats as unrelated rows.", "5. Persistence and overlap")

# %%
pc = dv[["g5p", "g5"]].dropna(); rho_p = pc.corr().iloc[0, 1]
fig, ax = plt.subplots(figsize=(6.5, 4.5)); hb = ax.hexbin(pc.g5p * 100, pc.g5 * 100, gridsize=40, cmap="Blues", mincnt=1, extent=(-8, 10, -8, 10)); plt.colorbar(hb, label="country-years")
ax.set_xlabel("growth over the last 5 years (% a year)"); ax.set_ylabel("growth over the next 5 years (% a year)")
rep.result("corr past and next 5y growth", float(rho_p))
rep.fig(fig, "persistence_scatter", f"Correlation between the last five years' growth and the next five years' is {rho_p:.2f} across {len(pc):,} country-years. The cloud is wide, so recent growth is only a weak guide.", "5. Persistence and overlap")

# %% [markdown]
# ## 11. Drivers of growth: investment, schooling, population, prices
# **Why:** the textbook says growth should relate to how much a country invests, how educated its people are and how fast its population grows. I check each with a simple binned average (ten equal-sized bins), which shows the shape without forcing a straight line.

# %%
def binned(ax, x, y, name, color=BLUE, n=10):
    t = pd.DataFrame({"x": x, "y": y}).dropna(); t["b"] = pd.qcut(t.x, n, duplicates="drop"); g = t.groupby("b", observed=True).agg(x=("x", "mean"), y=("y", "mean"), s=("y", "sem"))
    ax.errorbar(g.x, g.y * 100, yerr=1.96 * g.s * 100, fmt="o-", color=color); ax.set_xlabel(name); ax.set_ylabel("next 5y growth (% a year)"); return g
fig, axs = plt.subplots(2, 2, figsize=(11, 7.5)); gs = {}
for ax, (c, nm) in zip(axs.ravel(), [("inv", "investment share of GDP"), ("lhc", "log human capital index"), ("popg", "population growth, last 5 years"), ("lpl_gdp", "log price level of GDP")]):
    gs[c] = binned(ax, dv[c], dv.g5, nm)
rhos = {c: spearmanr(dv[[c, "g5"]].dropna())[0] for c in ["inv", "lhc", "popg", "lpl_gdp"]}
for c, v in rhos.items(): rep.result(f"rank corr {c} with growth", float(v))
rep.fig(fig, "drivers_binned", "Rank correlation of next-5-year growth with: " + ", ".join(f"{pw.NAMES[c]} {v:+.2f}" for c, v in rhos.items()) + ". Binned averages with 95% ranges.", "6. Drivers")

# %%
cols = ["g5", "rel", "g5p", "g5pp", "inv", "lhc", "popg", "labsh", "lpl_i", "lpl_gdp", "trade", "emp_pop", "ltfp", "lkap", "avh_k"]
cm = dv[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(8.5, 7)); im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(cols))); ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8); ax.set_yticks(range(len(cols))); ax.set_yticklabels(cols, fontsize=8); plt.colorbar(im)
off = cm.where(~np.eye(len(cols), dtype=bool)).abs().stack(); a_, b_ = off.idxmax(); tg = cm.g5.drop("g5")
rep.fig(fig, "feature_correlations", f"Rank correlations of the target and 14 features. The strongest pair is {a_} and {b_} ({cm.loc[a_, b_]:+.2f}); the target's strongest link is with {tg.abs().idxmax()} ({tg[tg.abs().idxmax()]:+.2f}).", "6. Drivers")

# %% [markdown]
# ## 12. Conditional convergence with controls
# **Why:** H3 says that holding investment, schooling and population growth fixed makes the pull towards the leaders stronger. I regress five-year growth on the income gap with and without these controls, for two eras of origin years, with standard errors clustered by country (rows of one country are alike, so ordinary errors would be too small). To keep rows comparable I use only rows where all controls exist.

# %%
rows = []
for nm, (a, b) in {"1960-1989": (1960, 1989), "1990-2008": (1990, 2008)}.items():
    s = dev[(dev.year >= a) & (dev.year <= b)].dropna(subset=["rel", "inv", "lhc", "popg", "g5"])
    for lab, X in [("no controls", ["rel"]), ("with controls", ["rel", "inv", "lhc", "popg"])]:
        m = sm.OLS(s.g5 * 100, sm.add_constant(s[X])).fit(cov_type="cluster", cov_kwds={"groups": s.countrycode.astype("category").cat.codes})
        lo, hi = m.conf_int().loc["rel"]; rows.append((nm, lab, m.params["rel"], lo, hi, len(s), s.countrycode.nunique()))
cr = pd.DataFrame(rows, columns=["era", "model", "b", "lo", "hi", "n", "countries"])
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ys = np.arange(len(cr))
ax.errorbar(cr.b, ys, xerr=[cr.b - cr.lo, cr.hi - cr.b], fmt="o", color=BLUE); ax.set_yticks(ys); ax.set_yticklabels(cr.era + ", " + cr.model); ax.axvline(0, color="k", lw=0.8); ax.set_xlabel("effect of income gap on growth (points per year per log point)")
for _, r in cr.iterrows(): rep.result(f"cond beta {r.era} {r.model}", float(r.b))
rep.fig(fig, "conditional_beta", "Slope on the income gap (with 95% ranges): " + "; ".join(f"{r.era} {r.model} {r.b:+.2f}" for _, r in cr.iterrows()) + ". Negative: poorer starts grow faster.", "6. Drivers")

# %% [markdown]
# ## 13. Verdicts on the nine guesses
# **Why:** every verdict is computed from numbers made above, and I report the ones that failed.

# %%
b60, b90 = beta["1960-1990"], beta["1990-2019"]
ce = cr.set_index(["era", "model"]).b
H = []
def add(i, ok, why): H.append((f"H{i}", ok, why))
add(1, b60[0] >= 0 or b60[2] >= 0, f"slope 1960-1990 is {b60[0]:+.4f} (range {b60[1]:+.4f} to {b60[2]:+.4f}).")
add(2, b90[0] < 0, f"slope 1990-2019 is {b90[0]:+.4f} (range {b90[1]:+.4f} to {b90[2]:+.4f}).")
add(3, all(ce[(e, "with controls")] < ce[(e, "no controls")] for e in ["1960-1989", "1990-2008"]), "slopes with controls vs without: " + "; ".join(f"{e}: {ce[(e,'with controls')]:+.2f} vs {ce[(e,'no controls')]:+.2f}" for e in ["1960-1989", "1990-2008"]) + ".")
add(4, s19 / s00 - 1 < -0.05, f"sigma went from {s00:.3f} to {s19:.3f} ({100*(s19/s00-1):+.1f}%).")
add(5, rho_p > 0.3, f"correlation of past and next growth is {rho_p:.2f}.")
add(6, lagc[1] > 0.8, f"lag-1 correlation of the target is {lagc[1]:.2f}.")
add(7, r_year > 0.15, f"origin year alone explains {r_year:.1%}.")
poor, sec = sh.loc["poorest quarter", "1990-2005"], sh.loc["second", "1990-2005"]; poor2, sec2 = sh.loc["poorest quarter", "2005-2019"], sh.loc["second", "2005-2019"]
add(8, poor <= sec, f"share catching up 1990-2005: poorest {poor:.0f}% vs second {sec:.0f}%; 2005-2019: poorest {poor2:.0f}% vs second {sec2:.0f}%.")
add(9, rhos["inv"] > 0.1, f"rank correlation of investment share and next growth is {rhos['inv']:+.2f}.")
fig, ax = plt.subplots(figsize=(10, 3.9)); ax.axis("off")
cells = [[h, "RIGHT" if ok else "WRONG", w] for h, ok, w in H]
t = ax.table(cellText=cells, colLabels=["guess", "verdict", "evidence"], colWidths=[0.07, 0.1, 0.83], loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.5)
nright = sum(ok for _, ok, _ in H); rep.result("hypotheses right", nright); rep.result("hypotheses total", len(H))
for h, ok, w in H: rep.result(f"verdict {h}", "RIGHT" if ok else "WRONG")
rep.fig(fig, "hypothesis_verdicts", f"{nright} of {len(H)} written guesses were right: " + ", ".join(f"{h} {'right' if ok else 'wrong'}" for h, ok, _ in H) + ".", "7. Verdicts")
for h, ok, w in H: say(f"**{h}: {'RIGHT' if ok else 'WRONG'}.** {w}")
