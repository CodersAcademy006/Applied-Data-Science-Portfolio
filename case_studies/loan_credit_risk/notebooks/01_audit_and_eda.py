# %% [markdown]
# # Loan and credit risk, part 1: audit, clean and explore
#
# Three jobs:
# 1. **Clean** with logged rules, and lock away a 20% exam set that I will not look at until notebook 03. Everything below uses only the other 80% ("practice rows").
# 2. **Write down guesses first**, then test them. Each guess is a sentence with a number in it, so it can be wrong. Verdicts are computed at the end of the notebook, computed by code.
# 3. **Explore** what drives default, always with counts and 95% ranges so a small group is not mistaken for a pattern.
#
# **Why a locked exam from the start.** If I explored all rows, my guesses and my model choices would quietly learn from the exam rows. Then the final score would be too friendly. A fixed random 20% (stratified, so it has the same default share) is set aside by `split_exam` in `src/lcr.py`.
#
# **Words.** **95% range** = the span a share could plausibly take if I drew the same number of loans again (Wilson interval). **Rank correlation** (Spearman) = 1 when two columns rise together in order, 0 when unrelated.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score
from reportkit import Report
from lcr import *
pd.set_option("display.width", 170, "display.max_columns", 30)
plt.rcParams["axes.formatter.limits"] = (-12, 12)   # plain numbers, no 1e6 multipliers
rep = Report("/tmp/lcr_smoke" if SMOKE else PROJ)
d_all, log, i_dev, i_ex = load()
raw_n = len(load_raw())
dev = d_all.iloc[i_dev].reset_index(drop=True)
base = dev.y.mean()
print("practice rows", len(dev), "| exam rows locked away", len(i_ex), "| practice default rate", round(base * 100, 2), "%")

# %% [markdown]
# ## 1. Cleaning, with a log
# **Why a log:** each rule removes rows; a reader should see which rule cost how many, and why.

# %%
SEC = "1. Cleaning and the locked exam"
log_df = pd.DataFrame(log, columns=["rule", "rows removed"]); log_df.loc[len(log_df)] = ["rows left after cleaning", len(d_all)]
print(log_df.to_string(index=False))
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.barh(log_df.rule[:-1][::-1], log_df["rows removed"][:-1][::-1], color="#c0504d")
for i, v in enumerate(log_df["rows removed"][:-1][::-1]): ax.text(v, i, f" {v}", va="center")
ax.set_xlabel("rows removed"); ax.set_title(f"Cleaning rules ({raw_n:,} rows in, {len(d_all):,} out)")
rep.fig(fig, "cleaning_log", f"Three rules took {raw_n - len(d_all)} rows out ({(raw_n - len(d_all)) / raw_n * 100:.2f}% of the file); the biggest is '{log_df.rule[log_df['rows removed'][:-1].idxmax()]}' at {int(log_df['rows removed'][:-1].max())} rows. {len(d_all):,} rows remain.", SEC)
rep.result("rows after cleaning", len(d_all)); rep.result("default rate % (all cleaned rows)", round(d_all.y.mean() * 100, 2))
rep.result("practice rows", len(dev)); rep.result("exam rows", len(i_ex))

# %% [markdown]
# **Decision 1 (missing values).** I do **not** fill the gaps in the table. Notebook 02 compares three ways of handling them as a proper experiment. Here I only record where the gaps are.
#
# **Decision 2 (income outliers).** A few incomes are huge (millions). They are plausible as real data (rich applicants), so I keep them and use the logarithm of income in models.
#
# **Decision 3 (split).** Random split, because the file has no dates and no ids.

# %%
fig, axs = plt.subplots(1, 2, figsize=(10.5, 3.6))
s = pd.Series({"practice (80%)": len(dev), "exam (20%, locked)": len(i_ex)})
axs[0].bar(s.index, s.values, color=["#5c7c8a", "#c0504d"], width=.55)
for i, v in enumerate(s.values): axs[0].text(i, v, f"{v:,}", ha="center", va="bottom")
axs[0].set_ylabel("rows"); axs[0].set_title("The split")
rates = [dev.y.mean() * 100, d_all.iloc[i_ex].y.mean() * 100]
axs[1].bar(s.index, rates, color=["#5c7c8a", "#c0504d"], width=.55)
for i, v in enumerate(rates): axs[1].text(i, v, f"{v:.2f}%", ha="center", va="bottom")
axs[1].set_ylabel("default rate (%)"); axs[1].set_title("Same default share in both")
rep.fig(fig, "split", f"The exam holds {len(i_ex):,} rows ({len(i_ex) / len(d_all) * 100:.0f}%) and shares the default rate of the practice rows: {rates[0]:.2f}% against {rates[1]:.2f}%. From here to notebook 03 only the practice rows are used.", SEC)

# %% [markdown]
# ## 2. My guesses, written before the tests
# I looked at the headline default rates by category once while planning (grade, home, intent, prior default). The cut-by-cut tests below were not looked at. Each guess has a number so that it can fail.
#
# | id | guess | test (computed later) |
# |---|---|---|
# | H1 | Renters default more than owners, at least twice as often | rent rate / own rate >= 2 |
# | H2 | Default rises with every grade step, A to G | rate at each grade above the one before |
# | H3 | Default rises with loan percent income: the top fifth of loans is at least twice as risky as the bottom fifth | top quintile rate / bottom quintile rate >= 2 |
# | H4 | Young applicants (20 to 24) default clearly more than people 40 and over (at least 3 points more) | rate gap >= 3 points |
# | H5 | A default on the credit file raises default at least 1.5 times | rate(Y) / rate(N) >= 1.5 |
# | H6 | A missing interest rate means nothing (missing at random): default rate within 2 points of the rest | abs gap < 2 points |
# | H7 | Long jobs are safer: people with 10+ years default at least 3 points less than people under 2 years | rate gap >= 3 points |
# | H8 | Bigger loans default more: top fifth by amount at least 1.3 times the bottom fifth | ratio >= 1.3 |
# | H9 | The interest rate is almost set by the grade: grade alone explains over 70% of the rate's variance | R squared > 0.7 |
# | H10 | Lower income means more default, falling steadily across the five income fifths | each fifth no riskier than the one below it |
# | H11 | Once age is fixed, credit history length adds little: inside each age band the default rates of short and long history differ by under 3 points | max gap < 3 points |
# | H12 | Education and venture loans are the two safest intents | the two lowest default rates are these |

# %% [markdown]
# ## 3. The single-column picture

# %%
SEC = "2. What drives default"
def bar_rate(ax, g, title, order=None, color="#5c7c8a", rot=0):
    g = g.loc[order] if order is not None else g
    x = np.arange(len(g)); ax.bar(x, g.rate * 100, color=color, width=.65)
    ax.errorbar(x, g.rate * 100, yerr=[(g.rate - g.lo) * 100, (g.hi - g.rate) * 100], fmt="none", ecolor="#222", lw=1, capsize=3)
    ax.axhline(base * 100, color="#c0504d", ls="--", lw=1)
    ax.set_xticks(x); ax.set_xticklabels([f"{i}\nn={n:,}" for i, n in zip(g.index, g["size"])], rotation=rot, fontsize=8)
    ax.set_ylabel("default rate (%)"); ax.set_title(title)

gg = rate_by(dev, "grade")
fig, ax = plt.subplots(figsize=(8, 3.8)); bar_rate(ax, gg, "Default rate by lender grade (dashed line = overall)")
rep.fig(fig, "default_by_grade", f"Default climbs from {gg.rate.iloc[0] * 100:.1f}% at grade A to {gg.rate.iloc[-1] * 100:.1f}% at grade {gg.index[-1]} (n={int(gg['size'].iloc[-1])}). Grades D and above default {gg.loc[['D', 'E', 'F', 'G'], 'sum'].sum() / gg.loc[['D', 'E', 'F', 'G'], 'size'].sum() * 100:.0f}% of the time against {gg.loc[['A', 'B', 'C'], 'sum'].sum() / gg.loc[['A', 'B', 'C'], 'size'].sum() * 100:.0f}% for A to C.", SEC)

hh = rate_by(dev, "home")
fig, ax = plt.subplots(figsize=(7.5, 3.8)); bar_rate(ax, hh, "Default rate by home ownership", order=["OWN", "MORTGAGE", "RENT", "OTHER"], color="#7fa6a0")
rep.fig(fig, "default_by_home", f"Renters default {hh.loc['RENT', 'rate'] * 100:.1f}% of the time, owners {hh.loc['OWN', 'rate'] * 100:.1f}% and mortgage holders {hh.loc['MORTGAGE', 'rate'] * 100:.1f}%. 'OTHER' has only {int(hh.loc['OTHER', 'size'])} rows, so its {hh.loc['OTHER', 'rate'] * 100:.0f}% has a wide range ({hh.loc['OTHER', 'lo'] * 100:.0f}% to {hh.loc['OTHER', 'hi'] * 100:.0f}%).", SEC)

ii = rate_by(dev, "intent").sort_values("rate")
fig, ax = plt.subplots(figsize=(10, 3.8)); bar_rate(ax, ii, "Default rate by what the loan is for", color="#c9a45c", rot=0)
rep.fig(fig, "default_by_intent", f"The safest loan purpose is {ii.index[0].lower()} ({ii.rate.iloc[0] * 100:.1f}%), the riskiest {ii.index[-1].lower()} ({ii.rate.iloc[-1] * 100:.1f}%): a spread of {(ii.rate.iloc[-1] - ii.rate.iloc[0]) * 100:.1f} points, much smaller than the grade spread of {(gg.rate.iloc[-1] - gg.rate.iloc[0]) * 100:.0f} points.", SEC)

aa = rate_by(dev, "age_band"); 
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); bar_rate(axs[0], aa, "Default rate by age band", order=AGE_BANDS, color="#5c7c8a")
ages = dev[dev.age <= 60].groupby("age").y.agg(["mean", "size"]); ages = ages[ages["size"] >= 30]
axs[1].plot(ages.index, ages["mean"] * 100, "o-", ms=3, color="#5c7c8a"); axs[1].axhline(base * 100, color="#c0504d", ls="--", lw=1)
axs[1].set_xlabel("age (years, at least 30 rows per point)"); axs[1].set_ylabel("default rate (%)"); axs[1].set_title("Single years of age")
rep.fig(fig, "default_by_age", f"Age barely moves default: the four bands sit between {aa.rate.min() * 100:.1f}% and {aa.rate.max() * 100:.1f}%, and single years of age wobble between {ages['mean'].min() * 100:.0f}% and {ages['mean'].max() * 100:.0f}% without a clear slope. The youngest band has {int(aa.loc['20-24', 'size']):,} rows.", SEC)

# %%
dev["pct_q"] = pd.qcut(dev.pct, 5, duplicates="drop"); pq = rate_by(dev, "pct_q")
dev["inc_q"] = pd.qcut(dev.income, 5); iq = rate_by(dev, "inc_q")
dev["amnt_q"] = pd.qcut(dev.amnt, 5); mq = rate_by(dev, "amnt_q")
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, g, t, c in zip(axs, [pq, iq, mq], ["loan as a share of income", "yearly income", "loan amount"], ["#c0504d", "#5c7c8a", "#7fa6a0"]):
    g = g.copy(); g.index = [f"{i.left:,.4g}-\n{i.right:,.4g}" for i in g.index]; bar_rate(ax, g, f"By fifths of {t}", color=c); ax.tick_params(axis="x", labelsize=7)
rep.fig(fig, "default_by_fifths", f"Loan as a share of income is the sharpest of the three: {pq.rate.iloc[0] * 100:.1f}% default in the lowest fifth against {pq.rate.iloc[-1] * 100:.1f}% in the highest. Income falls from {iq.rate.iloc[0] * 100:.1f}% (lowest fifth) to {iq.rate.iloc[-1] * 100:.1f}% (highest), and loan amount moves it from {mq.rate.iloc[0] * 100:.1f}% to {mq.rate.iloc[-1] * 100:.1f}%.", SEC)

pc = dev.assign(prior_default=dev.prior).groupby("prior_default").y.agg(["mean", "size"])
dev["emp_band"] = pd.cut(dev.emp, [-1, 1, 3, 6, 10, 70], labels=["0-1", "2-3", "4-6", "7-10", "11+"]); eb = rate_by(dev, "emp_band")
dev["hist_band"] = pd.cut(dev["hist"], [0, 2, 3, 5, 8, 40], labels=["2 or less", "3", "4-5", "6-8", "9+"]); hb = rate_by(dev, "hist_band")
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8))
pr = rate_by(dev, "prior"); bar_rate(axs[0], pr, "Default on credit file? (Y/N)", color="#c0504d")
bar_rate(axs[1], eb, "Years in current job", color="#5c7c8a"); bar_rate(axs[2], hb, "Years of credit history", color="#7fa6a0")
rep.fig(fig, "default_by_history_cols", f"A default already on file lifts the rate from {pr.loc['N', 'rate'] * 100:.1f}% to {pr.loc['Y', 'rate'] * 100:.1f}%. Job length runs from {eb.rate.iloc[0] * 100:.1f}% (0 to 1 years) to {eb.rate.iloc[-1] * 100:.1f}% (11+), and credit-history length stays within {hb.rate.min() * 100:.1f}% to {hb.rate.max() * 100:.1f}%.", SEC)

# %% [markdown]
# ## 4. Interest rate, grade and the gaps

# %%
SEC = "3. The lender's own signals"
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
sns.boxplot(data=dev, x="grade", y="rate", order=GRADES, ax=axs[0], color="#9fb6c1", fliersize=1.5)
axs[0].set_ylabel("interest rate (%)"); axs[0].set_title("Interest rate inside each grade")
dm = dev.dropna(subset=["rate"]); gm = dm.groupby("grade").rate.transform("mean"); r2 = 1 - ((dm.rate - gm) ** 2).sum() / ((dm.rate - dm.rate.mean()) ** 2).sum()
ov = dm.groupby("grade").rate.agg(["min", "max"])
for k, g in enumerate(GRADES):
    axs[1].plot([k, k], [ov.loc[g, "min"], ov.loc[g, "max"]], lw=6, alpha=.4, color="#5c7c8a")
axs[1].set_xticks(range(7)); axs[1].set_xticklabels(GRADES); axs[1].set_ylabel("interest rate range (%)"); axs[1].set_title("Lowest to highest rate in each grade")
rep.fig(fig, "rate_vs_grade", f"Grade explains {r2 * 100:.0f}% of the variance in interest rate, so rate mostly repeats grade. The rate bands barely overlap: the top rate in grade A is {ov.loc['A', 'max']:.1f}% and the median in grade B is {dev[dev.grade == 'B'].rate.median():.1f}%. {int((dev.rate == dev.rate.dropna().loc[dev.grade.isin(['B', 'C', 'D', 'E'])].min()).sum())} rows share the exact rate {dev.rate.dropna().loc[dev.grade.isin(['B', 'C', 'D', 'E'])].min():.2f}% although they sit in grades B to E, which looks like a floor set by hand.", SEC)
rep.result("share of interest rate variance explained by grade (%)", round(r2 * 100, 1))

dev["rate_in_grade"] = pd.qcut(dev.groupby("grade").rate.rank(pct=True), 3, labels=["cheaper than grade peers", "middle", "dearer than grade peers"])
rg = dev.dropna(subset=["rate"]).groupby(["grade", "rate_in_grade"], observed=True).y.mean().unstack() * 100
fig, ax = plt.subplots(figsize=(8.5, 4))
for c, col in zip(rg.columns, ["#7fa6a0", "#9aa5ad", "#c0504d"]): ax.plot(rg.index, rg[c], "o-", label=c, color=col)
ax.set_ylabel("default rate (%)"); ax.set_xlabel("grade"); ax.legend(fontsize=8); ax.set_title("Same grade, different price: does the rate carry extra signal?")
gap = (rg["dearer than grade peers"] - rg["cheaper than grade peers"]).dropna()
rep.fig(fig, "rate_beyond_grade", f"Inside a grade, applicants priced above their grade peers default more in {int((gap > 0).sum())} of {len(gap)} grades, by {gap.mean():.1f} points on average. So the rate holds some knowledge the grade letter does not.", SEC)
rep.result("grades where dearer-priced loans default more", f"{int((gap > 0).sum())} of {len(gap)}")

mr = dev.assign(rate_missing=dev.rate.isna(), emp_missing=dev.emp.isna())
mg = [rate_by(mr, "rate_missing"), rate_by(mr, "emp_missing")]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, g, t in zip(axs, mg, ["interest rate empty?", "employment length empty?"]):
    g = g.copy(); g.index = ["filled in" if not i else "empty" for i in g.index]; bar_rate(ax, g, f"Default rate when {t}")
rep.fig(fig, "missing_means_something", f"Rows with no interest rate default {mg[0].loc[True, 'rate'] * 100:.1f}% against {mg[0].loc[False, 'rate'] * 100:.1f}% for the rest. Rows with no job length default {mg[1].loc[True, 'rate'] * 100:.1f}% against {mg[1].loc[False, 'rate'] * 100:.1f}%. The gaps are {'close to' if abs(mg[0].loc[True, 'rate'] - mg[0].loc[False, 'rate']) < .02 else 'not close to'} random for the rate.", SEC)

# %% [markdown]
# ## 5. Pairs of columns

# %%
SEC = "4. Combinations"
X = design(dev)
num_cols = ["age", "log_income", "emp", "amnt", "rate", "pct", "hist", "grade_num", "prior_default"]
cm = X[num_cols + []].assign(default=dev.y).corr(method="spearman")
fig, ax = plt.subplots(figsize=(8, 6.6)); sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot_kws={"fontsize": 8}, cbar_kws={"shrink": .7}); ax.set_title("Rank correlations (practice rows)")
dc = cm["default"].drop("default").abs().sort_values(ascending=False)
rep.fig(fig, "correlation_heatmap", f"The columns most tied to default are {dc.index[0]} ({cm.loc[dc.index[0], 'default']:+.2f}), {dc.index[1]} ({cm.loc[dc.index[1], 'default']:+.2f}) and {dc.index[2]} ({cm.loc[dc.index[2], 'default']:+.2f}). Age and history length move together at {cm.loc['age', 'hist']:+.2f}, so they largely repeat each other.", SEC)
rep.result("rank correlation age vs credit history length", round(cm.loc["age", "hist"], 3))

hm = dev.groupby(["grade", "prior"]).y.agg(["mean", "size"]).reset_index(); piv = hm.pivot(index="prior", columns="grade", values="mean") * 100; cnt = hm.pivot(index="prior", columns="grade", values="size")
fig, ax = plt.subplots(figsize=(9, 3.2)); sns.heatmap(piv, annot=piv.round(0).astype("Int64").astype(str) + "%\nn=" + cnt.astype("Int64").astype(str), fmt="", cmap="Reds", ax=ax, cbar_kws={"label": "default rate (%)"}, annot_kws={"fontsize": 8})
ax.set_title("Default rate by grade and prior default on file"); ax.set_ylabel("default on file")
d_gap = (piv.loc["Y"] - piv.loc["N"]).dropna()
none_ab = int(((dev.prior == "Y") & dev.grade.isin(["A", "B"])).sum())
rep.fig(fig, "grade_by_prior", f"Only {none_ab} applicants with a default on file hold grade A or B (against {int(((dev.prior == 'Y') & ~dev.grade.isin(['A', 'B'])).sum()):,} in grades C to G), so the grade already punishes the flag. Inside grades where both groups exist the flag moves default by {d_gap.mean():+.1f} points on average, so its raw lift (see H5) is almost all carried by the grade.", SEC)
rep.result("applicants with a default on file in grade A or B", none_ab)

dev["pct_band"] = pd.cut(dev.pct, [0, .1, .2, .3, 1], labels=["up to .10", ".10-.20", ".20-.30", "above .30"])
hp = dev.groupby(["home", "pct_band"], observed=True).y.agg(["mean", "size"]).reset_index(); hp = hp[hp.home.isin(["RENT", "MORTGAGE", "OWN"])]
fig, ax = plt.subplots(figsize=(8.5, 4))
for h, c in zip(["OWN", "MORTGAGE", "RENT"], ["#7fa6a0", "#c9a45c", "#c0504d"]):
    s = hp[(hp.home == h) & (hp["size"] >= 30)]; ax.plot(s.pct_band.astype(str), s["mean"] * 100, "o-", label=h, color=c)
ax.set_xlabel("loan as a share of income"); ax.set_ylabel("default rate (%)"); ax.legend(); ax.set_title("Home ownership and loan burden together")
s_r, s_o = hp[hp.home == "RENT"].set_index("pct_band")["mean"], hp[hp.home == "OWN"].set_index("pct_band")["mean"]
every = bool((s_r > s_o).all())
rep.fig(fig, "home_by_burden", f"{'At every loan burden' if every else 'In most loan-burden bands'} renters default more than owners: {s_r.iloc[0] * 100:.0f}% against {s_o.iloc[0] * 100:.0f}% in the lowest band and {s_r.iloc[-1] * 100:.0f}% against {s_o.iloc[-1] * 100:.0f}% in the highest. Both curves rise, so each column adds its own signal. The renter curve jumps to {s_r.iloc[-1] * 100:.0f}% in the top band, which the next picture zooms into.", SEC)

# %% [markdown]
# **A surprise, found while exploring (none of my twelve guesses covered it).** The renter line shoots to 100% in the top band. A smooth risk curve never does that, so I zoom in with narrow bands to see exactly where it happens.

# %%
fine = dev[dev.pct <= .6].assign(b=lambda t: (t.pct / .02).round() * .02)
fig, ax = plt.subplots(figsize=(10, 4))
for h, c in zip(["RENT", "MORTGAGE", "OWN"], ["#c0504d", "#c9a45c", "#7fa6a0"]):
    g = fine[fine.home == h].groupby("b").y.agg(["mean", "size"]); g = g[g["size"] >= 25]
    ax.plot(g.index, g["mean"] * 100, "o-", ms=3, label=h, color=c)
ax.axvline(.3, color="#222", ls=":", lw=1); ax.set_xlabel("loan as a share of income (bands of 0.02, at least 25 loans each)"); ax.set_ylabel("default rate (%)"); ax.legend(); ax.set_title("A cliff at 0.30 for renters")
cl = dev[(dev.pct > .3) & dev.home.isin(["RENT", "OTHER"])]; cl_n = len(cl); cl_rate = cl.y.mean()
rep.fig(fig, "renter_cliff", f"Every one of the {cl_n:,} renter and 'OTHER' applicants with loan percent income above 0.30 defaulted ({cl_rate * 100:.0f}%), while the same renters just below 0.30 default about {dev[(dev.home == 'RENT') & (dev.pct.between(.25, .3))].y.mean() * 100:.0f}%. Mortgage and owner groups show no cliff. A cliff this sharp is unusual in real lending data, so it may be a rule built into how the file was made. Notebook 02 measures how much of the model's skill comes from it.", SEC)
rep.result("renter/OTHER rows above 0.30 loan percent income (practice)", cl_n); rep.result("their default rate %", round(cl_rate * 100, 1))
rep.result("share of all practice defaults inside that cliff group %", round(cl.y.sum() / dev.y.sum() * 100, 1))

# %% [markdown]
# **A second surprise.** Default also looks rule-like around a yearly income of 20,000. I check with narrow income bands, split by loan burden.

# %%
bands = [0, 10000, 15000, 18000, 20000, 21000, 22000, 24000, 26000, 28000, 30000, 40000, 60000, 1e9]
ib = dev.groupby(pd.cut(dev.income, bands), observed=True).y.agg(["mean", "size"])
lo_inc = dev[dev.income < 20000]; hi_inc2 = dev[dev.income >= 30000]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4))
axs[0].bar(range(len(ib)), ib["mean"] * 100, color="#5c7c8a"); axs[0].set_xticks(range(len(ib))); axs[0].set_xticklabels([f"{int(i.left / 1000)}-{'up' if i.right > 1e8 else int(i.right / 1000)}k\nn={n}" for i, n in zip(ib.index, ib["size"])], fontsize=6.5, rotation=45)
axs[0].set_ylabel("default rate (%)"); axs[0].set_title("Default rate by yearly income, narrow bands at the low end")
lb = lo_inc.groupby(pd.cut(lo_inc.pct, [0, .1, .15, .2, .3, 1]), observed=True).y.agg(["mean", "size"])
axs[1].bar(range(len(lb)), lb["mean"] * 100, color="#c0504d"); axs[1].set_xticks(range(len(lb))); axs[1].set_xticklabels([f"{i.left}-{i.right}\nn={n}" for i, n in zip(lb.index, lb["size"])], fontsize=8); axs[1].set_xlabel("loan as a share of income"); axs[1].set_ylabel("default rate (%)"); axs[1].set_title("Applicants under 20,000 a year, by loan burden")
rep.fig(fig, "income_cliff", f"Applicants earning under 20,000 a year default {lo_inc.y.mean() * 100:.0f}% of the time ({len(lo_inc):,} loans) against {hi_inc2.y.mean() * 100:.0f}% above 30,000. Inside the low-income group a loan burden above 0.15 pushes default to an average of {lb['mean'].iloc[2:].mean() * 100:.0f}% across the higher bands, while burden up to 0.15 gives {lb['mean'].iloc[:2].mean() * 100:.0f}%. Two sharp rules (this one and the renter cliff) already sit in this file.", SEC)
rep.result("default rate % income under 20,000 (practice)", round(lo_inc.y.mean() * 100, 1)); rep.result("loans with income under 20,000 (practice)", len(lo_inc))

dev["inc_g"] = pd.qcut(dev.income, 4, labels=["lowest quarter", "second", "third", "highest quarter"])
ag = dev.groupby(["age_band", "inc_g"], observed=True).y.mean().unstack() * 100
fig, ax = plt.subplots(figsize=(8, 3.6)); sns.heatmap(ag.loc[AGE_BANDS], annot=True, fmt=".0f", cmap="Reds", ax=ax, cbar_kws={"label": "default rate (%)"}); ax.set_title("Default rate by age band and income quarter"); ax.set_xlabel("income")
rep.fig(fig, "age_by_income", f"Income moves default {ag.iloc[:, 0].mean() - ag.iloc[:, -1].mean():.0f} points from the lowest to the highest quarter averaged across age bands, while age bands differ by under {(ag.mean(axis=1).max() - ag.mean(axis=1).min()):.0f} points. Risk follows income, and age bands barely differ.", SEC)

# %% [markdown]
# ## 6. Which columns carry information about default?
# **Why a second view:** correlation only sees straight-line links. **Mutual information** measures any link (curved, stepped), in units of "nats" of information. It is the amount by which knowing the column reduces uncertainty about the outcome.

# %%
SEC = "5. Feature information"
Xm = X.fillna(X.median())
mi = pd.Series(mutual_info_classif(Xm, dev.y, random_state=SEED, discrete_features=[c in ("rate_missing", "emp_missing", "prior_default") or c.startswith(("home_", "intent_")) for c in Xm.columns]), index=Xm.columns).sort_values()
auc1 = pd.Series({c: max(roc_auc_score(dev.y, Xm[c]), 1 - roc_auc_score(dev.y, Xm[c])) for c in Xm.columns}).sort_values()
fig, axs = plt.subplots(1, 2, figsize=(12, 5.6))
axs[0].barh(mi.index, mi.values, color="#5c7c8a"); axs[0].set_xlabel("mutual information with default (nats)"); axs[0].set_title("Any kind of link")
axs[1].barh(auc1.index, auc1.values, color="#c9a45c"); axs[1].axvline(.5, color="#222", lw=1); axs[1].set_xlim(.45, auc1.max() * 1.03); axs[1].set_xlabel("AUC of the column used alone as a risk score (>= 0.5)"); axs[1].set_title("Ranking power on its own")
rep.fig(fig, "feature_information", f"The information view ranks {mi.index[-1]} and {mi.index[-2]} first, and the single-column AUC view ranks {auc1.index[-1]} and {auc1.index[-2]} first. The best single column ranks defaults with AUC {auc1.max():.3f}; the weakest ({auc1.index[0]}) is at {auc1.min():.3f}, close to a coin flip (0.5).", SEC)
rep.result("best single column AUC (practice rows)", round(float(auc1.max()), 4)); rep.result("best single column", auc1.index[-1])

# %% [markdown]
# ## 7. The odd rows: very high incomes and very large loans

# %%
SEC = "6. Odd rows"
dev["rich"] = dev.income >= dev.income.quantile(.995)
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].scatter(dev.income, dev.amnt, s=4, alpha=.25, color="#5c7c8a"); axs[0].scatter(dev[dev.rich].income, dev[dev.rich].amnt, s=14, color="#c0504d", label="top 0.5% of income")
axs[0].set_xscale("log"); axs[0].set_xlabel("income (log)"); axs[0].set_ylabel("loan amount"); axs[0].legend(); axs[0].set_title("Income and loan size")
rr = rate_by(dev, "rich"); rr.index = ["the other 99.5%", "top 0.5% of income"]; bar_rate(axs[1], rr, "Default rate")
rep.fig(fig, "income_outliers", f"The {int(dev.rich.sum())} richest applicants (income from {dev[dev.rich].income.min():,.0f}) default {rr.rate.iloc[1] * 100:.1f}% of the time against {rr.rate.iloc[0] * 100:.1f}% for everyone else. Their median loan is {dev[dev.rich].amnt.median():,.0f} against {dev[~dev.rich].amnt.median():,.0f} for the rest. Their default rate looks like a pattern of rich applicants, which is why I kept them.", SEC)

top = dev.nlargest(int(len(dev) * .02), "amnt"); amn = rate_by(dev.assign(big=dev.amnt >= top.amnt.min()), "big"); amn.index = ["other loans", "largest 2% of loans"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
axs[0].hist(dev.amnt, bins=50, color="#5c7c8a"); axs[0].axvline(top.amnt.min(), color="#c0504d", ls="--"); axs[0].set_xlabel("loan amount"); axs[0].set_ylabel("loans"); axs[0].set_title("Loan amounts (dashed = largest 2%)")
bar_rate(axs[1], amn, "Default rate")
rep.fig(fig, "big_loans", f"The largest 2% of loans (from {top.amnt.min():,.0f}) default {amn.rate.iloc[1] * 100:.1f}% against {amn.rate.iloc[0] * 100:.1f}% for the rest. Loan amounts pile up at round numbers, with a visible stack at the {dev.amnt.max():,.0f} ceiling ({int((dev.amnt == dev.amnt.max()).sum())} loans).", SEC)

# %% [markdown]
# ## 8. Verdicts on the twelve guesses
# Every verdict below is computed from the practice rows with the thresholds fixed in the table above.

# %%
SEC = "7. Verdicts"
def r_(col, v): return dev.loc[dev[col] == v, "y"].mean()
V = []
def hyp(i, text, ok, ev): V.append((i, text, bool(ok), ev))
hyp("H1", "Renters default at least 2x as often as owners", r_("home", "RENT") / r_("home", "OWN") >= 2, f"{r_('home', 'RENT') * 100:.1f}% vs {r_('home', 'OWN') * 100:.1f}% = {r_('home', 'RENT') / r_('home', 'OWN'):.2f}x")
gr = gg.rate.values; hyp("H2", "Default rises at every grade step A to G", (np.diff(gr) > 0).all(), "steps: " + ", ".join(f"{x * 100:+.1f}" for x in np.diff(gr)))
q = pq.rate.values; hyp("H3", "Top fifth of loan-to-income at least 2x the bottom fifth", q[-1] / q[0] >= 2, f"{q[-1] * 100:.1f}% vs {q[0] * 100:.1f}% = {q[-1] / q[0]:.2f}x")
a = aa.rate; hyp("H4", "Age 20-24 defaults at least 3 points more than 40+", a["20-24"] - a["40+"] >= .03, f"{a['20-24'] * 100:.1f}% vs {a['40+'] * 100:.1f}% = {(a['20-24'] - a['40+']) * 100:+.1f} points")
hyp("H5", "Default on file raises default at least 1.5x", pr.loc["Y", "rate"] / pr.loc["N", "rate"] >= 1.5, f"{pr.loc['Y', 'rate'] * 100:.1f}% vs {pr.loc['N', 'rate'] * 100:.1f}% = {pr.loc['Y', 'rate'] / pr.loc['N', 'rate']:.2f}x")
hyp("H6", "Missing interest rate is harmless (gap under 2 points)", abs(mg[0].loc[True, "rate"] - mg[0].loc[False, "rate"]) < .02, f"gap {(mg[0].loc[True, 'rate'] - mg[0].loc[False, 'rate']) * 100:+.1f} points")
e = dev.assign(short=dev.emp < 2, long=dev.emp >= 10); gap7 = e[e.short].y.mean() - e[e.long].y.mean()
hyp("H7", "People with 10+ years in a job default 3+ points less than under 2 years", gap7 >= .03, f"{e[e.short].y.mean() * 100:.1f}% vs {e[e.long].y.mean() * 100:.1f}% = {gap7 * 100:+.1f} points")
hyp("H8", "Top fifth of loan amount at least 1.3x the bottom fifth", mq.rate.iloc[-1] / mq.rate.iloc[0] >= 1.3, f"{mq.rate.iloc[-1] * 100:.1f}% vs {mq.rate.iloc[0] * 100:.1f}% = {mq.rate.iloc[-1] / mq.rate.iloc[0]:.2f}x")
hyp("H9", "Grade alone explains over 70% of interest rate variance", r2 > .7, f"R squared {r2:.2f}")
hyp("H10", "Default falls steadily across income fifths", (np.diff(iq.rate.values) <= 0).all(), "steps: " + ", ".join(f"{x * 100:+.1f}" for x in np.diff(iq.rate.values)))
sp = dev.groupby("age_band").apply(lambda s: s.assign(hq=pd.qcut(s["hist"], 2, duplicates="drop", labels=False)).groupby("hq").y.mean().agg(lambda v: v.max() - v.min()))
hyp("H11", "Inside each age band, short vs long history differ by under 3 points", (sp < .03).all(), "gaps by band: " + ", ".join(f"{k} {v * 100:.1f}" for k, v in sp.items()))
two = list(ii.index[:2]); hyp("H12", "EDUCATION and VENTURE are the two safest intents", set(two) == {"EDUCATION", "VENTURE"}, "two lowest: " + ", ".join(f"{k} {ii.loc[k, 'rate'] * 100:.1f}%" for k in two))
ver = pd.DataFrame(V, columns=["id", "guess", "confirmed", "evidence"]); print(ver.to_string(index=False))
fig, ax = plt.subplots(figsize=(12, 5.2)); ax.axis("off")
for k, (i, t, ok, ev) in enumerate(V):
    y = 1 - k / len(V); ax.text(0, y, i, fontsize=9, weight="bold"); ax.text(.05, y, t, fontsize=9)
    ax.text(.62, y, "CONFIRMED" if ok else "WRONG", fontsize=9, weight="bold", color="#2e7d32" if ok else "#c0504d"); ax.text(.72, y, ev, fontsize=8)
ax.set_ylim(1 - 1.0 - .05, 1.05); ax.set_title("Twelve guesses against the practice rows", loc="left")
nok = int(ver.confirmed.sum())
rep.fig(fig, "hypothesis_scoreboard", f"{nok} of {len(V)} guesses held; wrong ones: {', '.join(ver[~ver.confirmed].id) or 'none'}. Wrong guesses stay in the table and are discussed in NOTES.md.", SEC)
rep.result("hypotheses confirmed", f"{nok} of {len(V)}"); rep.result("hypotheses wrong", ", ".join(ver[~ver.confirmed].id) or "none")

# %% [markdown]
# ## What I take into notebook 02
# * The ranking signals are the lender's grade, loan burden (percent income), prior default and home ownership. Income and job length add smaller steps.
* Renters with loan percent income above 0.30 all defaulted. Applicants under 20,000 a year also default far more often (second cliff). A model will learn these cliffs, and notebooks 02 and 03 measure how much of its skill comes from them.
# * Grade and rate repeat each other, and the rate adds a little beyond grade. Notebook 02 tests how much the model leans on them.
# * Age and history length overlap, so a model with both has partly doubled information.
# * Default rates move by 20 to 80 points across grades, 15 to 20 across home types, and only a few across age bands. A model for the age and home groups should be checked later (notebook 03).
