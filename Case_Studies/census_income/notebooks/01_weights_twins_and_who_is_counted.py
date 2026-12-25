# %% [markdown]
# # Census-Income (KDD), part 1: who is counted, how much, and how often twice
#
# Part 0 showed that each row carries an instance weight and that the file has many people with identical answers. This part follows three threads before any model is built:
#
# 1. **Weights.** Who gets a big weight? How much do group shares and group income rates move when each person counts as many people?
# 2. **Twins.** Many rows have the same answers in every column. How many, do their labels agree, and how many test rows have a twin in the training file?
# 3. **Group gaps.** Women versus men, one race versus another, young versus old: how big are the raw gaps, and how much of each gap remains when we compare like with like?
#
# **Guesses are written before the checks.** Each guess below is stated first. A later cell computes the evidence and prints a verdict whose words come from the numbers.
#
# **Words used here**
# * **Effective sample size**: if weights vary a lot, a weighted average behaves as if it came from fewer people than the row count. It is computed as (sum of weights)^2 divided by the sum of squared weights.
# * **Twins**: rows with identical answers in every column except the weight.
# * **Odds ratio**: how many times larger the odds of earning above 50k are for one group than for another, with everything else equal. 1.0 means no difference.
# * **Mutual information**: how much knowing one column reduces the uncertainty about another. Here shown as a share of the label's own uncertainty.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import mutual_info_score, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder
from reportkit import Report, stage
from data import SMOKE, load_raw, clean, AGE_LABELS, SENSITIVE
from models import CAT, NUM
from nbutil import paths, say, verdict, rate_by, rate_bars, wilson, CFG
pd.set_option("display.width", 170, "display.max_columns", 50)
sns.set_palette("deep")
proj, OUT, CACHE = paths(HERE)
rep = Report(OUT); cfg = rep.res
train = clean(load_raw("train"))
test_groups = set(clean(load_raw("test")).group)      # only the answer-pattern ids of the test file; its labels stay unread until part 3
W, y, base = train.weight, train.y, train.y.mean()
MIN_N = 15 if SMOKE else 100
SEC1, SEC2, SEC3 = "1. Weights: who counts for how many", "2. Twins and the '?' code", "3. Group gaps and like-for-like comparisons"
wr = lambda d: float(np.average(d.y, weights=d.weight))
print(f"{len(train):,} people in the training file; share above 50k {base:.2%}")

# %% [markdown]
# ## Guesses, written before the checks
# * **G1.** The weights are very uneven: the largest is more than 20 times the median, and the effective sample size is below 80% of the row count.
# * **G2.** Applying weights changes the shares of groups in the data by more than 1 percentage point for at least one race or age group, but changes the income rate of any sex group by less than 1 point.
# * **G3.** Twins are common (more than 10% of rows have an identical twin), and their labels mostly agree.
# * **G4.** Children under 15 never earn above 50k.
# * **G5.** Men earn above 50k more often than women overall. Measured as a ratio of rates (men's rate divided by women's rate), the gap shrinks when we compare adults aged 25 to 64 who worked all 52 weeks with the same education, yet the ratio stays above 1.
# * **G6.** The `?` codes in the migration columns come from one survey year only.
# * **G7.** The high-earner rate peaks in the 45 to 54 age band.
# * **G8.** Having any capital gain or dividend multiplies the high-earner rate by more than 3.
# * **G9.** No single column alone predicts the label with AUC above 0.9 (no leak in the columns).

# %% [markdown]
# ## 1. Weights: who counts for how many?
# Each weight says how many people in the US this person represents. The survey over-samples some groups, so their members get smaller weights.

# %%
ess = float(W.sum() ** 2 / (W ** 2).sum()); ratio = float(W.max() / W.median())
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(np.log10(W), bins=60, color="#5c7c8a"); ax.axvline(np.log10(W.median()), c="k", ls="--", lw=1, label=f"median {W.median():,.0f}")
ax.set_xlabel("log10 of instance weight (people represented)"); ax.set_ylabel("rows"); ax.set_title("How many people each row stands for"); ax.legend(frameon=False)
rep.fig(fig, "weight_distribution", f"Weights run from {W.min():,.0f} to {W.max():,.0f} people per row, the largest {ratio:.1f} times the median. The effective sample size is {ess:,.0f}, which is {100*ess/len(W):.0f}% of the {len(W):,} rows.", SEC1)
rep.result("effective sample size", ess); rep.result("max weight / median weight", ratio)
verdict("G1: the weights are very uneven (largest more than 20 times the median, effective sample under 80% of rows).", ratio > 20 and ess / len(W) < 0.8,
        f"largest/median is {ratio:.1f} and the effective sample is {100*ess/len(W):.0f}% of rows.")

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
mw = {}
for a, (col, order) in zip(ax, [("race", None), ("sex", None), ("age_band", AGE_LABELS)]):
    t = train.groupby(col).weight.mean()
    if order: t = t.reindex(order)
    a.bar([str(i)[:16] for i in t.index], t.values, color="#5c7c8a"); a.set_title(f"mean weight by {col.replace('_', ' ')}"); a.tick_params(axis="x", rotation=40)
    mw[col] = t
ax[0].set_ylabel("mean weight")
r = mw["race"]; a_ = mw["age_band"]
rep.fig(fig, "weight_by_group", f"Mean weight is {r.max():,.0f} for {r.idxmax()} against {r.min():,.0f} for {r.idxmin()}; by age band it ranges from {a_.min():,.0f} ({a_.idxmin()}) to {a_.max():,.0f} ({a_.idxmax()}). Men average {mw['sex']['Male']:,.0f} and women {mw['sex']['Female']:,.0f}. A group with a small mean weight is over-sampled.", SEC1)

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8)); share_moves = {}; rate_moves = {}
for a, (col, order) in zip(ax, [("race", None), ("sex", None), ("age_band", AGE_LABELS)]):
    t = rate_by(train, col, order=order, weight="weight", min_n=1)
    one, wt = 100 * t.n / t.n.sum(), 100 * t["pop"] / t["pop"].sum()
    x = np.arange(len(t)); a.bar(x - .2, one, .4, label="one vote each", color="#5c7c8a"); a.bar(x + .2, wt, .4, label="weighted", color="#f0a03c")
    a.set_xticks(x); a.set_xticklabels([str(i)[:14] for i in t.index], rotation=40); a.set_title(f"share of people by {col.replace('_', ' ')} (%)")
    share_moves[col] = (wt - one).abs(); rate_moves[col] = 100 * (t.wrate - t.rate).abs()
ax[0].legend(frameon=False); ax[0].set_ylabel("% of people")
cm = max(share_moves, key=lambda c: share_moves[c].max()); gm = share_moves[cm].idxmax()
rep.fig(fig, "share_one_vote_vs_weighted", f"Weighting moves group shares by up to {max(s.max() for s in share_moves.values()):.1f} percentage points (largest for {gm} in {cm.replace('_', ' ')}). Panel by panel the largest move is {share_moves['race'].max():.1f} for race, {share_moves['sex'].max():.1f} for sex and {share_moves['age_band'].max():.1f} for age.", SEC1)

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a, (col, order) in zip(ax, [("race", None), ("sex", None), ("age_band", AGE_LABELS)]):
    t = rate_by(train, col, order=order, weight="weight", min_n=1); x = np.arange(len(t))
    a.bar(x - .2, 100 * t.rate, .4, label="one vote each", color="#5c7c8a"); a.bar(x + .2, 100 * t.wrate, .4, label="weighted", color="#f0a03c")
    a.set_xticks(x); a.set_xticklabels([str(i)[:14] for i in t.index], rotation=40); a.set_title(f"earn above 50k (%) by {col.replace('_', ' ')}")
ax[0].legend(frameon=False)
mv = {c: float(v.max()) for c, v in rate_moves.items()}
same_order = {c: bool((rate_by(train, c, weight="weight", min_n=1).rate.rank() == rate_by(train, c, weight="weight", min_n=1).wrate.rank()).all()) for c in ["race", "sex", "age_band"]}
rep.fig(fig, "rate_one_vote_vs_weighted", f"Weighting moves group income rates by at most {mv['race']:.2f} points for race, {mv['sex']:.2f} for sex and {mv['age_band']:.2f} for age band. The ranking of groups is unchanged for {', '.join(c.replace('_', ' ') for c, v in same_order.items() if v) or 'none of the three'}.", SEC1)
rep.result("largest share move from weighting (points)", float(max(s.max() for s in share_moves.values())))
rep.result("largest sex-rate move from weighting (points)", mv["sex"])
verdict("G2: weights move some race or age shares by more than 1 point, yet move sex income rates by less than 1 point.",
        max(share_moves["race"].max(), share_moves["age_band"].max()) > 1 and mv["sex"] < 1,
        f"the largest race or age share move is {max(share_moves['race'].max(), share_moves['age_band'].max()):.2f} points; the sex rate move is {mv['sex']:.2f} points.")

# %%
dec = pd.qcut(W, 10, labels=False, duplicates="drop"); t = train.groupby(dec).y.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.bar(t.index + 1, 100 * t["mean"], color="#5c7c8a"); ax.axhline(100 * base, ls="--", c="k", lw=1); ax.set_xlabel("weight decile (1 = smallest weights)"); ax.set_ylabel("earn above 50k (%)")
ax.set_title("Does the weight itself tell us about income?")
rep.fig(fig, "weight_decile_vs_income", f"The high-earner rate is {100*t['mean'].iloc[0]:.1f}% in the smallest-weight decile and {100*t['mean'].iloc[-1]:.1f}% in the largest, against {100*base:.1f}% overall. The spread between the two ends is {100*abs(t['mean'].iloc[-1]-t['mean'].iloc[0]):.1f} points.", SEC1)

# %% [markdown]
# **Note 1.** The weights are a property of how the survey was drawn. Models in part 2 never see the weight as an input. They are scored two ways: one vote per person (how the model does on the people in the file) and weighted (how it would do on the US population).

# %% [markdown]
# ## 2. Twins: people with identical answers
# The census form has only 40 coarse answers, so many different people share all of them. The documentation counts 46,716 "duplicate or conflicting instances" in the training file. Here I count them myself, check whether twins agree on the label, and see how many test rows have a twin in the training file.

# %%
size = train.groupby("group").y.transform("size"); grp = train.groupby("group").y.agg(["size", "mean"])
twin_rows = float((size > 1).mean()); multi = grp[grp["size"] > 1]
mixed_groups = float(((multi["mean"] > 0) & (multi["mean"] < 1)).mean())
mixed_rows = float(((train.groupby("group").y.transform("mean").between(1e-9, 1 - 1e-9)) & (size > 1)).sum() / max((size > 1).sum(), 1))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist(np.clip(multi["size"], 2, 60), bins=np.arange(2, 62), color="#5c7c8a"); ax[0].set_yscale("log"); ax[0].set_xlabel("rows in a twin group (60 = 60 or more)"); ax[0].set_ylabel("groups")
ax[0].set_title("Twin group sizes")
bk = pd.cut(multi["size"], [1, 2, 5, 20, 10**6], labels=["2", "3-5", "6-20", "21+"])
cf = multi.assign(b=bk, mixed=((multi["mean"] > 0) & (multi["mean"] < 1))).groupby("b", observed=True).mixed.agg(["mean", "size"])
ax[1].bar(cf.index.astype(str), 100 * cf["mean"], color="#c0504d"); ax[1].set_xlabel("rows in the group"); ax[1].set_ylabel("groups with both labels (%)"); ax[1].set_title("Twins that disagree on the label")
for i, (m, n) in enumerate(zip(cf["mean"], cf["size"])): ax[1].text(i, 100 * m, f"n={n:,}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "twin_groups", f"{100*twin_rows:.1f}% of rows have at least one twin. Among twin groups {100*mixed_groups:.1f}% contain both labels, with {100*cf['mean'].iloc[0]:.1f}% for pairs and {100*cf['mean'].iloc[-1]:.1f}% for the biggest bucket.", SEC2)
tw = train[size > 1]; lookup_acc = float(grp[grp["size"] > 1].apply(lambda r: max(r["mean"], 1 - r["mean"]) * r["size"], axis=1).sum() / grp[grp["size"] > 1]["size"].sum())
rep.result("rows with a twin (share)", twin_rows); rep.result("twin groups with both labels (share)", mixed_groups)
rep.result("best possible accuracy on twin rows (lookup ceiling)", lookup_acc)
verdict("G3: more than 10% of rows have a twin and twins mostly agree on the label.", twin_rows > 0.10 and mixed_groups < 0.2,
        f"{100*twin_rows:.1f}% of rows have a twin; {100*mixed_groups:.1f}% of twin groups contain both labels. A perfect lookup of twins could be right on at most {100*lookup_acc:.1f}% of twin rows.")

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
ov = float(clean(load_raw("test")).group.isin(set(train.group)).mean())
vals = [100 * twin_rows, 100 * ov]
ax.barh(["training rows with another identical\ntraining row", "test rows with an identical\ntraining row"], vals, color=["#5c7c8a", "#f0a03c"]); ax.set_xlabel("%")
for i, v in enumerate(vals): ax.text(v, i, f" {v:.1f}%", va="center")
ax.set_title("Twins inside train and between train and test")
rep.fig(fig, "train_test_overlap", f"{100*ov:.1f}% of the official test rows have an identical-answers twin in the training file. A model that memorises will look good on these rows, so part 3 also reports the exam on test rows with no twin.", SEC2)
rep.result("test rows with a twin in train (share)", ov)
print(f"test rows with a twin in train: {ov:.1%}")

# %% [markdown]
# **Note 2.** The cross-validation in part 2 keeps each twin group inside one fold. Without that, a validation row could have an identical twin in the training part and the score would be too good.

# %% [markdown]
# ## 3. The `?` code
# `?` is the one code treated as missing. In part 0 it sat mostly in the migration columns. **Why look closer:** if it only appears in one year or for one kind of person, it is a feature of how the survey was run.

# %%
mig = [c for c in train.columns if c.startswith("migration_")]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
by_year = train.groupby("year").migration_msa.apply(lambda s: s.isna().mean()); by_age = train.groupby("age_band").migration_msa.apply(lambda s: s.isna().mean()).reindex(AGE_LABELS)
ax[0].bar(by_year.index, 100 * by_year.values, color="#c0504d"); ax[0].set_xlabel("survey year (94 = 1994)"); ax[0].set_ylabel("'?' in migration msa (%)")
ax[1].bar(by_age.index, 100 * by_age.values, color="#5c7c8a"); ax[1].set_xlabel("age band"); ax[1].tick_params(axis="x", rotation=40)
fig.suptitle("Where the migration '?' comes from")
yr = by_year.sort_values()
rep.fig(fig, "unknown_by_year_and_age", f"The migration '?' share is {100*yr.iloc[0]:.1f}% in year {yr.index[0]} and {100*yr.iloc[-1]:.1f}% in year {yr.index[-1]}, and it runs from {100*by_age.min():.0f}% to {100*by_age.max():.0f}% across age bands.", SEC2)
verdict("G6: the migration '?' codes come from one survey year only.", yr.iloc[0] < 0.02 and yr.iloc[-1] > 0.3,
        f"year {yr.index[0]} has {100*yr.iloc[0]:.1f}% and year {yr.index[-1]} has {100*yr.iloc[-1]:.1f}%.")

# %%
rows = []
for c in ["migration_msa", "own_birth_country", "father_birth_country", "prev_state"]:
    m = train[c].isna(); rows.append((c.replace("_", " "), 100 * train.y[m].mean(), 100 * train.y[~m].mean(), int(m.sum())))
mm = pd.DataFrame(rows, columns=["col", "unknown", "known", "n"]).set_index("col")
fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(len(mm))
ax.bar(x - .2, mm.unknown, .4, label="answer is '?'", color="#c0504d"); ax.bar(x + .2, mm.known, .4, label="answer known", color="#4c78a8")
ax.set_xticks(x); ax.set_xticklabels(mm.index); ax.set_ylabel("earn above 50k (%)"); ax.legend(frameon=False); ax.set_title("Income rate of people whose answer is '?'")
rep.fig(fig, "unknown_vs_income", f"For own birth country, '?' people earn above 50k {mm.loc['own birth country','unknown']:.1f}% of the time against {mm.loc['own birth country','known']:.1f}% for known answers (n={int(mm.loc['own birth country','n']):,} unknown). For migration msa the two groups are {mm.loc['migration msa','unknown']:.1f}% and {mm.loc['migration msa','known']:.1f}%.", SEC2)

# %% [markdown]
# ## 4. Group gaps: raw, then like for like
# The gaps below are shown with their 95% ranges. After the raw numbers, each gap is recomputed inside narrower and narrower groups of comparable people.

# %%
def bars(col, name, title, order=None, min_n=MIN_N, horizontal=True, size=(8, 5), note="", data=None):
    d = train if data is None else data
    t = rate_by(d, col, order=order, min_n=min_n)
    fig, ax = plt.subplots(figsize=size); rate_bars(ax, t, d.y.mean(), xlabel=col.replace("_", " "), horizontal=horizontal); ax.set_title(title)
    hi, lo = t.rate.idxmax(), t.rate.idxmin()
    rep.fig(fig, name, f"Highest: {str(hi)[:40]} at {100*t.rate.max():.1f}% (n={int(t.n[hi]):,}); lowest: {str(lo)[:40]} at {100*t.rate.min():.1f}% (n={int(t.n[lo]):,}). {note}".strip(), SEC3)
    return t

kid = train[train.age < 15]
t_age = bars("age_band", "rate_by_age", "Income by age band", order=AGE_LABELS, min_n=1, horizontal=False, size=(8, 4), note=f"{int(kid.y.sum())} of the {len(kid):,} children under 15 earn above 50k.")
verdict("G4: children under 15 never earn above 50k.", kid.y.sum() == 0, f"{int(kid.y.sum())} of {len(kid):,} children are labelled above 50k.")
peak = t_age.rate.idxmax()
verdict("G7: the rate peaks at ages 45 to 54.", peak == "45-54", f"the peak is the {peak} band at {100*t_age.rate.max():.1f}%.")

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for s, c in [("Male", "#4c78a8"), ("Female", "#e07b91")]:
    t = rate_by(train[train.sex == s], "age_band", order=AGE_LABELS, min_n=MIN_N)
    ax.errorbar(range(len(t)), 100 * t.rate, yerr=[100 * (t.rate - t.lo), 100 * (t.hi - t.rate)], marker="o", capsize=3, color=c, label=s)
    ax.set_xticks(range(len(t))); ax.set_xticklabels(t.index)
ax.set_ylabel("earn above 50k (%)"); ax.set_xlabel("age band"); ax.legend(frameon=False); ax.set_title("Income by age band and sex")
tm, tf = rate_by(train[train.sex == "Male"], "age_band", order=AGE_LABELS, min_n=MIN_N), rate_by(train[train.sex == "Female"], "age_band", order=AGE_LABELS, min_n=MIN_N)
common = tm.index.intersection(tf.index); gp = (tm.rate[common] - tf.rate[common]) * 100
rep.fig(fig, "age_by_sex", f"Men are above women in {int((gp > 0).sum())} of {len(gp)} age bands. The gap is widest in the {gp.idxmax()} band at {gp.max():.1f} points and both curves peak at {tm.rate.idxmax()} for men and {tf.rate.idxmax()} for women.", SEC3)

# %%
EDU = pd.cut(train.edu_rank, [-1, 0, 8, 9, 11, 12, 14], labels=["Child", "Below high school", "High school", "Some college or associate", "Bachelors", "Masters, professional, doctorate"])
train["edu_group"] = EDU.astype(str)
t_edu = bars("edu_group", "rate_by_education", "Income by education", order=list(EDU.cat.categories), size=(8, 3.8))
low, hs = float(t_edu.rate["High school"]), float(t_edu.rate["Bachelors"])
verdict("G10: a bachelors degree has at least 4 times the high earner rate of a high school graduate.", hs / low >= 4, f"{100*hs:.1f}% against {100*low:.1f}%, a ratio of {hs/low:.1f}.")

# %%
hm = train[train.age >= 18].groupby(["edu_group", "age_band"]).y.agg(["mean", "size"]).reset_index()
piv = hm.pivot(index="edu_group", columns="age_band", values="mean").reindex(index=list(EDU.cat.categories[1:]), columns=AGE_LABELS[1:]) * 100
cnt = hm.pivot(index="edu_group", columns="age_band", values="size").reindex(index=piv.index, columns=piv.columns)
fig, ax = plt.subplots(figsize=(9, 4.2)); sns.heatmap(piv.where(cnt >= MIN_N), annot=True, fmt=".0f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "earn above 50k (%)"}); ax.set_ylabel(""); ax.set_xlabel("age band")
ax.set_title("Income by education and age (cells with fewer than %d people left blank)" % MIN_N)
inc = sum(bool((piv[c].dropna().diff().dropna() >= 0).all()) for c in piv.columns)
rep.fig(fig, "education_by_age_heatmap", f"The richest cell is {piv.stack().idxmax()[0]} aged {piv.stack().idxmax()[1]} at {piv.stack().max():.0f}%. The rate rises with every education step in {inc} of {piv.shape[1]} age bands.", SEC3)

# %%
adult = train[(train.age >= 18)]
bars("class_of_worker", "rate_by_class_of_worker", "Income by class of worker", min_n=MIN_N, data=adult, size=(8, 4))
bars("marital_status", "rate_by_marital_status", "Income by marital status (adults)", min_n=MIN_N, data=adult, size=(8, 4))
bars("major_occupation", "rate_by_occupation", "Income by major occupation (adults)", min_n=MIN_N, data=adult, size=(8, 5))
bars("major_industry", "rate_by_industry", "Income by major industry (adults)", min_n=MIN_N, data=adult, size=(8, 6.5))

# %%
wk = pd.cut(train.weeks_worked, [-1, 0, 26, 51, 52], labels=["0 weeks", "1-26", "27-51", "52 weeks"]); train["weeks_band"] = wk.astype(str)
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(4)
for k, (s, c) in enumerate([("Male", "#4c78a8"), ("Female", "#e07b91")]):
    t = rate_by(adult[adult.sex == s].assign(weeks_band=train.weeks_band), "weeks_band", order=list(wk.cat.categories), min_n=MIN_N)
    ax.bar(np.arange(len(t)) + (k - .5) * .38, 100 * t.rate, .38, color=c, label=s, yerr=[100 * (t.rate - t.lo), 100 * (t.hi - t.rate)], capsize=2)
    ax.set_xticks(np.arange(len(t))); ax.set_xticklabels(t.index)
ax.set_ylabel("earn above 50k (%)"); ax.set_xlabel("weeks worked in the year"); ax.legend(frameon=False); ax.set_title("Income by weeks worked, adults")
full = adult[adult.full_year == 1]; rf = wr(full)
rep.fig(fig, "rate_by_weeks_and_sex", f"Among adults who worked all 52 weeks {100*rf:.1f}% (weighted) earn above 50k, against {100*wr(adult[adult.full_year == 0]):.1f}% of the rest. The man-woman gap in the 52-week bar (one vote each) is {100*(adult[(adult.full_year==1)&(adult.sex=='Male')].y.mean() - adult[(adult.full_year==1)&(adult.sex=='Female')].y.mean()):.1f} points.", SEC3)

# %%
train["money_flag"] = np.select([(train.has_gain == 1) | (train.has_div == 1)], ["capital gain or dividend"], "neither")
t_m = rate_by(adult.assign(money_flag=train.money_flag), "money_flag", min_n=1)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); rate_bars(ax[0], t_m, adult.y.mean(), "adults", horizontal=True); ax[0].set_title("Any capital gain or dividend?")
cg = train[train.capital_gains > 0]; bins = pd.qcut(cg.capital_gains, 5, duplicates="drop"); tt = cg.groupby(bins, observed=True).y.mean()
ax[1].bar([f"{int(i.left):,}+" for i in tt.index], 100 * tt.values, color="#5c7c8a"); ax[1].set_xlabel("capital gain size band ($)"); ax[1].set_ylabel("earn above 50k (%)"); ax[1].set_title("Among people with a gain")
ratio_m = t_m.rate["capital gain or dividend"] / t_m.rate["neither"]
rep.fig(fig, "capital_income", f"Adults with a capital gain or dividend earn above 50k {100*t_m.rate['capital gain or dividend']:.1f}% of the time against {100*t_m.rate['neither']:.1f}% for the rest, a ratio of {ratio_m:.1f}. Among people with a gain, the top fifth by size has a rate of {100*tt.iloc[-1]:.0f}%.", SEC3)
verdict("G8: any capital gain or dividend multiplies the high-earner rate by more than 3.", ratio_m > 3, f"the ratio among adults is {ratio_m:.1f}.")

# %%
tw_ = train[train.wage_per_hour > 0]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].hist(tw_.wage_per_hour.clip(upper=3000), bins=60, color="#5c7c8a"); ax[0].set_xlabel("wage per hour (cents, clipped at 3000)"); ax[0].set_ylabel("people"); ax[0].set_title("People with an hourly wage")
tb = pd.cut(tw_.wage_per_hour, [0, 500, 800, 1200, 2000, 1e6], labels=["under 500", "500-800", "800-1200", "1200-2000", "2000+"]); g = tw_.groupby(tb, observed=True).y.agg(["mean", "size"])
ax[1].bar(g.index.astype(str), 100 * g["mean"], color="#5c7c8a"); ax[1].set_xlabel("wage per hour (cents)"); ax[1].set_ylabel("earn above 50k (%)"); ax[1].set_title("Income by hourly wage")
rep.fig(fig, "hourly_wage", f"Only {100*(train.wage_per_hour > 0).mean():.1f}% of people report an hourly wage, so the column is zero for {100*(train.wage_per_hour == 0).mean():.1f}%. Among those who report one, the high-earner rate is {100*g['mean'].iloc[0]:.1f}% in the lowest band and {100*g['mean'].iloc[-1]:.1f}% in the top band.", SEC3)

# %%
bars("citizenship", "rate_by_citizenship", "Income by citizenship (adults)", min_n=MIN_N, data=adult, size=(8, 3.6))
bars("household_summary", "rate_by_household_role", "Income by household role", min_n=MIN_N, size=(8, 4))

# %% [markdown]
# ### Like-for-like: how much of a gap is left?
# For women versus men, and for each race versus White people, the next cells narrow the group of comparison step by step. **Why:** if a gap vanishes once people are matched on age, work and education, the raw gap came from those differences. If it persists, something else is going on that these columns cannot explain.

# %%
def steps(d):
    a = d[d.age.between(25, 64)]; b = a[a.full_year == 1]; c = b[b.edu_rank >= 12]
    return [("everyone", d), ("ages 25-64", a), ("... and worked all 52 weeks", b), ("... and bachelors or higher", c)]

fig, ax = plt.subplots(figsize=(10, 4.2)); gaps = {}
for k, (s, c) in enumerate([("Male", "#4c78a8"), ("Female", "#e07b91")]):
    rs = [wr(d[d.sex == s]) if (d.sex == s).sum() >= MIN_N else np.nan for _, d in steps(train)]
    ax.bar(np.arange(4) + (k - .5) * .38, 100 * np.array(rs), .38, color=c, label=s)
    gaps[s] = rs
nn = [(d.sex == "Female").sum() for _, d in steps(train)]
ax.set_xticks(range(4)); ax.set_xticklabels([f"{n}\n(women n={m:,})" for (n, _), m in zip(steps(train), nn)], fontsize=8); ax.set_ylabel("earn above 50k, weighted (%)")
ax.legend(frameon=False); ax.set_title("The man-woman gap, for narrower and narrower groups")
gp_ = [100 * (m - f) for m, f in zip(gaps["Male"], gaps["Female"])]
ratio_steps = ", ".join("%.2f" % (m / f) for m, f in zip(gaps["Male"], gaps["Female"]))
rep.fig(fig, "sex_gap_like_for_like", f"The weighted man-woman gap is {gp_[0]:.1f} points for everyone, {gp_[1]:.1f} for ages 25-64, {gp_[2]:.1f} for those who also worked 52 weeks and {gp_[3]:.1f} among those who also hold a bachelors degree or higher. As a ratio of rates the steps read {ratio_steps}.", SEC3)
rep.result("sex gap, everyone (points)", gp_[0]); rep.result("sex gap, 25-64 full-year bachelors+ (points)", gp_[3])
rat = [m / f for m, f in zip(gaps["Male"], gaps["Female"])]
verdict("G5: the ratio of man to woman rates shrinks as we compare like with like, yet stays above 1.", rat[3] < rat[0] and rat[3] > 1,
        f"the ratio is {rat[0]:.2f} for everyone and {rat[3]:.2f} in the narrowest group; in points the gap goes from {gp_[0]:.1f} to {gp_[3]:.1f} because every rate is higher among full-year graduates.")
rep.result("sex rate ratio, everyone", float(rat[0])); rep.result("sex rate ratio, narrowest group", float(rat[3]))

# %%
races = ["White", "Black", "Asian or Pacific Islander"]; fig, ax = plt.subplots(figsize=(10, 4.2)); rg = {}
for k, (r, c) in enumerate(zip(races, ["#4c78a8", "#c0504d", "#59a14f"])):
    rs = [wr(d[d.race == r]) if (d.race == r).sum() >= MIN_N else np.nan for _, d in steps(train)]
    ax.bar(np.arange(4) + (k - 1) * .27, 100 * np.array(rs), .27, color=c, label=r); rg[r] = rs
ax.set_xticks(range(4)); ax.set_xticklabels([n for n, _ in steps(train)], fontsize=8); ax.set_ylabel("earn above 50k, weighted (%)"); ax.legend(frameon=False, fontsize=8)
ax.set_title("Race gaps, for narrower and narrower groups")
gb = [100 * (a - b) for a, b in zip(rg["White"], rg["Black"])]
rep.fig(fig, "race_gap_like_for_like", f"The weighted White-Black gap is {gb[0]:.1f} points for everyone and {gb[3]:.1f} in the narrowest group (ages 25-64, 52 weeks, bachelors or higher). Asian or Pacific Islander people are at {100*rg['Asian or Pacific Islander'][0]:.1f}% against {100*rg['White'][0]:.1f}% for White people in the first bar.", SEC3)
rep.result("White-Black gap, everyone (points)", gb[0]); rep.result("White-Black gap, narrowest group (points)", gb[3])

# %% [markdown]
# **Note 3.** Matching on a few columns is crude, since the narrowest group is small and the matching columns are themselves shaped by society. The next figure uses a regression to control for many columns at once, and reports an odds ratio.

# %%
ad = train[train.age >= 18].sample(min(len(train[train.age >= 18]), int(60000 * CFG["cv_frac"] / 0.3) if not SMOKE else 20000), random_state=0)
def male_odds(controls, weighted):
    parts = [(ad.sex == "Male").astype(float).values[:, None]]
    if controls:
        enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False).fit(ad[controls].fillna("?").astype(str)); parts.append(enc.transform(ad[controls].fillna("?").astype(str)))
    X = np.hstack(parts)
    m = LogisticRegression(C=100, max_iter=500).fit(X, ad.y, sample_weight=(ad.weight / ad.weight.mean()).values if weighted else None)
    return float(np.exp(m.coef_[0, 0]))
ctl = [[], ["age_band"], ["age_band", "edu_group"], ["age_band", "edu_group", "weeks_band"], ["age_band", "edu_group", "weeks_band", "major_occupation"],
       ["age_band", "edu_group", "weeks_band", "major_occupation", "class_of_worker", "marital_status"]]
lab_ = ["no controls", "+ age", "+ education", "+ weeks worked", "+ occupation", "+ class of worker, marital status"]
with stage("odds ratios", 600):
    orr = pd.DataFrame({"unweighted": [male_odds(c, False) for c in ctl], "weighted": [male_odds(c, True) for c in ctl]}, index=lab_)
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.plot(orr.index, orr.unweighted, "o-", label="one vote each"); ax.plot(orr.index, orr.weighted, "s--", label="weighted")
ax.axhline(1, c="k", lw=1); ax.set_ylabel("odds ratio, man vs woman"); ax.tick_params(axis="x", rotation=30); ax.legend(frameon=False); ax.set_title("Man-woman odds ratio as controls are added (adults)")
rep.fig(fig, "sex_odds_ratio_by_controls", f"With no controls men have {orr.unweighted.iloc[0]:.2f} times the odds of earning above 50k. After controlling for age, education, weeks, occupation, class of worker and marital status the odds ratio is {orr.unweighted.iloc[-1]:.2f} (weighted {orr.weighted.iloc[-1]:.2f}), still {'above' if orr.unweighted.iloc[-1] > 1.05 else 'close to'} 1.", SEC3)
rep.result("man vs woman odds ratio, no controls", float(orr.unweighted.iloc[0])); rep.result("man vs woman odds ratio, all controls", float(orr.unweighted.iloc[-1]))

# %% [markdown]
# ## 5. Which columns carry the label, and which carry the sensitive columns?
# A column that predicts income **and** predicts sex or race can pass on group information even when the sensitive column itself is removed. Part 2 tests that directly; here I map the candidates.

# %%
sm = train.sample(min(len(train), 60000 if not SMOKE else 20000), random_state=1)
def binned(s):
    if pd.api.types.is_numeric_dtype(s):
        return pd.qcut(s, 10, duplicates="drop").astype(str)
    return s.fillna("?").astype(str)
def nmi(s, t):
    b = binned(s); return mutual_info_score(b, t) / mutual_info_score(t, t)
cols = [c for c in CAT + NUM if c not in SENSITIVE]
mi = pd.DataFrame({"label": [nmi(sm[c], sm.y) for c in cols], "sex": [nmi(sm[c], sm.sex) for c in cols], "race": [nmi(sm[c], sm.race) for c in cols]}, index=cols)
top = mi.label.sort_values(ascending=False).head(20)
fig, ax = plt.subplots(figsize=(8, 6)); ax.barh([c.replace("_", " ") for c in top.index], 100 * top.values, color="#5c7c8a"); ax.invert_yaxis(); ax.set_xlabel("% of the label's uncertainty explained by this one column")
ax.set_title("Mutual information with income (top 20 columns)")
rep.fig(fig, "mutual_information_label", f"The strongest single columns are {', '.join(c.replace('_', ' ') for c in top.index[:3])}, explaining {100*top.iloc[0]:.1f}%, {100*top.iloc[1]:.1f}% and {100*top.iloc[2]:.1f}% of the label's uncertainty. No column explains more than {100*top.iloc[0]:.1f}%, so income comes from many columns together.", "4. Columns, proxies and leakage")

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6)); prox = {}
for a, s in zip(ax, ["sex", "race"]):
    a.scatter(100 * mi.label, 100 * mi[s], s=22, color="#5c7c8a")
    score_ = (mi.label / mi.label.max()) * (mi[s] / mi[s].max()); prox[s] = score_.sort_values(ascending=False).head(4).index.tolist()
    for c in prox[s][:5]: a.annotate(c.replace("_", " "), (100 * mi.label[c], 100 * mi[s][c]), fontsize=8, xytext=(3, 3), textcoords="offset points")
    a.set_xlabel("explains income (% of uncertainty)"); a.set_ylabel(f"explains {s} (% of uncertainty)"); a.set_title(f"Proxy candidates for {s}")
rep.fig(fig, "proxy_map", f"Columns near the top right carry both income and group information. The most likely sex proxies are {', '.join(c.replace('_', ' ') for c in prox['sex'][:3])}; for race they are {', '.join(c.replace('_', ' ') for c in prox['race'][:3])}.", "4. Columns, proxies and leakage")
rep.result("sex proxy candidates", prox["sex"][:3]); rep.result("race proxy candidates", prox["race"][:3])

# %%
numc = ["age", "wage_per_hour", "capital_gains", "capital_losses", "dividends", "num_employer", "weeks_worked", "edu_rank"]
cm_ = train[numc + ["y"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(7.5, 6)); sns.heatmap(cm_, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax, cbar=False); ax.set_title("Rank correlations of the numeric columns and the label")
yc = cm_["y"].drop("y")
rep.fig(fig, "numeric_correlations", f"Against the label, the strongest rank correlation is {yc.abs().idxmax().replace('_', ' ')} at {yc[yc.abs().idxmax()]:.2f}. The weakest is {yc.abs().idxmin().replace('_', ' ')} at {yc[yc.abs().idxmin()]:.2f}. Weeks worked and number of employees move together at {cm_.loc['weeks_worked','num_employer']:.2f}.", "4. Columns, proxies and leakage")

# %% [markdown]
# **Leakage check.** The question is whether any column gives away the answer. A column that alone separates the classes almost perfectly is either a leak or a restatement of income. Each column below is scored alone: its answers are turned into the share of high earners seen in half of the people (split by twin group), then used to rank the other half.

# %%
fold = (train.group % 2).values; aucs = {}
for c in cols:
    s = binned(train[c]); a, b = fold == 0, fold == 1
    rate = train.y[a].groupby(s[a]).mean(); pred = s[b].map(rate).fillna(train.y[a].mean())
    aucs[c] = roc_auc_score(train.y[b], pred)
au = pd.Series(aucs).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5.5)); t15 = au.head(15); ax.barh([c.replace("_", " ") for c in t15.index], t15.values, color="#5c7c8a"); ax.invert_yaxis(); ax.set_xlim(.5, 1); ax.axvline(.9, ls="--", c="k", lw=1)
ax.set_xlabel("AUC of the column alone (0.5 = coin flip, dashed = 0.9)"); ax.set_title("Single-column predictive power")
rep.fig(fig, "single_column_auc", f"The strongest single column is {au.index[0].replace('_', ' ')} with AUC {au.iloc[0]:.3f}; the next two are {au.index[1].replace('_', ' ')} ({au.iloc[1]:.3f}) and {au.index[2].replace('_', ' ')} ({au.iloc[2]:.3f}). The dashed line marks 0.9.", "4. Columns, proxies and leakage")
verdict("G9: no single column alone reaches AUC 0.9.", au.iloc[0] < 0.9, f"the best single column ({au.index[0]}) reaches {au.iloc[0]:.3f}.")
rep.result("best single-column AUC", float(au.iloc[0])); rep.result("best single column", au.index[0])

# %% [markdown]
# ## What part 1 decided
# * Models never see the weight. Scores are reported one-vote and weighted side by side.
# * Cross-validation keeps twin groups together; part 3 reports the exam on all test rows and on test rows without a twin in the training file.
# * `?` stays a missing value (LightGBM treats it natively; the other encoders get it as its own answer).
# * Sex, race and Hispanic origin are tested both in and out of the model in part 2, and the proxy columns above are the ones to watch.

# %%
print("figures so far:", rep.count())
