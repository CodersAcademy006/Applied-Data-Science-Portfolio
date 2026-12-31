# ---
# jupyter:
#   kernelspec:
#     display_name: adsp
#     language: python
#     name: adsp
# ---

# %% [markdown]
# # 01. Check the data, build the groups, look around, write the guesses
#
# Group rule: anyone marked Hispanic or Latino is "Hispanic"; everyone else goes by the first race listed.
# White (not Hispanic) is the comparison group. People whose race was not given stay in their own group.
# Outcome: denied, against approved (originated, or approved and not taken).

# %%
import sys, pathlib, warnings
HERE = pathlib.Path.cwd().parent
sys.path[:0] = [str(HERE / "src"), str(HERE.parents[1])]
warnings.filterwarnings("ignore", category=FutureWarning)
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import hmda
from plots import *
from reportkit import Report
rep = Report(HERE)
GROUPS = hmda.GROUPS

# %%
raw = hmda.raw()
d = hmda.prepare(raw)
n = len(d)
base = d.denied.mean()
rep.result("applications with a decision", int(n))
rep.result("overall denial rate", float(base))
print(n, base)

# %% [markdown]
# ## Audit

# %%
key = ["lender", "sequence_number"]
dup_key = int(d.duplicated(key).sum())
checks = pd.Series({"same lender and sequence number twice": dup_key,
                    "income missing": int(d.income.isna().sum()),
                    "income above $1 million": int((d.income > 1000).sum()),
                    "loan above 20 times income": int((d.lti > 20).sum()),
                    "county missing": int((d.county == "missing").sum()),
                    "tract income ratio missing": int(d.tract_to_msamd_income.isna().sum())})
rep.fig(barh(checks, "applications", "Audit of the decided applications", ORANGE), "audit",
        f"{dup_key} repeated filing keys. Income is missing on {100*d.income.isna().mean():.1f}% of rows, kept as its own matching band so nobody is dropped for it.", "1. Audit")

# %%
miss = d.assign(m=d.income.isna()).groupby("purpose").agg(missing=("m", "mean"))
rep.fig(barh(100 * miss.missing.sort_values(ascending=False), "% with no income", "Missing income by loan purpose", ORANGE, "{:.1f}%"), "income_missing_purpose",
        f"Missing income runs from {100*miss.missing.min():.1f}% to {100*miss.missing.max():.1f}% across purposes, so it depends on the kind of loan.", "1. Audit")

# %%
g = d.group.value_counts()
rep.fig(barh(g, "applications", "Applicants by group"), "group_sizes",
        f"White applicants are {100*g['White']/n:.0f}%; the smallest group, {g.index[-1]}, still has {g.iloc[-1]:,}. Race was not given for {100*g['Not provided']/n:.0f}%.", "1. Audit")

# %%
np_l = d.assign(x=d.group == "Not provided").groupby("lender").x.agg(["mean", "size"]).query("size>=200")
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.hist(100 * np_l["mean"], bins=30, color=BLUE); ax.set_xlabel("% of a lender's applications with race not given"); ax.set_ylabel("lenders"); ax.set_title("Who leaves race blank")
rep.fig(fig, "not_provided_by_lender", f"Among {len(np_l)} lenders with 200 or more decisions, the blank share ranges from {100*np_l['mean'].min():.0f}% to {100*np_l['mean'].max():.0f}%, so blank race partly depends on the lender.", "1. Audit")

# %% [markdown]
# ## Raw gaps
# This is the chart most public notebooks stop at.

# %%
r = rates(d, "group").sort_values("mean", ascending=False)
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(r.index, 100 * r["mean"], xerr=[100 * (r["mean"] - r.lo), 100 * (r.hi - r["mean"])], color=BLUE)
ax.invert_yaxis(); ax.set_xlabel("denied (%), 95% range"); ax.set_title("Denial rate by group, nothing held fixed")
rw = r.loc["White", "mean"]
rep.fig(fig, "raw_rates", "Raw denial rates: " + ", ".join(f"{i} {100*v:.1f}%" for i, v in r["mean"].items()) + ".", "2. Raw gaps")
for grp in GROUPS:
    rep.result(f"raw gap {grp} (points)", float(100 * (r.loc[grp, "mean"] - rw)))

# %%
rs = rates(d, "sex")
rep.fig(barh(100 * rs["mean"], "denied (%)", "Denial rate by sex of first applicant", BLUE, "{:.1f}%"), "raw_sex",
        f"Female {100*rs.loc['Female','mean']:.1f}% against male {100*rs.loc['Male','mean']:.1f}%, a raw difference of {100*(rs.loc['Female','mean']-rs.loc['Male','mean']):+.1f} points.", "2. Raw gaps")

# %% [markdown]
# ## Do the groups ask for the same thing?

# %%
def mix(col, title, name):
    t = 100 * pd.crosstab(d.group, d[col], normalize="index").loc[["White"] + GROUPS]
    top = (t - t.loc["White"]).abs().stack().idxmax()
    rep.fig(heat(t, title, "{:.0f}"), name,
            f"Largest difference from White applicants: {top[0]} applicants, '{top[1]}', {t.loc[top]:.0f}% against {t.loc['White', top[1]]:.0f}%.", "3. Different applications")

mix("loan_type", "Loan type mix (% of each group)", "mix_type")
mix("purpose", "Purpose mix (% of each group)", "mix_purpose")
mix("property", "Property mix (% of each group)", "mix_property")

# %%
for col, title, name, unit in [("income", "Applicant income by group", "income_by_group", "income ($000)"), ("lti", "Loan-to-income by group", "lti_by_group", "loan / income")]:
    keys = ["White"] + GROUPS
    vals = [d.loc[d.group == k, col].dropna() for k in keys]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.boxplot(vals, vert=False, showfliers=False, tick_labels=keys); ax.invert_yaxis(); ax.set_xlabel(unit); ax.set_title(title)
    med = {k: v.median() for k, v in zip(keys, vals)}
    lo, hi = min(med, key=med.get), max(med, key=med.get)
    rep.fig(fig, name, f"Group medians run from {med[lo]:.1f} ({lo}) to {med[hi]:.1f} ({hi}); White applicants are at {med['White']:.1f}.", "3. Different applications")

# %%
dec = [str(i) for i in range(10)]
d2 = d[d.income_band >= 0]
fig, t = lines_by_group(d2, "income_band", list(range(10)), ["White"] + GROUPS, "Denial rate by income tenth", "income tenth (0 lowest)")
rep.fig(fig, "rate_by_income", f"White applicants go from {t.White.iloc[0]*100:.1f}% denied in the lowest income tenth to {t.White.iloc[-1]*100:.1f}% in the highest. Black applicants in the highest tenth: {t.Black.iloc[-1]*100:.1f}%.", "4. One column at a time")
for col, name, title, xl in [("lti_band", "rate_by_lti", "Denial rate by loan-to-income eighth", "loan-to-income eighth"), ("amount_band", "rate_by_amount", "Denial rate by loan size eighth", "loan size eighth")]:
    fig, t = lines_by_group(d[d[col] >= 0], col, list(range(8)), ["White"] + GROUPS, title, xl)
    rep.fig(fig, name, f"White applicants: {100*t.White.iloc[0]:.1f}% denied in the first band and {100*t.White.iloc[-1]:.1f}% in the last; the Black line sits above the White line in {int((t.Black > t.White).sum())} of {int(t.Black.notna().sum())} bands.", "4. One column at a time")

# %%
for col, name, title in [("purpose", "rate_by_purpose", "Denial rate by purpose"), ("loan_type", "rate_by_type", "Denial rate by loan type"), ("property", "rate_by_property", "Denial rate by property"), ("lien", "rate_by_lien", "Denial rate by lien")]:
    r = rates(d, col)["mean"].sort_values(ascending=False) * 100
    rep.fig(barh(r, "denied (%)", title, BLUE, "{:.1f}%"), name, f"Highest: {r.index[0]} at {r.iloc[0]:.1f}%. Lowest: {r.index[-1]} at {r.iloc[-1]:.1f}%.", "4. One column at a time")

# %%
r = rates(d, "county").query("size>=1000")["mean"].sort_values(ascending=False) * 100
rep.fig(barh(r, "denied (%)", "Counties with 1,000+ decisions", BLUE, "{:.1f}"), "rate_by_county", f"County denial rates run from {r.min():.1f}% ({r.index[-1]}) to {r.max():.1f}% ({r.index[0]}).", "4. One column at a time")

# %% [markdown]
# ## Lenders

# %%
L = d.groupby("lender").agg(n=("denied", "size"), rate=("denied", "mean"), black=("group", lambda s: (s == "Black").mean()), hisp=("group", lambda s: (s == "Hispanic").mean())).query("n>=200")
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.scatter(L.n, 100 * L.rate, s=10, color=BLUE, alpha=.6); ax.set_xscale("log"); ax.set_xlabel("decisions by the lender (log)"); ax.set_ylabel("denied (%)"); ax.set_title("Lenders differ a lot")
rep.fig(fig, "lender_rates", f"Across {len(L)} lenders the denial rate runs from {100*L.rate.min():.0f}% to {100*L.rate.max():.0f}%, with a median of {100*L.rate.median():.0f}%.", "5. Lenders")

# %%
q = pd.qcut(L.rate, 4, labels=["strictest quarter" if i == 3 else f"quarter {i+1}" for i in range(4)])
lq = d.lender.map(q)
t = 100 * pd.crosstab(d.group, lq, normalize="index").loc[["White"] + GROUPS]
rep.fig(heat(t, "Where each group applies (% of group)", "{:.0f}"), "lender_choice",
        f"{t.loc['Black','strictest quarter']:.0f}% of Black and {t.loc['Hispanic','strictest quarter']:.0f}% of Hispanic applications go to the lenders with the highest denial rates, against {t.loc['White','strictest quarter']:.0f}% for White.", "5. Lenders")

# %% [markdown]
# ## Stated reasons

# %%
den = d[d.denied == 1]
t = 100 * pd.crosstab(den.group, den.reason, normalize="index").loc[["White"] + GROUPS]
rep.fig(heat(t, "First denial reason (% of each group's denials)", "{:.0f}", size=(12, 4)), "reasons",
        f"No reason is recorded on {100*(den.reason=='No reason given').mean():.0f}% of denials. Credit history is given for {t.loc['Black','Credit history']:.0f}% of Black denials and {t.loc['White','Credit history']:.0f}% of White ones.", "6. Reasons and drop-out")

# %%
a = raw.copy()
a["group"] = hmda.group_of(a.applicant_race_name_1, a.applicant_ethnicity_name)
a = a[a.action_taken_name != "Loan purchased by the institution"]
t = 100 * pd.crosstab(a.group, a.action_taken_name, normalize="index").loc[["White"] + GROUPS, ["Application withdrawn by applicant", "File closed for incompleteness"]]
rep.fig(heat(t, "Files that never reach a decision (% of each group)", "{:.1f}"), "drop_out",
        f"Closed as incomplete: {t.iloc[:,1].loc['White']:.1f}% for White, {t.iloc[:,1].loc['Black']:.1f}% for Black, {t.iloc[:,1].loc['Hispanic']:.1f}% for Hispanic applicants. These files are outside the main outcome.", "6. Reasons and drop-out")

# %% [markdown]
# ## Guesses, written before the matching and the models are run
#
# 1. **H1.** Matching on everything recorded removes more than half of the raw Black against White gap.
# 2. **H2.** Matching on the lender changes the gaps more than adding income does.
# 3. **H3.** Credit history is the denial reason that carries the largest part of the Black gap left after matching.
# 4. **H4.** The Black gap left after matching is bigger for home purchase than for refinancing.
# 5. **H5.** An unrecorded trait would need a risk ratio of 2 or more (E-value) to explain the Black gap left after matching.
# 6. **H6.** After matching, women and men differ by less than 2 points.
#
# Verdicts are computed in notebook 03.
