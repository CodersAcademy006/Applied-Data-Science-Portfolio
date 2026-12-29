# ---
# jupyter:
#   kernelspec:
#     display_name: adsp
#     language: python
#     name: adsp
# ---

# %% [markdown]
# # 00. What we have
#
# Washington State mortgage applications for 2016, as published under the Home Mortgage Disclosure Act (HMDA).
# Lenders have to file one row per application. The copy used here is on Kaggle
# (miker400/washington-state-home-mortgage-hdma2016, licence CC0), made from the CFPB data tool.
# The question of the whole study: approval rates differ between applicant groups, so how much of each
# difference is left after comparing applicants who look the same on paper, and what would a thing
# missing from the paper have to be like to explain the rest?
#
# This first notebook only looks at the raw table.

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
n = len(raw)
print(raw.shape)
raw.head()

# %%
raw.dtypes.to_frame("type").assign(missing=raw.isna().mean().round(3), distinct=raw.nunique())

# %% [markdown]
# `action_taken_name` says what happened to each application. Only some of these are a yes or no from the lender.

# %%
a = raw.action_taken_name.value_counts()
kept = a.reindex(hmda.APPROVED + hmda.DENIED).fillna(0).sum()
rep.fig(barh(a, "applications", "What happened to each application"), "actions",
        f"{n:,} rows; {100*kept/n:.0f}% carry a lender decision (approved or denied) and the rest were withdrawn, left incomplete or bought from another lender.", "0. What we have")
rep.result("rows in file", int(n))

# %%
funnel = pd.Series({"all rows": n,
                    "without loans bought from others": n - a.get("Loan purchased by the institution", 0),
                    "without withdrawn files": n - a.get("Loan purchased by the institution", 0) - a.get("Application withdrawn by applicant", 0),
                    "with a lender decision": kept})
rep.fig(barh(funnel, "rows", "How the study population is reached"), "funnel",
        f"The study keeps {int(kept):,} applications with a decision; {int(n-kept):,} rows have none.", "0. What we have")

# %%
m = 100 * raw.isna().mean().sort_values(ascending=False).head(8)
rep.fig(barh(m, "% of rows empty", "Emptiest columns", ORANGE, "{:.1f}%"), "missing",
        f"Applicant income is empty on {100*raw.applicant_income_000s.isna().mean():.1f}% of rows; denial reasons are empty mostly because there was no denial.", "0. What we have")

# %% [markdown]
# A lender sees far more than this file holds. The next table is written by hand from the column list:
# it says which of the usual underwriting inputs exist here.

# %%
need = pd.DataFrame({"input": ["income", "loan amount", "loan type and purpose", "neighbourhood", "lender", "credit score", "debt-to-income", "loan-to-value", "savings and assets", "job history"],
                     "in file": [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]})
fig, ax = plt.subplots(figsize=(7, 4))
ax.barh(need["input"], np.ones(len(need)), color=[BLUE if v else RED for v in need["in file"]])
ax.invert_yaxis(); ax.set_xticks([]); ax.grid(False)
for i, v in enumerate(need["in file"]):
    ax.text(.5, i, "recorded" if v else "missing", ha="center", va="center", color="white")
ax.set_title("Underwriting inputs: in this file or missing")
rep.fig(fig, "recorded_or_not", f"{int((need['in file']==0).sum())} of {len(need)} common underwriting inputs are missing, credit score among them.", "0. What we have")

# %%
for col, name, title in [("loan_purpose_name", "purpose", "Loan purpose"), ("loan_type_name", "loan_type", "Loan type")]:
    s = raw[col].value_counts()
    rep.fig(barh(s, "rows", title), name, f"{s.index[0]} is the largest with {100*s.iloc[0]/n:.0f}% of rows.", "0. What we have")

# %%
for col, name, title, unit in [("applicant_income_000s", "income_hist", "Applicant income", "income ($000, log scale)"),
                               ("loan_amount_000s", "amount_hist", "Loan amount", "loan amount ($000, log scale)")]:
    s = raw[col].dropna(); s = s[s > 0]
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(s, bins=np.logspace(0, np.log10(s.max()), 70), color=BLUE)
    ax.set_xscale("log"); ax.axvline(s.median(), color=RED); ax.set_xlabel(unit); ax.set_ylabel("rows"); ax.set_title(title)
    rep.fig(fig, name, f"Median {s.median():,.0f} thousand dollars, 99th percentile {s.quantile(.99):,.0f}, largest {s.max():,.0f}.", "0. What we have")

# %%
c = raw.county_name.value_counts()
rep.fig(barh(c.head(12), "rows", "Largest counties"), "counties", f"{c.index[0]} alone holds {100*c.iloc[0]/n:.0f}% of rows; there are {len(c)} counties.", "0. What we have")

# %%
l = (raw.agency_abbr + "-" + raw.respondent_id.astype(str)).value_counts()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.plot(np.arange(1, len(l) + 1), 100 * l.cumsum().to_numpy() / n, color=BLUE)
ax.set_xscale("log"); ax.set_xlabel("lenders, largest first (log scale)"); ax.set_ylabel("% of rows covered"); ax.set_title("Lender concentration")
rep.fig(fig, "lender_concentration", f"{len(l)} lenders filed; the largest 20 cover {100*l.head(20).sum()/n:.0f}% of rows.", "0. What we have")
rep.result("lenders", int(len(l)))
