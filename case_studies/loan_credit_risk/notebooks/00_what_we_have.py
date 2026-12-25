# %% [markdown]
# # Loan and credit risk, part 0: what is actually in these files?
#
# **The question.** A lender has a table of past loan applications and knows which ones ended in default (the borrower stopped paying). Five things to find out:
# 1. Which applicants default?
# 2. How good is a model at ranking them, riskiest first?
# 3. Where should the lender draw the line ("approve if the default score is below X") so it makes the most money, under costs I state openly as assumptions?
# 4. Are the scores honest numbers? When the model says 20%, do about 20% of those loans default?
# 5. Do different groups (age, home ownership) get treated differently? This is a **description** of how the scores behave. It has no legal meaning.
#
# **The files.** The repo already had a notebook, `Loan_Approval_System.ipynb`, that fits a random forest on a loan table and reports accuracy only. Accuracy hides the things a lender cares about (ranking, money, honesty of the scores, who gets refused), so this study rebuilds the work from the raw rows up.
# * `credit_risk.csv` (32,581 rows): the original credit-risk table. This is the main data.
# * `synthetic.csv` (58,645 rows): from a Kaggle playground competition. Its rows were produced by a model trained on the original table, so they look like it without being real people. I use it only in one experiment in notebook 02.
#
# **Why start by reading rows.** If I read real rows first, every cleaning rule later has a reason I can point to. I write what I notice as **Note** lines; they are copied into `NOTES.md`.
#
# **Words used here.** **Default** = the borrower stopped paying (`loan_status` is 1). **Grade** = the lender's own letter score, A (safest) to G. **Interest rate** = what the borrower is charged, in percent per year. **Loan percent income** = loan amount divided by yearly income.

# %%
import sys, pathlib, warnings, os
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from lcr import SMOKE, load_raw, RENAME, DATA
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/lcr_smoke" if SMOKE else PROJ)
SEC = "0. What we have"
raw = load_raw()
print("smoke sample" if SMOKE else "full data", raw.shape)
raw.head(8)

# %% [markdown]
# ## 1. The first look
# **Why:** shape, column types and a few random rows show what one row means and whether anything is already strange.

# %%
print("rows", len(raw), "| columns", raw.shape[1], "| default rate", round(raw.y.mean() * 100, 2), "%")
raw.dtypes.to_frame("type").join(raw.isna().sum().rename("empty cells")).T

# %%
raw.sample(12, random_state=1)

# %% [markdown]
# **Note 1.** One row is one loan application with the outcome attached. There is no applicant id and no date, so I cannot split the data by time and cannot tell whether two similar rows are the same person.
#
# **Note 2.** Twelve columns: 4 about the person (age, income, home, employment length), 3 about the loan (intent, amount, interest rate), the lender's grade, the amount as a share of income, whether the person has a default on their credit file, and how long their credit history is.
#
# **Note 3.** The lender's grade and the interest rate are decided **before** the outcome is known, so they are fair to use in a model. But they already carry the lender's own opinion of the applicant. Notebook 02 tests how much of the model's skill is just that opinion handed back.

# %% [markdown]
# ## 2. A data dictionary I can check
# **Why:** writing down what each column means (with the numbers next to it) catches columns I misread.

# %%
dic = pd.DataFrame({
    "meaning": ["applicant age in years", "yearly income", "RENT / MORTGAGE / OWN / OTHER", "years in current job", "why the loan is wanted", "lender letter grade A to G",
                "loan amount", "interest rate in % per year", "1 = defaulted, 0 = repaid", "loan amount / income", "default on credit file Y/N", "years of credit history"],
}, index=list(RENAME.values()))
num = raw.select_dtypes("number")
dic["distinct values"] = raw.nunique()
dic["missing"] = raw.isna().sum()
dic["min"] = num.min().reindex(dic.index); dic["median"] = num.median().reindex(dic.index); dic["max"] = num.max().reindex(dic.index)
dic

# %% [markdown]
# ## 3. Empty cells
# **Why:** missing values are never random until shown to be. Two columns have gaps (interest rate and employment length). Whether a gap means something is tested in notebook 01.

# %%
miss = raw.isna().mean().mul(100).sort_values()
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(miss.index, miss.values, color=["#c0504d" if v > 0 else "#9aa5ad" for v in miss.values])
for i, v in enumerate(miss.values): ax.text(v + .15, i, f"{v:.1f}%", va="center", fontsize=8)
ax.set_xlabel("share of rows with an empty cell (%)"); ax.set_title("Empty cells per column")
top = miss.index[-1]
rep.fig(fig, "missing_cells", f"Only {int((miss > 0).sum())} columns have empty cells. The worst is {top} with {miss.iloc[-1]:.1f}% of rows empty ({int(raw[top].isna().sum())} rows); the other is {miss.index[-2]} at {miss.iloc[-2]:.1f}%.", SEC)

# %% [markdown]
# ## 4. How many default?
# **Why:** if only 1 in 100 defaulted, accuracy would be useless (always say "repays" and score 99%). The share of defaults decides which scores make sense.

# %%
cnt = raw.y.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(["repaid (0)", "defaulted (1)"], cnt.values, color=["#5c7c8a", "#c0504d"], width=.55)
for i, v in enumerate(cnt.values): ax.text(i, v, f"{v:,}\n{v / len(raw) * 100:.1f}%", ha="center", va="bottom", fontsize=9)
ax.set_ylim(0, cnt.max() * 1.18); ax.set_ylabel("loans"); ax.set_title("The outcome")
base = raw.y.mean()
rep.fig(fig, "outcome_balance", f"{base * 100:.1f}% of the {len(raw):,} loans defaulted, so a model that always says 'repays' would already be {(1 - base) * 100:.1f}% accurate. Accuracy cannot tell a good model from that lazy one, which is why this study scores ranking and money.", SEC)
rep.result("accuracy of always saying 'repays' %", round((1 - base) * 100, 2))

# %% [markdown]
# ## 5. Every numeric column on one page
# **Why:** extreme values show up as long thin tails. I mark the 99.9th percentile and the maximum so odd rows are easy to spot.

# %%
cols = ["age", "income", "emp", "amnt", "rate", "pct", "hist"]
fig, axs = plt.subplots(2, 4, figsize=(13, 5.6)); axs = axs.ravel()
for ax, c in zip(axs, cols):
    s = raw[c].dropna(); ax.hist(s, bins=60, color="#5c7c8a")
    ax.axvline(s.quantile(.999), color="#c0504d", ls="--", lw=1); ax.set_title(f"{c}  (max {s.max():,.4g})", fontsize=9)
    ax.set_yscale("log"); ax.set_ylabel("rows (log)" if c in ("age", "rate") else "")
axs[-1].axis("off"); axs[-1].text(0, .5, "dashed red line =\n99.9th percentile\nvertical axis is log", fontsize=9)
fig.suptitle("Distribution of every numeric column", y=1.0)
worst = max(cols, key=lambda c: raw[c].max() / raw[c].median())
rep.fig(fig, "all_distributions", f"Most columns are bunched at small values with a few extreme rows. The most stretched is {worst}: its maximum ({raw[worst].max():,.6g}) is {raw[worst].max() / raw[worst].median():,.0f} times its median ({raw[worst].median():,.6g}).", SEC)

# %% [markdown]
# ## 6. The impossible rows
# **Why:** an age of 144 or 123 years at one job cannot be true. Before choosing a rule I count how many rows are affected, because a rule that removes 5 rows is different from one that removes 500.

# %%
bad_age, bad_emp = raw[raw.age > 100], raw[raw.emp > 60]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].scatter(raw.age, raw.income, s=4, alpha=.3, color="#5c7c8a"); axs[0].scatter(bad_age.age, bad_age.income, s=40, color="#c0504d", label=f"age over 100 ({len(bad_age)} rows)")
axs[0].set_yscale("log"); axs[0].set_xlabel("age"); axs[0].set_ylabel("income (log)"); axs[0].legend(); axs[0].set_title("Age against income")
axs[1].scatter(raw.age, raw.emp, s=4, alpha=.3, color="#5c7c8a"); axs[1].scatter(bad_emp.age, bad_emp.emp, s=40, color="#c0504d", label=f"job length over 60 years ({len(bad_emp)} rows)")
axs[1].plot([0, 100], [0, 100], color="#888", lw=1, ls=":"); axs[1].set_xlabel("age"); axs[1].set_ylabel("years in current job"); axs[1].legend(); axs[1].set_title("Job length against age")
over_age = int((raw.emp > raw.age).sum())
rep.fig(fig, "impossible_rows", f"{len(bad_age)} rows have an age above 100 (largest {raw.age.max()}) and {len(bad_emp)} rows claim more than 60 years in a job (largest {raw.emp.max():.0f}). In total {over_age} rows have a job longer than the person has been alive. All of these are tiny against {len(raw):,} rows, so removing them is cheap.", SEC)
rep.result("rows with age over 100", len(bad_age)); rep.result("rows with job length over 60 years", len(bad_emp))

# %% [markdown]
# **Note 4.** I will drop the age and job-length rows listed above in notebook 01, with the count logged. They are too few to matter for the models and too wrong to keep.

# %% [markdown]
# ## 7. Does `loan percent income` agree with amount and income?
# **Why:** the column is meant to be amount / income. If it does not match, one of the three columns is broken, and I should know which model inputs are duplicates of each other.

# %%
calc = raw.amnt / raw.income
diff = (raw.pct - calc).abs()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].scatter(calc.clip(upper=1), raw.pct, s=4, alpha=.3, color="#5c7c8a"); axs[0].plot([0, 1], [0, 1], color="#c0504d", lw=1)
axs[0].set_xlabel("amount / income, worked out by me (cut at 1)"); axs[0].set_ylabel("loan_percent_income as given"); axs[0].set_title("Given against worked out")
axs[1].hist(diff.clip(upper=.02), bins=60, color="#5c7c8a"); axs[1].set_xlabel("gap between the two (cut at 0.02)"); axs[1].set_ylabel("rows"); axs[1].set_title("Size of the gap")
share = (diff <= .005).mean() * 100
rep.fig(fig, "pct_consistency", f"For {share:.1f}% of rows the given 'loan percent income' is within 0.005 of amount / income (median gap {diff.median():.4f}). It is the same information rounded to two decimals, so it adds no new knowledge beyond amount and income.", SEC)
rep.result("loan percent income matches amount/income (% of rows)", round(share, 1))

# %% [markdown]
# ## 8. Duplicate rows
# **Why:** exact copies split across training and testing would let a model memorise answers. With only 12 columns, two real people could share every value, so I check how plausible that is.

# %%
dup = raw.duplicated(keep=False); n_dup = int(raw.duplicated().sum())
g = raw[dup].groupby(list(raw.columns)).size()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
axs[0].bar(["rows that repeat an earlier row", "all other rows"], [n_dup, len(raw) - n_dup], color=["#c0504d", "#5c7c8a"]); axs[0].set_yscale("log"); axs[0].set_ylabel("rows (log)"); axs[0].set_title("Exact copies")
axs[1].hist(g.values, bins=range(2, int(g.max()) + 2), color="#5c7c8a", align="left"); axs[1].set_xlabel("copies of the same row"); axs[1].set_ylabel("distinct rows"); axs[1].set_title("How many copies each repeated row has")
rep.fig(fig, "duplicates", f"{n_dup} rows ({n_dup / len(raw) * 100:.2f}%) repeat an earlier row exactly; the busiest row appears {int(g.max())} times. Real people could coincide on all 12 values, but the risk of a copy landing in both training and test is worse, so notebook 01 drops them.", SEC)
rep.result("exact duplicate rows", n_dup)

# %% [markdown]
# ## 9. The look-alike file (`synthetic.csv`)
# **Why:** 58,645 more rows sounds like free training data. But they were made by a model, so I check three things: do the columns match, do the values look alike, and do any rows copy the real file?

# %%
syn = pd.read_csv(DATA / "synthetic.csv").rename(columns=RENAME).drop(columns="id")
if SMOKE: syn = syn.sample(5000, random_state=1)
same_cols = list(syn.columns) == list(raw.columns) or set(syn.columns) == set(raw.columns)
print("same columns:", same_cols, "| rows", len(syn), "| default rate", round(syn.y.mean() * 100, 2), "% against", round(raw.y.mean() * 100, 2), "% in the real file")
key = ["age", "income", "amnt", "emp", "hist", "rate", "y"]
real_keys = set(map(tuple, raw[key].round(3).itertuples(index=False)))
overlap = int(sum(tuple(r) in real_keys for r in syn[key].round(3).itertuples(index=False)))
print(f"{overlap} of {len(syn)} look-alike rows have a copy in the real file on {len(key)} key columns")

# %%
fig, axs = plt.subplots(2, 3, figsize=(13, 6))
for ax, c in zip(axs.ravel(), ["age", "income", "amnt", "rate", "pct", "hist"]):
    hi = raw[c].quantile(.995); bins = np.linspace(raw[c].min(), hi, 40)
    ax.hist(raw[c].dropna().clip(upper=hi), bins=bins, density=True, alpha=.55, label="real", color="#5c7c8a")
    ax.hist(syn[c].dropna().clip(upper=hi), bins=bins, density=True, alpha=.55, label="look-alike", color="#f58518"); ax.set_title(c)
axs[0, 0].legend(); fig.suptitle("Real file against the look-alike file (cut at the 99.5th percentile)")
dr = (syn.y.mean() * 100, raw.y.mean() * 100)
rep.fig(fig, "synthetic_vs_real", f"The look-alike file has the same 12 columns but defaults {dr[0]:.1f}% of the time against {dr[1]:.1f}% in the real file, and {overlap} of its {len(syn):,} rows ({overlap / len(syn) * 100:.2f}%) match a real row on seven key columns. Close shapes, a different default rate.", SEC)
rep.result("look-alike default rate %", round(dr[0], 2)); rep.result("look-alike rows matching a real row", overlap)

# %% [markdown]
# **Note 5.** The look-alike file works as a stress test (does a model trained on it work on real people?) and says nothing reliable about real borrowers on its own. Notebook 02 does that test.

# %% [markdown]
# ## 10. What the old notebook did
# **Why:** a case study should say what it improves. The earlier `Loan_Approval_System.ipynb` fits a random forest on the look-alike training file and reports accuracy. Here is how that number looks next to the lazy "always repays" baseline.

# %%
syn_base = 1 - syn.y.mean()
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
Xs = pd.get_dummies(syn.drop(columns="y")).fillna(0); Xtr, Xva, ytr, yva = train_test_split(Xs, syn.y, test_size=.2, random_state=42)
rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1, max_depth=None if not SMOKE else 8).fit(Xtr.iloc[:20000] if not SMOKE else Xtr, ytr.iloc[:20000] if not SMOKE else ytr)
acc, auc0 = accuracy_score(yva, rf.predict(Xva)), roc_auc_score(yva, rf.predict_proba(Xva)[:, 1])
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.bar(["always says\n'repays'", "old-style random\nforest (accuracy)"], [syn_base * 100, acc * 100], color=["#9aa5ad", "#5c7c8a"], width=.5)
for i, v in enumerate([syn_base * 100, acc * 100]): ax.text(i, v + .3, f"{v:.1f}%", ha="center")
ax.set_ylim(75, 100); ax.set_ylabel("accuracy on held-out look-alike rows (%)"); ax.set_title("What accuracy alone hides")
rep.fig(fig, "old_notebook_accuracy", f"On look-alike rows a plain random forest reaches {acc * 100:.1f}% accuracy while saying 'repays' every time already gets {syn_base * 100:.1f}%. The forest's ranking skill (AUC {auc0:.3f}) is a better yardstick, and money and calibration say even more. Those are the next notebooks.", SEC)
rep.result("old-style random forest accuracy % (look-alike rows)", round(acc * 100, 2)); rep.result("old-style random forest AUC (look-alike rows)", round(auc0, 4))

# %% [markdown]
# ## What I take into notebook 01
# * One row = one loan application with its outcome; no ids, no dates, so a random split is the only option and duplicates must go.
# * A few impossible rows to drop (age over 100, job over 60 years) and the exact copies.
# * Two columns have gaps (interest rate and employment length); I will test whether the gaps mean something.
# * The grade and the interest rate carry the lender's own opinion; test how much they matter.
# * The look-alike file is a stress test only.
