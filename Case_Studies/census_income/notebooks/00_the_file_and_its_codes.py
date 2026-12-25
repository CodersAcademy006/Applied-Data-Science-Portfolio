# %% [markdown]
# # Census-Income (KDD), part 0: the file and its codes
#
# **The question.** In the 1994 and 1995 US Current Population Surveys, about 300,000 people answered questions about work, family and money. Can we tell from their answers who earned more than 50,000 dollars in a year, and is the answer equally fair to women and men, to different races and to different ages?
#
# **The twist of this data set.** Each row is one person, but the people were not sampled evenly. Every row carries an **instance weight**: the number of people in the whole US population that this one person stands for. The file's own documentation says: "to do real analysis and derive conclusions, this field must be used". So this study keeps asking one extra question at every step: does the answer change when each person counts as the many people the weight says they stand for, against counting each row once?
#
# **How this study is organised**
# * Part 0 (this file): read real rows and learn what the codes mean.
# * Part 1: who the data describes, what the weights do, duplicated people, and a set of guesses written before testing.
# * Part 2: a ladder from one rule up to boosted trees, five ways to encode columns with many answers, and what happens when the sex and race columns are removed.
# * Part 3: the official test file as a one-time exam, then error rates by sex, race and age, calibration and explanations.
#
# **Words used here**
# * **Instance weight**: how many people this row stands for in the US population.
# * **Not in universe**: the survey did not ask this person this question (for example, a child is not asked about their job). It is an answer code with its own meaning, so it stays as a category.
# * **`?`**: the answer is unknown. This is the only code treated as missing.
# * **Top code**: a cap that hides large values. Everything above the cap is reported as the cap.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from data import SMOKE, load_raw, audit, AGE_BINS, AGE_LABELS
from nbutil import paths, say, CFG
pd.set_option("display.width", 170, "display.max_columns", 50, "display.max_colwidth", 30)
proj, OUT, CACHE = paths(HERE)
rep = Report(OUT)
print("smoke sample (20k rows)" if SMOKE else "full data")
train, test = load_raw("train"), load_raw("test")
print(train.shape, test.shape)
train.head(6)

# %% [markdown]
# ## 1. A first look at real rows
# **Why:** shape, column types and a few random people show what one row means and whether anything looks odd before any chart is drawn.

# %%
train.sample(8, random_state=3).T

# %% [markdown]
# **Note 1.** One row is one person. There are 42 columns: 40 survey answers, the instance weight, and the income label (`- 50000` or `50000+`). The official file has no header row, so `get_data.py` names the columns from the documentation.
#
# **Note 2.** The file is already split by its authors into a **training file** and a **test file**. This study uses the training file for every decision and opens the test file only once, in part 3.

# %% [markdown]
# ## 2. What kinds of columns are there?
# Seven columns are numbers (age, hourly wage, capital gains, capital losses, dividends, number of employees, weeks worked). The rest are answer codes. **Why count the answers:** a column with 50 possible answers needs a different treatment from a column with 2, and part 2 compares five ways to handle the big ones.

# %%
text_cols = train.select_dtypes(exclude="number").columns.drop("label")
codes_as_text = ["industry_code", "occupation_code", "own_business", "veterans_benefits", "year"]
card = pd.concat([train[text_cols].nunique(), train[codes_as_text].nunique()]).sort_values()
card = card[~card.index.duplicated()].sort_values()
fig, ax = plt.subplots(figsize=(8.5, 8))
ax.barh(card.index, card.values, color=["#c0504d" if v >= 20 else "#5c7c8a" for v in card.values]); ax.axvline(20, ls="--", c="k", lw=1)
ax.set_xlabel("different answers in the training file"); ax.set_title("How many different answers each code column has")
n_big = int((card >= 20).sum())
rep.fig(fig, "answers_per_column", f"{n_big} of the {len(card)} code columns have 20 or more different answers (red), up to {int(card.max())} for {card.idxmax().replace('_', ' ')}. These big columns are where the way of encoding matters most (compared in part 2).", "0. The file and its codes")
rep.result("high-cardinality columns (20+ answers)", n_big)

# %% [markdown]
# ## 3. Three kinds of "nothing" in one table
# A cell can say `?` (unknown), `Not in universe` (question did not apply), or `0` (a number column with no money or no weeks). They mean different things. **Why separate them:** treating all three as "missing" would hide that a child has no job question, which is itself a strong sign.

# %%
rows = []
for c in train.columns.drop(["label", "weight"]):
    s = train[c]
    q = float((s == "?").mean()) if s.dtype == object or str(s.dtype).startswith("str") else 0.0
    nu = float((s == "Not in universe").mean()) if q is not None and (s.dtype == object or str(s.dtype).startswith("str")) else 0.0
    z = float((s == 0).mean()) if pd.api.types.is_numeric_dtype(s) else 0.0
    rows.append((c, q, nu, z))
cells = pd.DataFrame(rows, columns=["col", "unknown", "not_in_universe", "zero"]).set_index("col")
cells["real"] = 1 - cells.sum(axis=1)
show = cells[(cells.unknown + cells.not_in_universe + cells.zero) > 0.05].sort_values("real")
fig, ax = plt.subplots(figsize=(9, 0.32 * len(show) + 1.5))
left = np.zeros(len(show))
for col, colr, lab in [("unknown", "#c0504d", "'?' unknown"), ("not_in_universe", "#f0a03c", "Not in universe"), ("zero", "#9aa5b1", "zero"), ("real", "#4c78a8", "real answer")]:
    ax.barh(show.index, 100 * show[col], left=left, color=colr, label=lab); left += 100 * show[col].values
ax.set_xlabel("% of people"); ax.set_title("Columns where 'nothing' is common: what the cells really say"); ax.legend(loc="lower right", fontsize=8)
q_cols = cells.index[cells.unknown > 0.01].tolist()
rep.fig(fig, "kinds_of_nothing", f"Only {len(q_cols)} columns have more than 1% of '?' ({', '.join(c.replace('_', ' ') for c in q_cols)}); the biggest is {cells.unknown.idxmax().replace('_', ' ')} at {100*cells.unknown.max():.0f}%. 'Not in universe' is far more common than '?', for example {100*cells.not_in_universe.max():.0f}% in {cells.not_in_universe.idxmax().replace('_', ' ')}.", "0. The file and its codes")
rep.result("share of cells with ?", float((train[text_cols] == "?").mean().mean()))

# %% [markdown]
# **Note 3.** `?` sits mostly in the four migration columns (where the person lived a year ago) and in the three birth-country columns. `Not in universe` marks questions that did not apply, mostly for children and people outside the job market. Part 1 checks whether the `?` in the migration columns hides a pattern.

# %% [markdown]
# ## 4. Who is in the file: an age pyramid
# **Why:** the people the survey describes set the limits of every later conclusion.

# %%
by = train.assign(a=(train.age // 5) * 5).groupby(["a", "sex"]).size().unstack(fill_value=0)
fig, ax = plt.subplots(figsize=(8, 6.5))
ax.barh(by.index, -by["Male"], height=4.2, color="#4c78a8", label="Male"); ax.barh(by.index, by["Female"], height=4.2, color="#e07b91", label="Female")
ax.set_xlabel("people in the file"); ax.set_ylabel("age (5-year groups, lower edge)"); ax.set_title("Age pyramid of the training file")
ax.set_xticks(ax.get_xticks()); ax.set_xticklabels([f"{abs(int(x)):,}" for x in ax.get_xticks()]); ax.legend()
kids = (train.age < 15).mean(); kid_hi = (train.label[train.age < 15] == "50000+").mean(); fshare = (train.sex == "Female").mean()
rep.fig(fig, "age_pyramid", f"{100*kids:.0f}% of the file are children under 15, of whom {100*kid_hi:.2f}% earn above 50k, and {100*fshare:.1f}% of people are women. The oldest group is {int(train.age.max())} years, a cap (top code) that hides anyone older.", "0. The file and its codes")

# %% [markdown]
# ## 5. Numbers that pile up at a few values
# **Why:** a spike at one value is usually a rule of the survey (a cap, a default, "all year"), and models can misread it as real behaviour.

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
ax[0].hist(train.age, bins=np.arange(0, 92, 2), color="#5c7c8a"); ax[0].set_title("age"); ax[0].set_xlabel("years")
ax[1].hist(train.weeks_worked, bins=np.arange(0, 54, 1), color="#5c7c8a"); ax[1].set_title("weeks worked in the year"); ax[1].set_xlabel("weeks")
g = train.capital_gains[train.capital_gains > 0]
ax[2].hist(np.log10(g), bins=30, color="#5c7c8a"); ax[2].set_title("capital gains (people with any)"); ax[2].set_xlabel("log10 dollars")
for a in ax: a.set_ylabel("people")
w0, w52 = (train.weeks_worked == 0).mean(), (train.weeks_worked == 52).mean(); top = int((train.capital_gains == 99999).sum())
rep.fig(fig, "pile_ups", f"Weeks worked is two lumps: {100*w0:.0f}% worked 0 weeks and {100*w52:.0f}% worked all 52. Only {100*(train.capital_gains > 0).mean():.1f}% have any capital gain, and {top} people sit exactly at 99,999, the cap. {int((train.age == train.age.max()).sum())} people share the top age of {int(train.age.max())}.", "0. The file and its codes")
rep.result("capital gains at the 99999 cap", top)

# %% [markdown]
# **Note 4.** Weeks worked is nearly a yes/no (none or all year). Capital gains is zero for almost everyone and hits a hard cap of 99,999 for a few. Both facts shape the features in part 2: `full_year` (52 weeks) and `has_gain` (any gain above zero) are added next to the raw numbers.

# %% [markdown]
# ## 6. The label, and how much the weights move it
# Only about one person in sixteen earns above 50k, so a rule that says "nobody earns above 50k" is right most of the time. **Why this matters:** plain accuracy is useless here, and part 2 judges models with ranking scores (AUC) and with precision and recall instead.

# %%
rows = []
for name, d in (("train", train), ("test", test)):
    y = (d.label == "50000+").astype(int)
    rows.append({"file": name, "people": len(d), "share above 50k, one vote each": y.mean(), "share above 50k, weighted": np.average(y, weights=d.weight),
                 "population the weights add up to (millions)": d.weight.sum() / 1e6})
lab = pd.DataFrame(rows).set_index("file")
display(lab.style.format({"people": "{:,.0f}", "share above 50k, one vote each": "{:.2%}", "share above 50k, weighted": "{:.2%}", "population the weights add up to (millions)": "{:.1f}"}))
fig, ax = plt.subplots(figsize=(6.5, 4))
x = np.arange(2); wd = 0.35
ax.bar(x - wd/2, 100 * lab["share above 50k, one vote each"], wd, label="one vote per person", color="#5c7c8a")
ax.bar(x + wd/2, 100 * lab["share above 50k, weighted"], wd, label="weighted to the US population", color="#f0a03c")
ax.set_xticks(x); ax.set_xticklabels(lab.index); ax.set_ylabel("earn above 50k (%)"); ax.set_title("Share of high earners in the two official files"); ax.legend(frameon=False)
tr_u, tr_w = lab.loc["train"].iloc[1], lab.loc["train"].iloc[2]; te_u = lab.loc["test"].iloc[1]
rep.fig(fig, "label_balance", f"{100*tr_u:.1f}% of people in the training file earn above 50k, or {100*tr_w:.1f}% once weights are applied. The test file has {100*te_u:.1f}%, so the two official files differ by {100*abs(te_u-tr_u):.1f} points, and a model that says 'nobody' would be {100*(1-tr_u):.1f}% accurate and useless.", "0. The file and its codes")
rep.result("train share above 50k (unweighted)", float(tr_u)); rep.result("train share above 50k (weighted)", float(tr_w))
rep.result("audit of the raw training file", audit(train))
print(audit(train))

# %% [markdown]
# **Note 5.** The weighted and one-vote shares of high earners are close for the whole file, so the weights may matter more for group comparisons than for the overall rate. Part 1 checks that with sex, race and age.
#
# **What part 0 decided**
# * `?` becomes a real missing value; `Not in universe` stays as a category.
# * Add `full_year`, `has_gain`, `has_div`, `has_loss`, an ordered `edu_rank`.
# * Judge models with AUC and precision/recall, never plain accuracy.
# * Keep the weights out of the model inputs (the documentation says so) and use them for scoring and as an experiment in part 2.

# %%
print(f"figures so far: {rep.count()}")
