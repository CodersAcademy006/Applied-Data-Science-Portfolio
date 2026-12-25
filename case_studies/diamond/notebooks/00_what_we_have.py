# %% [markdown]
# # Diamonds, part 0: what do we already have?
#
# Before building anything new, I want to answer three simple questions:
# 1. What did the old version of this project actually do?
# 2. Are its claims true? (The README says the model is "98% accurate" with an error of about $550.)
# 3. What does the raw data look like when I just read it, row by row, before drawing any chart?
#
# **Why start here and not with a fancy model?** If I jump straight into modelling I'd be building on top of things I haven't checked. Reading first means that every later choice has a reason I can point to.
#
# I keep notes as I go (the cells that say **Note**). They are also saved in `NOTES.md` next to this notebook.

# %% [markdown]
# ### A few words I'll use (so nothing is a mystery)
# * **Error in dollars**: how far off the model's price guess is, in dollars. Smaller is better. I report it two ways: the *typical miss* (the average gap) and the *error* number the README used (called RMSE; it's like the average gap but it punishes very big misses more).
# * **Explained share**: how much of the ups and downs in price the model can account for. 0% means it's no better than guessing the same price every time, 100% means perfect. (Its technical name is R-squared; I'll mostly avoid the term.)
# * **Train and test**: I teach the model on most of the diamonds (train) and then quiz it on diamonds it has never seen (test). Quizzing it on the same diamonds it studied would be cheating.
# * **Baseline**: a very dumb guess (like "everything costs the median price") that any real model has to beat. If a fancy model can't beat it, the model is pointless.

# %%
import sys, pathlib, json, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd
from reportkit import Report, stage
pd.set_option("display.width", 160, "display.max_columns", 30)
rep = Report(PROJ)
print(sorted(p.name for p in PROJ.iterdir() if not p.name.startswith(".")))

# %% [markdown]
# ## A. What the old notebook did
# I read `Diamond_Price_Prediction.ipynb` cell by cell. Short version below.
#
# **Why do this:** I don't want to redo work that was already fine, and I want to spot choices I'd make differently.

# %%
nb = json.load(open(PROJ / "Diamond_Price_Prediction.ipynb"))
code = [c for c in nb["cells"] if c["cell_type"] == "code"]
saved = sum(1 for c in code if c.get("outputs"))
print(f"{len(code)} code cells, only {saved} of them have a saved result, {len(nb['cells']) - len(code)} text cells")
steps = ["drop the index column", "drop rows where x, y or z is 0", "drop 'outliers' (depth outside 45-75, table outside 40-80, x or y 30+, z 30+ or under 2)",
         "turn cut, color, clarity into numbers with LabelEncoder", "split 75% train / 25% test, random_state=7",
         "try 5 models, scored with 10-fold cross-validation", "report the test score of XGBoost"]
pd.Series(steps, name="what the old notebook did").to_frame()

# %% [markdown]
# **Note A1.** The old notebook is a decent first pass. It spotted the zero-size stones and cut some obvious outliers. But only 5 of its 25 code cells kept their output, so someone reading it on GitHub can't see a single result.
#
# **Note A2.** It used `LabelEncoder` to turn words like "Ideal" into numbers. That tool numbers things in **alphabetical order**, so `cut` became Fair=0, Good=1, Ideal=2, Premium=3, Very Good=4. Ideal is the best cut, yet it got the middle number. Some models read those numbers as a real scale, so they get a scrambled idea of "better cut". In the new version I'll number the grades in their true quality order.
#
# **Note A3.** It never looked for duplicate rows and only split the data once. If the same row appears in both train and test, the model gets quizzed on something it already saw and the score looks better than it should.
#
# **Note A4.** The README has a results table (for example "Random Forest: 98% explained, error about $550"). None of those numbers appear anywhere in the notebook's saved results, so right now they are claims. Let me check them.

# %% [markdown]
# ## B. Re-running the old approach, exactly as it was
# **Why:** if the README is right, I should get the same numbers with the same steps. If I don't, the README is wrong. Either way it's good to know before I build on it.
# Same cleaning, same alphabetical numbering, same 75/25 split, same models with default settings.

# %%
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from xgboost import XGBRegressor

old = pd.read_csv(PROJ / "data" / "diamonds.csv").drop(columns="Unnamed: 0")
for c in ["x", "y", "z"]: old = old[old[c] != 0]
old = old[(old.depth < 75) & (old.depth > 45) & (old.table < 80) & (old.table > 40) & (old.x < 30) & (old.y < 30) & (old.z < 30) & (old.z > 2)]
print("rows left after the old cleaning:", len(old))
enc = old.copy()
for c in ["cut", "color", "clarity"]: enc[c] = LabelEncoder().fit_transform(enc[c])
print("what the old numbering did to cut:", dict(zip(sorted(old.cut.unique()), range(5))))
X, y = enc.drop(columns="price"), enc.price
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.25, random_state=7)

# %%
old_models = {"Linear Regression": LinearRegression(), "Decision Tree": DecisionTreeRegressor(random_state=7),
              "Random Forest": RandomForestRegressor(n_jobs=4, random_state=7), "KNN": KNeighborsRegressor(),
              "XGBoost": XGBRegressor(n_jobs=4, random_state=7)}
rows = []
with stage("reproduce old models", 600):
    for n, m in old_models.items():
        p = Pipeline([("scale", StandardScaler()), ("m", m)]).fit(Xtr, ytr).predict(Xte)
        rows.append({"model": n, "explained share": r2_score(yte, p), "error ($)": mean_squared_error(yte, p) ** .5, "typical miss ($)": mean_absolute_error(yte, p)})
rerun = pd.DataFrame(rows).set_index("model").round(3)
readme = pd.DataFrame({"README explained share": [.91, .95, .98, .93, .98], "README error ($)": [1200, 900, 550, 1000, 560]}, index=rerun.index)
cmp_ = rerun.join(readme); cmp_

# %%
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); x = np.arange(len(cmp_))
ax[0].bar(x - .2, cmp_["README explained share"], .4, label="README says"); ax[0].bar(x + .2, cmp_["explained share"], .4, label="I got"); ax[0].set_xticks(x, cmp_.index, rotation=30); ax[0].set_ylim(.8, 1); ax[0].legend(); ax[0].set_title("share of price ups and downs explained")
ax[1].bar(x - .2, cmp_["README error ($)"], .4); ax[1].bar(x + .2, cmp_["error ($)"], .4); ax[1].set_xticks(x, cmp_.index, rotation=30); ax[1].set_title("error in dollars (lower is better)")
off = (cmp_["error ($)"] - cmp_["README error ($)"]).abs() / cmp_["README error ($)"]
ok = list(cmp_.index[off <= .05]); bad = list(cmp_.index[off > .05])
rep.fig(fig, "readme_vs_rerun", f"The README's numbers for {' and '.join(ok)} check out (my error is within 5% of theirs). For {', '.join(bad)} they don't, by up to ${(cmp_['error ($)'] - cmp_['README error ($)']).abs().max():,.0f}. Random Forest this time: {100*cmp_.loc['Random Forest','explained share']:.1f}% explained, error ${cmp_.loc['Random Forest','error ($)']:,.0f}.", "0. What we already had")
rep.result("old approach: Random Forest error ($)", float(cmp_.loc["Random Forest", "error ($)"]))
rep.result("old approach: Random Forest explained share", float(cmp_.loc["Random Forest", "explained share"]))

# %% [markdown]
# **Note B1.** Good news first: the headline claim holds up. Random Forest and XGBoost really do explain about 98% of the price differences with an error around $550, just like the README says. The README numbers are real.
#
# **Note B2.** The other three rows (linear, decision tree, KNN) don't match, off by up to a couple of hundred dollars. Those get replaced with measured values in the final report.
#
# **Note B3.** A good score from one split is a start. The table has duplicate rows, and it was split only once. So the real question for part 2 is: **how much of that 98% is still true once I remove duplicates and test on several different splits?**

# %% [markdown]
# ## C. Looking at the data with my own eyes
# **Why before any chart:** charts summarise, and summaries hide odd rows. Reading raw rows is how you notice typos and strange values that a plot will smooth over.
#
# What the columns mean, as I understand them:
# * `carat`: weight (1 carat = 0.2 grams)
# * `cut`: how well the stone was shaped: Fair, Good, Very Good, Premium, Ideal (best)
# * `color`: from J (slightly yellow) up to D (colourless, best)
# * `clarity`: tiny flaws inside: I1 (worst), SI2, SI1, VS2, VS1, VVS2, VVS1, IF (flawless, best)
# * `depth`: height divided by average width, as a percent
# * `table`: width of the flat top as a percent of the widest part
# * `price`: in US dollars (this is what we want to predict)
# * `x`, `y`, `z`: length, width, height in millimetres

# %%
raw = pd.read_csv(PROJ / "data" / "diamonds.csv", index_col=0)
raw.sample(20, random_state=3)

# %% [markdown]
# **Note C1.** Twenty random rows. Most stones are small (0.3 to 1 carat), most have a good cut, and prices run from a few hundred to a few thousand dollars. Nothing strange yet. One thing I noticed: `depth` looks like it should be calculable from x, y and z, which gives me a way to check the table against itself later.

# %%
print("the 8 cheapest"); display(raw.sort_values("price").head(8))
print("the 8 most expensive"); display(raw.sort_values("price").tail(8))

# %% [markdown]
# **Note C2.** The cheapest stones are $326 and $327, tiny (0.2 to 0.3 carat). The most expensive one is $18,823 and the next several are just under it. Real markets don't stop at a neat number, so my guess is that the table only includes stones up to a price limit. That means I should be careful about saying anything about stones above about $19,000.

# %%
print("the 8 heaviest"); display(raw.sort_values("carat").tail(8))
print("the 5 widest (column y)"); display(raw.sort_values("y").tail(5))

# %% [markdown]
# **Note C3.** Here is the first thing I don't believe: a stone with y = 58.9 mm and another with y = 31.8 mm. A 2 carat diamond is only about 8 mm wide. Both look like typos (probably a decimal point in the wrong place: 5.89 and 3.18). The old notebook removed these too, which is good.

# %%
print("rows where a size is exactly zero"); display(raw[(raw[["x", "y", "z"]] == 0).any(axis=1)].head(10))
print("how many in total:", int((raw[["x", "y", "z"]] == 0).any(axis=1).sum()))

# %% [markdown]
# **Note C4.** A size of zero, while the carat and price look completely normal (some cost over $3,000, one $12,631). A diamond can't be zero millimetres tall. So someone wrote "0" where the value was unknown. **That is missing data wearing a disguise**, and the usual "count the empty cells" check would report nothing wrong.

# %%
print("rows that are an exact copy of another row:", int(raw.duplicated().sum()))
raw[raw.duplicated(keep=False)].sort_values(["carat", "price"]).head(8)

# %% [markdown]
# **Note C5.** 146 rows are copies of another row, matching in all ten columns including the sizes to two decimals. Two different stones matching on everything is possible for popular small stones, but unlikely this often. I'll treat them as copies and drop them. I can't prove they're copies, so this is a judgement call, and I'm writing that down.

# %%
for c in ["cut", "color", "clarity"]:
    print(raw[c].value_counts().to_frame().T.to_string(), "\n")
print("the most common carat values:"); print(raw.carat.value_counts().head(10).to_frame().T.to_string())

# %% [markdown]
# **Note C6.** The weights are odd. 0.30, 0.31, 1.01, 0.70 and 1.00 each show up thousands of times. If stones came in smooth random weights you wouldn't see that. People cut stones to round numbers. That's a pattern I want to check against price in part 1.

# %% [markdown]
# ## D. What I'm taking into part 1, and why
# 1. The README's Random Forest and XGBoost numbers hold (B1). The open question is how much of it survives without duplicates and with several test splits (B3). *Why it matters: a number that falls apart under a fairer test is a liability in front of a recruiter.*
# 2. Number the grades in their true quality order (A2). *Why: so "better cut" means a bigger number.*
# 3. Zeros are hidden missing values, two sizes are typos, duplicates are probably copies (C3 to C5). *Why: bad rows teach the model wrong things.*
# 4. Prices stop at $18,823 (C2). *Why: the model has never seen anything above that, so I won't trust it there.*
# 5. Weights cluster on round numbers (C6). *Why: it may change the price in a way a smooth model would miss.*
#
# Next: `01_audit_and_eda.ipynb` tests each of these properly.

# %%
rep.result("old notebook code cells with a saved result", f"{saved} of {len(code)}")
print("figures so far:", rep.count())
