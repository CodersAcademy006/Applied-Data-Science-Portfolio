# %% [markdown]
# # Diamonds, part 2: building the model, one decision at a time
#
# Part 1 told me what the data looks like. Now I build a price predictor. The rule for this notebook: **every choice gets tested**, and I write down why I picked each one.
#
# **Numbers I report** (no jargon):
# * **Typical miss ($)**: the average gap between the model's price guess and the real price.
# * **Typical miss (%)**: the same gap as a percent of the real price. This is the one to watch, because $200 off a $500 stone is a lot and $200 off a $10,000 stone is nothing.
# * **Explained (%)**: how much of the ups and downs in price the model accounts for. 0% = no better than a constant guess, 100% = perfect.
#
# **How I score fairly.** I set aside 20% of the diamonds as a **final exam** that nobody touches until part 3. Everything in this notebook uses only the other 80%, and inside that 80% I use **5-fold cross-validation**: split it into 5 slices, train on 4, quiz on the 5th, repeat so each slice gets a turn. *Why:* one lucky or unlucky split can make a model look better or worse than it is. Five quizzes show the typical score and how much it wobbles.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import lightgbm as lgb
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.preprocessing import LabelEncoder
from reportkit import Report, stage
from data import load_raw, clean, CUT
from features import add_features, BASE, ORD, ENG
from models import zoo, cv_table, split, scores, logt, SEED

rep = Report(PROJ)
raw = load_raw(); df, _ = clean(raw); f = add_features(df)
train, test = split(f)
train = train.reset_index(drop=True)
ytr = train.price
print("train rows:", len(train), "| final-exam rows (locked):", len(test))
GROUPS = {"weight": ["carat"], "grades (cut, colour, clarity)": ORD, "sizes x, y, z": ["x", "y", "z"], "depth and table": ["depth", "table"],
          "engineered (log weight, volume, ratios)": ["log_carat", "volume", "xy_ratio", "depth_gap"], "round-weight flags": ["just_below_round", "at_round"]}
ALL = [c for g in GROUPS.values() for c in g]

# %% [markdown]
# ## 1. The dumb guesses first (baselines)
# **Why:** a model only means something compared with a simple alternative. If a fancy model can't beat "just say the median price", the fancy model is pointless. And a model that only uses weight tells me how much the other columns add.

# %%
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
base_models = {"Guess the median price": (DummyRegressor(strategy="median"), ["carat"]),
               "Straight line on weight only": (LinearRegression(), ["carat"]),
               "Straight line on log weight and log price": (logt(LinearRegression()), ["log_carat"])}
bt = {}
with stage("baselines", 300):
    for n, (m, cols) in base_models.items(): bt[n] = cv_table(m, train[cols], ytr)
bsum = pd.DataFrame({n: t.mean() for n, t in bt.items()}).T[["miss_usd", "miss_pct", "explained_pct"]].round(1); bsum

# %%
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
for a_, (col, ttl) in zip(ax, [("miss_usd", "typical miss ($)"), ("miss_pct", "typical miss (%)"), ("explained_pct", "explained (%)")]):
    a_.barh(bsum.index[::-1], bsum[col].values[::-1], color=["C2", "C1", "C0"]); a_.set_title(ttl)
    for i, v in enumerate(bsum[col].values[::-1]): a_.text(v, i, f" {v:.0f}", va="center", fontsize=8)
for a_ in ax[1:]: a_.set_yticklabels([])
rep.fig(fig, "baselines", f"Guessing the median misses by ${bsum.iloc[0,0]:,.0f} on average. A line on weight alone already cuts that to ${bsum.iloc[1,0]:,.0f}, and working in percent steps (log) gives a typical miss of {bsum.iloc[2,1]:.0f}% and explains {bsum.iloc[2,2]:.0f}% of price differences. Any real model has to beat these.", "5. Baselines")
rep.result("baseline: weight-only log line, typical miss (%)", float(bsum.iloc[2, 1]))

# %% [markdown]
# **What this shows.** The plain-dollar line is better than guessing but still misses by hundreds of dollars. The log version is much better in percent terms. That already confirms the part 1 finding (price works in percent steps) with an actual model.

# %% [markdown]
# ## 2. How much of the old "98%" was real?
# **Why:** in part 0 the old approach scored about 98% explained. I flagged three things that might flatter that score: copies of the same row in both train and quiz, alphabetical numbering of grades, and training on dollars. I fix them **one at a time** and watch the score, so I can see which choices actually matter.
# For this side-experiment I use a Random Forest (the old best model) with 100 trees. It is a measuring stick and does not pick my final model. Every step uses about the same number of rows (about 43,000) so the steps can be compared with each other.

# %%
rf = RandomForestRegressor(100, n_jobs=4, random_state=SEED)
def oldclean(r):
    r = r.copy()
    for c in ["x", "y", "z"]: r = r[r[c] != 0]
    return r[(r.depth < 75) & (r.depth > 45) & (r.table < 80) & (r.table > 40) & (r.x < 30) & (r.y < 30) & (r.z < 30) & (r.z > 2)]
def alpha_enc(d):
    d = d.copy()
    for c in ["cut", "color", "clarity"]: d[c] = LabelEncoder().fit_transform(d[c].astype(str))
    return d
raw_str = raw.copy()
for c in ["cut", "color", "clarity"]: raw_str[c] = raw_str[c].astype(str)
o0 = oldclean(raw_str).sample(frac=len(train) / len(oldclean(raw_str)), random_state=SEED).reset_index(drop=True)   # same row count as my training set, so steps compare fairly
o1 = o0.drop_duplicates().reset_index(drop=True)
print("rows per step: old way", len(o0), "| no duplicates", len(o1), "| my cleaning", len(train))
steps = {}
def run(name, X, y, model=rf):
    steps[name] = cv_table(model, X, y).mean()
with stage("ladder", 1200):
    run("0. The old way (copies kept, alphabetical grades, dollars)", alpha_enc(o0).drop(columns="price"), o0.price)
    run("1. Remove duplicate rows", alpha_enc(o1).drop(columns="price"), o1.price)
    run("2. My fuller cleaning", train[BASE + ["cut_n", "color_n", "clarity_n"]].assign(**{c: LabelEncoder().fit_transform(train[c].astype(str)) for c in ["cut", "color", "clarity"]}).drop(columns=["cut_n", "color_n", "clarity_n"]), ytr)
    run("3. Grades in true order", train[BASE + ORD], ytr)
    run("4. Add engineered and round-weight features", train[ALL], ytr)
    run("5. Predict log price", train[ALL], ytr, logt(rf))
lad = pd.DataFrame(steps).T[["miss_usd", "miss_pct", "explained_pct"]].round(2); lad

# %%
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2)); lbl = [s_.split(".")[0] + "." for s_ in lad.index]
ax[0].bar(lbl, lad.miss_usd, color="C0"); ax[0].set_title("typical miss in dollars, after each change"); [ax[0].text(i, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=8) for i, v in enumerate(lad.miss_usd)]
ax[1].bar(lbl, lad.miss_pct, color="C1"); ax[1].set_title("typical miss in percent, after each change"); [ax[1].text(i, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8) for i, v in enumerate(lad.miss_pct)]
ax[0].set_xlabel("step (see table above)"); ax[1].set_xlabel("step (see table above)")
rep.fig(fig, "improvement_ladder", f"Fixing things one at a time: the typical miss goes from ${lad.miss_usd.iloc[0]:,.0f} ({lad.miss_pct.iloc[0]:.1f}%) in the old setup to ${lad.miss_usd.iloc[-1]:,.0f} ({lad.miss_pct.iloc[-1]:.1f}%) at the end. The biggest drop in percent terms comes at step {int(lad.miss_pct.diff().idxmin()[0])}; the biggest drop in dollars at step {int(lad.miss_usd.diff().idxmin()[0])}.", "6. What the old score hid")

# %% [markdown]
# **How I read this.** Look at the table and the two charts together. The old setup was already strong, so each fix moves the score a small amount. The point of the exercise is to see which choices matter and which don't. I keep the fixes that are cheap and make the data more honest (no duplicates, grades in true order, log price), and I report both the dollar miss and the percent miss so the numbers can be checked from either angle.

# %% [markdown]
# ## 3. Did the copies really leak?
# **Why:** I said copies could inflate the old score. Let me measure it directly, using the old split (75/25, random_state=7). For each quiz row, does an exact copy of it sit in the practice set? And is the model better on those rows?

# %%
from sklearn.model_selection import train_test_split
oe = alpha_enc(o0); Xo, yo = oe.drop(columns="price"), oe.price
Xa, Xb, ya, yb = train_test_split(Xo, yo, test_size=.25, random_state=7)
mdl = RandomForestRegressor(100, n_jobs=4, random_state=SEED).fit(Xa, ya); pb = mdl.predict(Xb)
key = lambda d: d.round(3).astype(str).agg("|".join, axis=1)
has_copy = key(Xb).isin(set(key(Xa)))
err = np.abs(pb - yb); pct = np.abs(pb - yb) / yb * 100
leak = pd.DataFrame({"quiz rows": [int(has_copy.sum()), int((~has_copy).sum())], "typical miss ($)": [err[has_copy].mean(), err[~has_copy].mean()],
                     "typical miss (%)": [pct[has_copy].median(), pct[~has_copy].median()]}, index=["has an exact copy in practice set", "no copy"]).round(2); leak

# %%
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].bar(["has a copy", "no copy"], leak["typical miss ($)"], color=["C3", "C2"]); ax[0].set_title("typical miss ($)")
ax[1].bar(["has a copy", "no copy"], leak["typical miss (%)"], color=["C3", "C2"]); ax[1].set_title("typical miss (%)")
rep.fig(fig, "duplicate_leak", f"{int(has_copy.sum())} of the {len(Xb):,} quiz rows ({100*has_copy.mean():.1f}%) had an exact copy in the practice set, and the model's typical miss on those was ${err[has_copy].mean():,.0f} against ${err[~has_copy].mean():,.0f} on rows without a copy. Copies do make the score look better, but because they're only {100*has_copy.mean():.1f}% of rows the effect on the overall score is small.", "6. What the old score hid")

# %% [markdown]
# **What I make of it.** Copies are easy to predict (the model has literally seen the answer), but they are a tiny slice, so the leak is real and small. Removing them is still the right call: it costs nothing and makes the score honest.

# %% [markdown]
# ## 4. Which model? A fair race
# **Why these models:** a straight line (the simple reference), and three families of "tree" models: Random Forest (many independent decision trees averaged), HistGradBoost and LightGBM (trees built one after another, each fixing the last one's mistakes). Trees can learn "the cut premium differs by size" without me spelling it out, which part 1 suggested matters.
# Everyone gets the same features, the same 5 slices, and (except the first) predicts log price.

# %%
Z = zoo(); Z.pop("Guess the median price")
res, folds = {}, {}
with stage("model race", 1500):
    for n, m in Z.items():
        t = cv_table(m, train[ALL], ytr); folds[n] = t; res[n] = t.mean()
race = pd.DataFrame(res).T[["miss_usd", "miss_pct", "explained_pct"]].round(2)
std = pd.DataFrame({n: t.std() for n, t in folds.items()}).T[["miss_usd", "miss_pct"]].round(2).add_suffix(" (+/- spread)")
race.join(std)

# %%
order = race.sort_values("miss_pct").index
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
ax[0].barh(order[::-1], race.loc[order, "miss_pct"][::-1], xerr=[folds[n].miss_pct.std() for n in order[::-1]], color="C1", capsize=3); ax[0].set_title("typical miss (%), lower is better")
ax[1].barh(order[::-1], race.loc[order, "miss_usd"][::-1], xerr=[folds[n].miss_usd.std() for n in order[::-1]], color="C0", capsize=3); ax[1].set_title("typical miss ($), lower is better"); ax[1].set_yticklabels([])
rep.fig(fig, "model_race", f"{order[0]} wins with a typical miss of {race.loc[order[0],'miss_pct']:.1f}% (${race.loc[order[0],'miss_usd']:,.0f}); the straight line on dollars is worst at {race.loc['Straight line on dollars','miss_pct']:.1f}%. Bars show how much the score wobbled across the 5 quizzes.", "7. Choosing a model")

# %%
fig, ax = plt.subplots(figsize=(9, 4))
for i, n in enumerate(order):
    ax.scatter(folds[n].miss_pct, [i] * len(folds[n]), s=60, alpha=.7)
ax.set_yticks(range(len(order)), order); ax.set_xlabel("typical miss (%) in each of the 5 quizzes"); ax.set_title("each dot is one quiz: smaller spread = steadier model")
rep.fig(fig, "fold_spread", f"The top models are steady: {order[0]} ranges only from {folds[order[0]].miss_pct.min():.2f}% to {folds[order[0]].miss_pct.max():.2f}% across quizzes, so its score does not hinge on one lucky split.", "7. Choosing a model")

# %% [markdown]
# **Picking the winner, and a caution.** If the top two are within the wobble of each other, I shouldn't pretend one is better. I'll look at the gap in the figure, pick the one that's best on the main number (typical miss in percent), and tune it in section 7.

# %% [markdown]
# ## 5. Why log price? Testing that choice
# **Why:** in part 1 I argued for percent steps. Here is the same model trained both ways. I look at where the misses happen, by price band.

# %%
lg = lgb.LGBMRegressor(n_estimators=500, learning_rate=.05, num_leaves=63, subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=SEED, n_jobs=4, verbose=-1)
kf = KFold(5, shuffle=True, random_state=SEED)
with stage("log vs dollars", 600):
    p_d = cross_val_predict(clone(lg), train[ALL], ytr, cv=kf)
    p_l = cross_val_predict(logt(clone(lg)), train[ALL], ytr, cv=kf)
band = pd.qcut(ytr, 5, labels=["cheapest 20%", "20-40%", "40-60%", "60-80%", "priciest 20%"])
cmp2 = pd.DataFrame({"dollars: miss $": pd.Series(np.abs(p_d - ytr)).groupby(band, observed=True).mean(), "log: miss $": pd.Series(np.abs(p_l - ytr)).groupby(band, observed=True).mean(),
                     "dollars: miss %": (pd.Series(np.abs(p_d - ytr) / ytr * 100)).groupby(band, observed=True).median(), "log: miss %": (pd.Series(np.abs(p_l - ytr) / ytr * 100)).groupby(band, observed=True).median()}).round(2); cmp2

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); x = np.arange(5)
ax[0].bar(x - .2, cmp2["dollars: miss $"], .4, label="trained on dollars"); ax[0].bar(x + .2, cmp2["log: miss $"], .4, label="trained on log price"); ax[0].set_xticks(x, cmp2.index, rotation=20); ax[0].set_title("typical miss ($) by price band"); ax[0].legend()
ax[1].bar(x - .2, cmp2["dollars: miss %"], .4); ax[1].bar(x + .2, cmp2["log: miss %"], .4); ax[1].set_xticks(x, cmp2.index, rotation=20); ax[1].set_title("typical miss (%) by price band")
top_d, top_l = cmp2["dollars: miss $"].iloc[-1], cmp2["log: miss $"].iloc[-1]
rep.fig(fig, "log_vs_dollars", f"On the priciest 20% the two models are level in dollars (${top_d:,.0f} vs ${top_l:,.0f}). On the cheapest 20% training on log price misses by {cmp2['log: miss %'].iloc[0]:.1f}% against {cmp2['dollars: miss %'].iloc[0]:.1f}% for dollars, and it helps in the two cheapest bands in dollars too (${cmp2['log: miss $'].iloc[0]:,.0f} vs ${cmp2['dollars: miss $'].iloc[0]:,.0f} at the bottom).", "8. Testing my own choices")

# %% [markdown]
# **Verdict.** Training on log price is the better choice. It gives clearly smaller misses on cheap and mid-priced stones and costs nothing on the expensive ones. That matches what part 1 predicted from the growing spread of prices.

# %% [markdown]
# ## 6. Which columns actually help? (a fair-play test)
# **Why:** I want to know which columns earn their place. I add feature groups one at a time, and separately remove each group from the full set. If removing something changes nothing, it adds nothing.
# LightGBM, 300 trees, 5 quizzes each.

# %%
lg3 = logt(lgb.LGBMRegressor(n_estimators=300, learning_rate=.08, num_leaves=63, random_state=SEED, n_jobs=4, verbose=-1))
add, drop, cum = {}, {}, []
with stage("feature groups", 1200):
    for g, cols in GROUPS.items():
        cum += cols; add[g] = cv_table(lg3, train[cum], ytr).miss_pct.mean()
    full = cv_table(lg3, train[ALL], ytr).miss_pct.mean()
    for g, cols in GROUPS.items():
        keep = [c for c in ALL if c not in cols]; drop[g] = cv_table(lg3, train[keep], ytr).miss_pct.mean() if keep else np.nan
fig, ax = plt.subplots(1, 2, figsize=(14, 4.2))
ax[0].barh(list(add)[::-1], list(add.values())[::-1], color="C0"); ax[0].set_title("typical miss (%) as groups are ADDED\n(top to bottom: cumulative)"); ax[0].set_xlabel("typical miss (%)")
dd = pd.Series(drop) - full
ax[1].barh(dd.index[::-1], dd.values[::-1], color="C3"); ax[1].axvline(0, color="k", lw=.7); ax[1].set_title("how much WORSE the miss gets when a group\nis REMOVED (percentage points)"); ax[1].set_yticklabels([]); fig.tight_layout(w_pad=3)
rep.fig(fig, "feature_groups", f"Weight alone gives {list(add.values())[0]:.1f}% typical miss; adding the grades takes it to {list(add.values())[1]:.1f}%. Removing the grades from the full set hurts by {dd['grades (cut, colour, clarity)']:.1f} points, more than removing any other group; removing sizes, depth/table or the round-weight flags changes it by {dd['sizes x, y, z']:+.2f}, {dd['depth and table']:+.2f} and {dd['round-weight flags']:+.2f}.", "9. What the model uses")
rep.result("full feature set typical miss (%) in CV", float(full))

# %% [markdown]
# **What I make of it.** Weight does most of the work; grades add the next big chunk. Sizes, depth/table and the round-weight flags add very little *on top of weight*, because weight already contains most of that information (part 1: weight is basically volume). I'll keep the flags anyway, since they cost nothing and were motivated by something I saw in the data, but I won't claim they matter more than they do.

# %% [markdown]
# ## 7. Tuning: settings that the model can't learn itself
# **Why:** tree models have dials (how many leaves per tree, how fast they learn). The defaults are fine and a small search may find better ones. I try a small grid and keep it modest: 3 quizzes per cell, 600 trees, only the training 80%.

# %%
leaves, lrs = [15, 31, 63, 127], [.02, .05, .1]
grid = pd.DataFrame(index=leaves, columns=lrs, dtype=float)
with stage("tuning", 1500):
    for nl in leaves:
        for lr in lrs:
            m = logt(lgb.LGBMRegressor(n_estimators=600, learning_rate=lr, num_leaves=nl, subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=SEED, n_jobs=4, verbose=-1))
            grid.loc[nl, lr] = cv_table(m, train[ALL], ytr, k=3).miss_pct.mean()
best_nl, best_lr = [(i, c) for i in grid.index for c in grid.columns if grid.loc[i, c] == grid.values.min()][0]
fig, ax = plt.subplots(figsize=(6.5, 4)); sns.heatmap(grid.astype(float), annot=True, fmt=".2f", cmap="viridis_r", ax=ax, cbar_kws={"label": "typical miss (%)"})
ax.set_xlabel("learning rate (how big each correction step is)"); ax.set_ylabel("leaves per tree"); ax.set_title("tuning grid")
edge = " The best cell sits at the edge of the grid, so a wider search could find slightly better settings." if best_nl in (leaves[0], leaves[-1]) or best_lr in (lrs[0], lrs[-1]) else ""
rep.fig(fig, "tuning_grid", f"The best cell is {best_nl} leaves with learning rate {best_lr} ({grid.loc[best_nl,best_lr]:.2f}% typical miss). The worst cell is {grid.values.max():.2f}%, so tuning is worth about {grid.values.max()-grid.values.min():.2f} points: real but small.{edge}", "10. Tuning")
rep.result("tuned LightGBM: leaves", int(best_nl)); rep.result("tuned LightGBM: learning rate", float(best_lr))

# %% [markdown]
# **Reading the grid.** When the cells are close, the data matters more than the settings, which is reassuring. I use the best cell for the final model. I kept the search small on purpose: a bigger search on 43k rows would mostly find noise, and the spread between best and worst cell is the most it could gain.

# %% [markdown]
# ## 8. Would more data help?
# **Why:** if the score keeps improving with more training rows, the data is the bottleneck; if it flattens, the model or the columns are. That tells me where improvement would have to come from.

# %%
best = lambda: logt(lgb.LGBMRegressor(n_estimators=600, learning_rate=best_lr, num_leaves=int(best_nl), subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=SEED, n_jobs=4, verbose=-1))
fr = [.02, .05, .1, .2, .4, .7, 1.0]; lc = []
rng = np.random.RandomState(SEED)
with stage("learning curve", 900):
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(train):
        for fct in fr:
            sub = rng.choice(tr, max(int(len(tr) * fct), 30), replace=False)
            m = best().fit(train.iloc[sub][ALL], ytr.iloc[sub]); s_ = scores(ytr.iloc[te], m.predict(train.iloc[te][ALL])); lc.append({"frac": fct, "n": len(sub), **s_})
lc = pd.DataFrame(lc).groupby("frac").agg(n=("n", "mean"), pct=("miss_pct", "mean"), sd=("miss_pct", "std"))
fig, ax = plt.subplots(figsize=(7, 4)); ax.errorbar(lc.n, lc.pct, lc.sd, marker="o", capsize=3); ax.set_xscale("log"); ax.set_xlabel("training rows (log scale)"); ax.set_ylabel("typical miss (%)"); ax.set_title("more data, smaller miss?")
rep.fig(fig, "learning_curve", f"With {int(lc.n.iloc[0]):,} rows the typical miss is {lc.pct.iloc[0]:.1f}%; with {int(lc.n.iloc[-1]):,} it is {lc.pct.iloc[-1]:.2f}%. Going from {int(lc.n.iloc[-2]):,} to {int(lc.n.iloc[-1]):,} rows only changed it by {lc.pct.iloc[-2]-lc.pct.iloc[-1]:.2f} points, so the curve is flattening.", "11. Would more data help?")

# %% [markdown]
# **What I make of it.** The curve is flattening, so a lot more of the same data would help only a little. Gains would come from better information (more columns such as certificate details or sale date).

# %% [markdown]
# ## 9. The decision
# The model I carry into part 3 is **LightGBM trained on log price**, with the settings from the tuning grid and all feature groups. *Why this one:* it was best (or tied for best) on typical miss in percent, it is steady across quizzes, and trees handle the size-by-quality interactions I found in part 1 without me hard-coding them.
# What I'm **not** claiming: that it's the only good choice (Random Forest and HistGradBoost are close; see the model race).

# %%
rep.result("final model", "LightGBM on log price")
rep.result("CV typical miss (%) of final settings", float(grid.loc[best_nl, best_lr]))
print("figures so far:", rep.count())
