# %% [markdown]
# # Online Retail II, part 2: will this customer buy again in the next 90 days?
#
# **The question.** For every customer who has ordered before, on a given date, predict whether they will place at least one order in the following 90 days.
#
# **Who cares.** The shop can send one reminder or discount to the people most likely to drift away and skip the rest. A good ranking saves money. A bad one wastes it or annoys loyal buyers.
#
# **How the data is set up.** I pick a **cutoff date**. Everything that happened *before* it becomes the customer's features (how recently, how often, how much, ...). The 90 days *after* it gives the answer (bought again: yes or no). I repeat this on the 9th of every month from March 2010 to June 2011 (16 cutoffs) and stack the results. The final exam date, 9 Sep 2011, is **not used anywhere in this notebook**. Notebook 03 opens it once.
#
# **Why time-ordered checking.** Customers behave differently in different seasons, and a model is always used on the future. So every check below trains on earlier dates and tests on a later date. Mixing dates at random would let the model peek at the future.
#
# **Words used here**
# * **Baseline**: a dumb rule that any real model has to beat. Mine is "bought recently", meaning rank customers by how few days since their last order.
# * **AUC**: pick one customer who came back and one who did not, at random. AUC is the chance the model gives the returning one the higher score. 0.5 is a coin flip, 1.0 is perfect.
# * **Average precision**: how many real returners sit near the top of the list. It matters most when the shop can only contact a few people.
# * **Brier score**: the average squared gap between the predicted chance and what happened (0 or 1). Lower is better, and it checks that the *percentages* make sense as well as the order.
# * **Cross-validation (CV)**: testing on several held-out slices and averaging. Here the slices are time-ordered.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold
from reportkit import Report, stage
from data import load_clean, SMOKE
from features import stack, DEV_CUTOFFS, FEATS, HORIZON, EXAM_CUTOFF
from models import zoo, score, baselines, time_folds, cv_table, SEED
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report("/tmp/retail_smoke" if SMOKE else PROJ)
sales, ret, anon = load_clean()
print(len(sales), "sales rows,", sales.cust.nunique(), "customers; exam cutoff", EXAM_CUTOFF.date(), "is not used here")
assert max(DEV_CUTOFFS) + pd.Timedelta(days=HORIZON) <= EXAM_CUTOFF, "development labels must end before the exam date"

# %% [markdown]
# ## 1. Build the table
# One row = one customer at one cutoff. I use 16 monthly cutoffs, so the same customer appears many times, once for each cutoff at which they had already ordered at least once.
# **Why many cutoffs:** one cutoff gives a single season and a single answer. Sixteen give me 11 separate time-ordered checks, which shows how stable a model is.

# %%
with stage("build", 900): data = stack(sales, ret, DEV_CUTOFFS)
data["cutoff"] = pd.to_datetime(data.cutoff)
cut_tab = data.groupby("cutoff").agg(customers=("cust", "size"), came_back=("y", "mean"))
print(data.shape, "rows;", f"{data.y.mean():.1%} of rows are 'bought again within 90 days'")
cut_tab.round(3).T

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
cut_tab.customers.plot.bar(ax=ax[0], color="#4c78a8", width=.85); ax[0].set_ylabel("customers in the table"); ax[0].set_title("Customers with at least one past order")
ax[0].set_xticklabels([d.strftime("%b %y") for d in cut_tab.index], rotation=60, ha="right", fontsize=8)
ax[1].plot([d.strftime("%b %y") for d in cut_tab.index], cut_tab.came_back * 100, marker="o", color="C3"); ax[1].set_ylabel("% who bought again within 90 days"); ax[1].set_title("The answer changes with the season")
plt.setp(ax[1].get_xticklabels(), rotation=60, ha="right", fontsize=8)
hi, lo = cut_tab.came_back.idxmax(), cut_tab.came_back.idxmin()
rep.fig(fig, "cutoff_overview", f"The pool grows from {cut_tab.customers.iloc[0]:,} to {cut_tab.customers.iloc[-1]:,} customers across the cutoffs. The share who buy again within 90 days ranges from {100*cut_tab.came_back.min():.0f}% (cutoff {lo.date()}) to {100*cut_tab.came_back.max():.0f}% (cutoff {hi.date()}), so a single date would mislead.", "6. Building the prediction table")

# %% [markdown]
# **Note 2.1.** The base rate moves from cutoff to cutoff. A model that is only "good in autumn" would look fine on some dates and poor on others. This is why every score below is shown for each cutoff, next to the average.
#
# ### What do the features look like, split by the answer?
# **Why look:** if the feature distributions barely differ between returners and non-returners, no model can do much. If they differ a lot, I know where to expect the signal.

# %%
show = ["recency", "frequency", "monetary", "orders_90", "since_gap", "products"]
fig, ax = plt.subplots(2, 3, figsize=(13, 6))
for a_, c in zip(ax.ravel(), show):
    v = data[[c, "y"]].dropna(); v[c] = np.log1p(v[c].clip(lower=0))
    sns.boxplot(data=v, x="y", y=c, ax=a_, showfliers=False, palette=["#c0504d", "#4c78a8"]); a_.set_xticklabels(["did not return", "returned"]); a_.set_xlabel(""); a_.set_ylabel(f"log(1 + {c})")
med = data.groupby("y")[["recency", "frequency", "monetary"]].median()
rep.fig(fig, "feature_by_outcome", f"Returners have a median recency of {med.loc[1,'recency']:.0f} days against {med.loc[0,'recency']:.0f} for non-returners, {med.loc[1,'frequency']:.0f} past orders against {med.loc[0,'frequency']:.0f}, and spend {med.loc[1,'monetary']:,.0f} against {med.loc[0,'monetary']:,.0f} pounds.", "6. Building the prediction table")

# %%
cm = data[FEATS + ["y"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(9, 7.5)); sns.heatmap(cm, cmap="RdBu_r", center=0, vmin=-1, vmax=1, ax=ax, annot=True, fmt=".1f", annot_kws={"size": 6}, cbar_kws={"label": "rank correlation"})
top = cm.y.drop("y").abs().sort_values(ascending=False)
pairs = cm.drop(columns="y").drop(index="y").where(np.triu(np.ones((len(FEATS), len(FEATS))), 1).astype(bool)).stack().abs().sort_values(ascending=False)
rep.fig(fig, "feature_correlations", f"The features most linked to the answer are '{top.index[0]}' ({cm.y[top.index[0]]:+.2f}) and '{top.index[1]}' ({cm.y[top.index[1]]:+.2f}). The most overlapping pair is '{pairs.index[0][0]}' and '{pairs.index[0][1]}' ({pairs.iloc[0]:.2f}), so some features repeat each other.", "6. Building the prediction table")

# %% [markdown]
# **Note 2.2.** Several features repeat the same information (orders in the last 90 days and in the last 180 days, spend and order count). That is fine for tree models and for a regularised linear model, but I should not read single coefficients as separate causes.
#
# ## 2. Why random splits would flatter the model
# **The trap:** a normal cross-validation shuffles rows. Here the same customer appears at many cutoffs, and consecutive cutoffs look almost identical. With shuffling, the model is trained on March and tested on a nearly identical April row of the same person. It looks brilliant and tells me nothing about the future.
#
# **The check:** same model, same data, two ways of testing. Random 5-fold against time-ordered (train on earlier, test on later).

# %%
folds = time_folds(DEV_CUTOFFS, DEV_CUTOFFS[5:])
print(len(folds), "time-ordered checks; first trains on", len(folds[0][0]), "cutoffs, tests on", folds[0][1].date())
hgb = zoo()["Gradient boosting"]
with stage("random vs time", 600):
    rnd = []
    for tr, te in KFold(5, shuffle=True, random_state=SEED).split(data):
        m = clone(hgb).fit(data.loc[data.index[tr], FEATS], data.y.iloc[tr]); rnd.append(roc_auc_score(data.y.iloc[te], m.predict_proba(data.loc[data.index[te], FEATS])[:, 1]))
    tcv = cv_table(hgb, data, FEATS, folds)
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(["random 5-fold\n(looks at the future)", "time-ordered\n(honest)"], [np.mean(rnd), tcv.auc.mean()], color=["#c0504d", "#4c78a8"], yerr=[np.std(rnd), tcv.auc.std()], capsize=6)
for i, (v, e_) in enumerate(zip([np.mean(rnd), tcv.auc.mean()], [np.std(rnd), tcv.auc.std()])): ax.text(i, v + e_ + .006, f"{v:.3f}", ha="center")  # above the whisker
ax.set_ylim(.5, 1); ax.set_ylabel("AUC (0.5 = coin flip, 1 = perfect)")
leak_gap = np.mean(rnd) - tcv.auc.mean()
rep.fig(fig, "random_vs_time_split", (f"The same model scores AUC {np.mean(rnd):.3f} with a random split and {tcv.auc.mean():.3f} with time-ordered checks, a gap of {leak_gap:+.3f}. " + ("The honest number is the lower one. " if leak_gap > 0 else "Here the random split is not higher, so leakage is not visible in this run. ") + "Error bars are the spread across folds."), "7. Honest validation and baselines")
rep.result("AUC random split (inflated)", round(float(np.mean(rnd)), 4)); rep.result("AUC time-ordered split", round(float(tcv.auc.mean()), 4))

# %% [markdown]
# **Note 2.3.** From here on only time-ordered folds are used. For each test cutoff, the training rows come only from cutoffs whose 90-day answer window had already **finished** before that test cutoff. That removes the other leak: using a label from a window that overlaps the test period.
#
# ## 3. Baselines: the rules a model has to beat
# * **Bought recently**: rank by fewest days since the last order.
# * **Most orders so far** and **Biggest spender so far**: rank by frequency or by total spend.
# * **Everyone gets the base rate**: the same score for everybody (AUC is 0.5 by definition).

# %%
brows = []
for tr, v in folds:
    b = data[data.cutoff == v]
    if b.y.nunique() < 2: continue
    for name, s in baselines(b).items():
        brows.append({"val_cutoff": v, "model": name, "auc": roc_auc_score(b.y, s), "avg_precision": average_precision_score(b.y, s)})
bt = pd.DataFrame(brows)
bsum = bt.groupby("model")[["auc", "avg_precision"]].mean().sort_values("auc", ascending=False)
bsum.round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
for name, g in bt.groupby("model"): ax[0].plot(g.val_cutoff.dt.strftime("%b %y"), g.auc, marker="o", label=name)
ax[0].set_ylabel("AUC"); ax[0].set_xlabel("test cutoff"); ax[0].legend(fontsize=7, ncol=2, loc="upper center", bbox_to_anchor=(0.5, -0.3), frameon=False); plt.setp(ax[0].get_xticklabels(), rotation=60, ha="right", fontsize=8); ax[0].set_title("Baseline AUC at each test cutoff")
sns.boxplot(data=bt, y="model", x="auc", ax=ax[1], order=list(bsum.index)); ax[1].set_xlabel("AUC across test cutoffs"); ax[1].set_ylabel(""); ax[1].tick_params(axis="y", labelsize=7); ax[1].set_yticklabels(["\n".join(__import__("textwrap").wrap(t.get_text(), 22)) for t in ax[1].get_yticklabels()]); fig.subplots_adjust(wspace=.5)  # long rule names sat on the left panel
best_b = bsum.index[0]
rep.fig(fig, "baselines", f"The best simple rule is '{best_b}' with a mean AUC of {bsum.auc.iloc[0]:.3f}; the others reach {bsum.auc.iloc[1]:.3f} and {bsum.auc.iloc[2]:.3f}. A model that cannot beat {bsum.auc.iloc[0]:.3f} adds nothing.", "7. Honest validation and baselines")
rep.result("baseline best rule", best_b); rep.result("baseline best mean AUC", round(float(bsum.auc.iloc[0]), 4))

# %% [markdown]
# ## 4. Models
# Three candidates, all with small, plain settings:
# * **Logistic regression**: a weighted sum of the features, squashed into a chance between 0 and 1. Easy to read, and my reference for "does a simple model do it?".
# * **Random forest**: many decision trees that vote.
# * **Gradient boosting**: trees built one after another, each fixing the previous ones' mistakes. Usually the strongest on tables like this.
#
# I score them with the same time-ordered folds, then compare each fold's result with the best baseline.

# %%
results = {}
with stage("model zoo", 1500):
    for name, m in zoo().items():
        results[name] = cv_table(m, data, FEATS, folds)
        print(f"{name}: AUC {results[name].auc.mean():.3f}, AP {results[name].avg_precision.mean():.3f}, Brier {results[name].brier.mean():.3f}")
summ = pd.DataFrame({k: v[["auc", "avg_precision", "brier"]].mean() for k, v in results.items()}).T.sort_values("auc", ascending=False)
summ.loc["(best baseline) " + best_b] = [bsum.auc.iloc[0], bsum.avg_precision.iloc[0], np.nan]
summ.round(3)

# %%
base_best = bt[bt.model == best_b].set_index("val_cutoff").auc
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for k, v in results.items(): ax[0].plot(v.val_cutoff.dt.strftime("%b %y"), v.auc, marker="o", label=k)
ax[0].plot(base_best.index.strftime("%b %y"), base_best.values, "k--", marker="x", label="best baseline")
ax[0].set_ylabel("AUC"); ax[0].legend(fontsize=8); plt.setp(ax[0].get_xticklabels(), rotation=60, ha="right", fontsize=8); ax[0].set_title("AUC at each test cutoff")
bm = max(results, key=lambda k: results[k].auc.mean())
diff = (results[bm].set_index("val_cutoff").auc - base_best).dropna()
ax[1].bar(diff.index.strftime("%b %y"), diff.values, color=np.where(diff.values > 0, "#4c78a8", "#c0504d")); ax[1].axhline(0, color="k", lw=.8)
ax[1].set_ylabel(f"AUC of {bm} minus AUC of baseline"); ax[1].set_title("Where the model beats the baseline"); plt.setp(ax[1].get_xticklabels(), rotation=60, ha="right", fontsize=8)
rep.fig(fig, "model_comparison", f"'{bm}' averages AUC {results[bm].auc.mean():.3f} against {bsum.auc.iloc[0]:.3f} for the best baseline, and wins at {int((diff > 0).sum())} of {len(diff)} test cutoffs. The average gain is {diff.mean():+.3f} AUC and ranges from {diff.min():+.3f} to {diff.max():+.3f}.", "8. Models and experiments")
rep.result("best CV model (default settings)", bm); rep.result("CV AUC best default model", round(float(results[bm].auc.mean()), 4))

# %% [markdown]
# **Note 2.4.** Check the bar chart on the right before trusting the average gain. A model that wins on average but loses in several cutoffs is not safe to deploy. The title line of the figure above counts the wins out of all checks.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
mm = pd.DataFrame({k: v[["auc", "avg_precision", "brier"]].mean() for k, v in results.items()}).T
mm.auc.plot.bar(ax=ax[0], color="#4c78a8", rot=15); ax[0].axhline(bsum.auc.iloc[0], color="k", ls="--", label="best baseline"); ax[0].set_ylim(.5, 1); ax[0].set_ylabel("mean AUC"); ax[0].legend()
mm.brier.plot.bar(ax=ax[1], color="#c0504d", rot=15); ax[1].set_ylabel("mean Brier score (lower is better)")
rep.fig(fig, "model_scores_bars", f"Mean AUC runs from {mm.auc.min():.3f} to {mm.auc.max():.3f} across the three models, and the Brier score (honesty of the percentages) from {mm.brier.min():.3f} to {mm.brier.max():.3f}. The best Brier model is '{mm.brier.idxmin()}'.", "8. Models and experiments")

# %% [markdown]
# ## 5. Experiments, one change at a time
# **Why one at a time:** if I change three things and the score moves, I cannot say which one mattered. Each experiment below changes only one thing from the gradient boosting model above.
#
# ### Experiment A: which kinds of information matter?
# I add feature groups cumulatively, starting from recency alone.

# %%
groups = [("recency only", ["recency"]),
          ("+ frequency, spend, tenure", ["frequency", "monetary", "aov", "tenure"]),
          ("+ recent orders (30/90/180 days)", ["orders_30", "orders_90", "orders_180", "rev_90"]),
          ("+ order rhythm (gaps)", ["gap_mean", "since_gap"]),
          ("+ basket, returns, country", ["lines", "products", "qty_per_line", "return_lines", "is_uk"])]
used, abl = [], []
with stage("ablation", 900):
    for name, cols_ in groups:
        used = used + cols_; t = cv_table(zoo()["Gradient boosting"], data, used, folds)
        abl.append({"features": name, "n": len(used), "auc": t.auc.mean(), "std": t.auc.std(), "ap": t.avg_precision.mean()})
abl = pd.DataFrame(abl); assert set(used) == set(FEATS)
fig, ax = plt.subplots(figsize=(9, 4))
ax.barh(abl.features[::-1], abl.auc[::-1], xerr=abl["std"][::-1], color="#4c78a8", capsize=4); ax.set_xlim(.5, 1); ax.set_xlabel("mean AUC (bars = spread across folds)")
for i, v in enumerate(abl.auc[::-1]): ax.text(v + .003, i + .22, f"{v:.3f}", fontsize=8)
steps = abl.auc.diff().fillna(abl.auc.iloc[0] - .5); bigstep = abl.features[steps.iloc[1:].idxmax()]
rep.fig(fig, "feature_group_ablation", f"Recency alone gives AUC {abl.auc.iloc[0]:.3f}. Adding feature groups lifts it to {abl.auc.iloc[-1]:.3f} in total. The biggest single step is '{bigstep}' ({steps.iloc[1:].max():+.3f}).", "8. Models and experiments")

# %% [markdown]
# ### Experiment B: how much history should the model learn from?
# **Why:** old cutoffs may describe a different shop. I train on only the last 2 or 4 usable cutoffs, against all of them (the default).

# %%
def windowed_cv(W):
    rows = []
    for tr, v in folds:
        tr = tr[-W:] if W else tr
        a, b = data[data.cutoff.isin(tr)], data[data.cutoff == v]
        if a.y.nunique() < 2 or b.y.nunique() < 2: continue
        m = zoo()["Gradient boosting"].fit(a[FEATS], a.y); rows.append(roc_auc_score(b.y, m.predict_proba(b[FEATS])[:, 1]))
    return float(np.mean(rows))
with stage("window", 900): win = {("last 2 cutoffs" if W == 2 else "last 4 cutoffs" if W == 4 else "all earlier cutoffs"): windowed_cv(W) for W in (2, 4, None)}
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(list(win), list(win.values()), color="#59a14f"); ax.set_ylim(min(win.values()) - .03, max(win.values()) + .03); ax.set_ylabel("mean AUC")
for i, v in enumerate(win.values()): ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
bw = max(win, key=win.get)
rep.fig(fig, "training_window", f"Training on '{bw}' scores best at AUC {win[bw]:.3f}; the spread between choices is {max(win.values())-min(win.values()):.3f}. {'The choices differ by less than 0.005 AUC, so the length of history makes no clear difference here.' if max(win.values()) - min(win.values()) < 0.005 else ('More history helps.' if bw == 'all earlier cutoffs' else 'Older history does not help here.')}", "8. Models and experiments")

# %% [markdown]
# ### Experiment C: tune the gradient boosting settings
# Three knobs: tree depth (how many questions a tree may ask), learning rate (how big each correction step is) and minimum leaf size (how many customers a rule needs to be trusted). 4 x 2 x 2 = 16 settings, all scored on the same time-ordered folds. **Why a small grid:** with these few folds, a huge search would just find noise that happens to fit.

# %%
grid = [(d, lr, leaf) for d in (2, 3, 4, 6) for lr in (.03, .1) for leaf in (20, 60)]
tuned = []
with stage("tuning", 1800):
    for d, lr, leaf in grid:
        m = HistGradientBoostingClassifier(max_depth=d, learning_rate=lr, min_samples_leaf=leaf, max_iter=200, random_state=SEED)
        t = cv_table(m, data, FEATS, folds); tuned.append({"max_depth": d, "learning_rate": lr, "min_samples_leaf": leaf, "auc": t.auc.mean(), "brier": t.brier.mean()})
tuned = pd.DataFrame(tuned); bestp = tuned.loc[tuned.auc.idxmax()]
pv = tuned.assign(setting=tuned.learning_rate.astype(str) + " / leaf " + tuned.min_samples_leaf.astype(str)).pivot(index="max_depth", columns="setting", values="auc")
fig, ax = plt.subplots(figsize=(8, 3.8)); sns.heatmap(pv, annot=True, fmt=".3f", cmap="Blues", ax=ax, cbar_kws={"label": "mean AUC"}); ax.set_xlabel("learning rate / minimum leaf size"); ax.set_ylabel("tree depth")
rep.fig(fig, "tuning_grid", f"All 16 settings land between AUC {tuned.auc.min():.3f} and {tuned.auc.max():.3f}. The best is depth {int(bestp.max_depth)}, learning rate {bestp.learning_rate}, leaf {int(bestp.min_samples_leaf)} at {bestp.auc:.3f}. Tuning moves the score by {tuned.auc.max() - results['Gradient boosting'].auc.mean():+.3f} against the default.", "8. Models and experiments")
for k in ("max_depth", "learning_rate", "min_samples_leaf"): rep.result(f"tuned HGB {k}", float(bestp[k]))

# %% [markdown]
# **Note 2.5.** I pick the final model by mean time-ordered AUC across the default models and the tuned one. If tuning gains almost nothing, that is a good sign, because it means the result does not hang on a lucky setting.
#
# ### Experiment D: learning curve, does more data help?
# **Why:** if the score keeps rising as I add cutoffs to the training set, collecting more history would pay off. If it flattens, the model has learned what this data can teach.

# %%
final_cands = {"Gradient boosting (tuned)": HistGradientBoostingClassifier(max_depth=int(bestp.max_depth), learning_rate=float(bestp.learning_rate), min_samples_leaf=int(bestp.min_samples_leaf), max_iter=200, random_state=SEED)}
tuned_cv = cv_table(final_cands["Gradient boosting (tuned)"], data, FEATS, folds)
allm = {**{k: v.auc.mean() for k, v in results.items()}, "Gradient boosting (tuned)": tuned_cv.auc.mean()}
final_name = max(allm, key=allm.get)
final_model = final_cands.get(final_name, zoo().get(final_name))
rep.result("final model", final_name); rep.result("final model CV AUC", round(float(allm[final_name]), 4)); rep.result("final model CV Brier", round(float((tuned_cv if final_name.startswith('Gradient boosting (tuned') else results[final_name]).brier.mean()), 4))
print({k: round(v, 4) for k, v in allm.items()}, "-> final:", final_name)
lc = []
val_fixed = [v for _, v in folds][-4:]
all_tr = [c for c in DEV_CUTOFFS if c + pd.Timedelta(days=HORIZON) <= min(val_fixed)]
with stage("learning curve", 900):
    for n in range(1, len(all_tr) + 1):
        a = data[data.cutoff.isin(all_tr[:n])]
        if a.y.nunique() < 2: continue
        m = clone(final_model).fit(a[FEATS], a.y)
        for v in val_fixed:
            b = data[data.cutoff == v]
            if b.y.nunique() > 1: lc.append({"n_cutoffs": n, "train_rows": len(a), "val": v, "auc": roc_auc_score(b.y, m.predict_proba(b[FEATS])[:, 1]), "train_auc": roc_auc_score(a.y, m.predict_proba(a[FEATS])[:, 1])})
lc = pd.DataFrame(lc); lcs = lc.groupby("n_cutoffs").agg(train_rows=("train_rows", "first"), auc=("auc", "mean"), train_auc=("train_auc", "mean"))
fig, ax = plt.subplots(figsize=(7.5, 4.2)); ax.plot(lcs.train_rows, lcs.auc, marker="o", label="on unseen later cutoffs"); ax.plot(lcs.train_rows, lcs.train_auc, marker="s", color="C3", label="on its own training rows")
ax.set_xlabel("training rows"); ax.set_ylabel("AUC"); ax.legend(); ax.set_title(f"Fixed test cutoffs: {', '.join(v.strftime('%b %y') for v in val_fixed)}")
rep.fig(fig, "learning_curve", (f"With {lcs.train_rows.iloc[0]:,} training rows the model reaches AUC {lcs.auc.iloc[0]:.3f} on unseen cutoffs; with {lcs.train_rows.iloc[-1]:,} rows it reaches {lcs.auc.iloc[-1]:.3f}. The score on its own training rows is {lcs.train_auc.iloc[-1]:.3f}. " + ("That is higher than on unseen cutoffs by " + f"{lcs.train_auc.iloc[-1]-lcs.auc.iloc[-1]:.3f}, the room left for overfitting." if lcs.train_auc.iloc[-1] > lcs.auc.iloc[-1] else "That is lower than on the unseen cutoffs, so the model is not memorising; the later test cutoffs are simply easier to rank than the pooled training rows.")), "8. Models and experiments")

# %% [markdown]
# **Note 2.6.** The gap between the two lines is the amount the model memorises and cannot reuse. A rising unseen-data line means more history would help. A flat one means the limit is the information in the features.
#
# ## What I take into notebook 03
# * The final model, its settings, the baseline and the cross-validated scores are stored in `results.json`.
# * Nothing from the 9 Sep 2011 cutoff has been used. Notebook 03 trains on all development cutoffs whose labels ended before that date, scores the exam once, then checks calibration and what the model relies on.

# %%
print("figures so far:", rep.count()); print({k: v for k, v in rep.res.items() if "AUC" in k or "final" in k or "tuned" in k})
