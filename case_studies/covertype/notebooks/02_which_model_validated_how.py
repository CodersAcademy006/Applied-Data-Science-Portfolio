# %% [markdown]
# # Forest cover, part 2: which model, and tested how?
#
# **The question.** Name the tree type of a cell from its terrain numbers. Notebook 01 showed that neighbouring cells copy each other. So the first job is to pick a way of testing that matches the real use: **a model that will be pointed at forest nobody has surveyed.** Only then do I compare models.
#
# **How the data is set up.** Everything here uses development blocks only. The exam blocks are not touched. To keep experiments quick I work on a fixed random sample of development cells (the code prints its size; on Kaggle it is 50,000), tested with **3 block folds**: in each fold, whole blocks go to the test part and the model has never seen any neighbour of those cells.
#
# **Guesses written before running anything**
# | | Guess |
# |---|---|
# | G1 | A random split scores at least 2 points higher than a block split for the same random forest. |
# | G2 | The ranking is: tree ensembles best, then kNN, then logistic regression. |
# | G3 | The three water-distance columns I add lift accuracy by at least 0.3 points. |
# | G4 | Aspect as sine and cosine changes accuracy by under 0.2 points either way. |
# | G5 | More than half of all mistakes of a good model are Spruce/Fir versus Lodgepole confusions. |
# | G6 | Balanced class weights raise macro F1 and lower plain accuracy. |
# | G7 | Going from 70% to 100% of the training cells still lifts accuracy by at least 0.5 points. |
#
# **Words used in this notebook**
# * **Accuracy**: share of cells named correctly. Every cell counts the same, so the big types dominate.
# * **Macro F1**: for each type, a score from 0 to 1 that mixes "when I say this type, am I right" and "do I find the cells that are this type". Then the seven are averaged with equal weight, so a small type matters as much as a big one.
# * **Weighted F1**: the same per-type score, averaged by how many cells each type has. It sits close to accuracy.
# * **Log loss**: punishes confident wrong answers. Lower is better.
# * **One-vs-rest (OVR)**: look at one type at a time ("is it Aspen or anything else?").
# * **Out-of-fold prediction**: each cell is predicted by a model that did not train on its block.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, accuracy_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from reportkit import Report, stage
from data import SMOKE, NJOBS, SEED, CLASSES, RAW_FEATS, TUNE_ROWS
from features import ALL_FEATS, WATER, ROADFIRE, ASPECT, GROUPS, drop_group
from models import zoo, score, folds, oof_run
from nbutil import OUT, CACHE, COLORS, say, verdict, load, tune_idx, confusion, heat
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT)
raw, df, ex, X = load()
dev = np.where(~ex)[0]
ti = tune_idx(dev)
Xt, yt, gt = X.iloc[ti].reset_index(drop=True), df.y.values[ti], df.block.values[ti]
cv = folds(gt, 3)
assert not set(ti) & set(np.where(ex)[0]), "exam cells must not be in the tuning sample"
print(f"{len(ti):,} tuning cells from {len(np.unique(gt))} blocks; exam cells touched: 0")
scorecard = []
def vd(tag, hyp, ok, why):
    scorecard.append((tag, hyp, ok)); verdict(f"{tag}. {hyp}", ok, why)
def lgb(**kw):
    return LGBMClassifier(**{"n_estimators": 150, "learning_rate": .1, "num_leaves": 63, "n_jobs": NJOBS, "random_state": SEED, "verbose": -1, **kw})
ms = lambda t, c: f"{t[c].mean()*100:.1f}%"

# %% [markdown]
# ## 1. The trap: a random split
# **How:** one model, one dataset, two ways of cutting it into three test parts. Random cuts put neighbours on both sides. Block cuts do not.

# %%
rnd = list(KFold(3, shuffle=True, random_state=SEED).split(Xt))
res = {}
with stage("leak demo", 900 if not SMOKE else 300):
    for name in ["Random forest", "k nearest neighbours", "LightGBM"]:
        for way, c in [("random split", rnd), ("block split", cv)]:
            _, t, _ = oof_run(zoo()[name], Xt, yt, c, RAW_FEATS); res[(name, way)] = t
tab = pd.DataFrame({k: {"acc": v.accuracy.mean() * 100, "sd": v.accuracy.std() * 100} for k, v in res.items()}).T
fig, ax = plt.subplots(figsize=(8.5, 4))
names = ["Random forest", "k nearest neighbours", "LightGBM"]; w = .38
for j, (way, col) in enumerate([("random split", "#e45756"), ("block split", "#4c78a8")]):
    v = [tab.loc[(n, way), "acc"] for n in names]; e = [tab.loc[(n, way), "sd"] for n in names]
    b = ax.bar(np.arange(3) + (j - .5) * w, v, w, yerr=e, capsize=4, color=col, label=way)
    for x_, y_ in zip(np.arange(3) + (j - .5) * w, v): ax.text(x_, y_ + 1.2 + 4.5 * (j == 1), f"{y_:.1f}", ha="center", fontsize=8)  # block-split bars carry tall error whiskers, so lift their label above them
ax.set_xticks(range(3)); ax.set_xticklabels(names); ax.set_ylim(40, 105); ax.set_ylabel("accuracy (%)"); ax.legend(loc="upper center", ncol=2)
gap = {n: tab.loc[(n, "random split"), "acc"] - tab.loc[(n, "block split"), "acc"] for n in names}
rep.fig(fig, "random_vs_block_split", f"The same random forest scores {tab.loc[('Random forest','random split'),'acc']:.1f}% with a random split and {tab.loc[('Random forest','block split'),'acc']:.1f}% on unseen blocks, a gap of {gap['Random forest']:+.1f} points. For kNN the gap is {gap['k nearest neighbours']:+.1f} and for LightGBM {gap['LightGBM']:+.1f}. Error bars show the spread over the three folds.", "1. Honest validation")
vd("G1", "A random split scores at least 2 points higher than a block split for the random forest.", gap["Random forest"] >= 2, f"The gap is {gap['Random forest']:+.1f} points.")
rep.result("accuracy random split RF (%)", round(float(tab.loc[("Random forest", "random split"), "acc"]), 2)); rep.result("accuracy block split RF (%)", round(float(tab.loc[("Random forest", "block split"), "acc"]), 2))

# %% [markdown]
# **Note 2.1.** The tuning sample holds only a slice of all cells, so neighbours are further apart than in the full file. The real leak on the whole file is larger than this gap. Every score from here on uses block folds.
#
# ## 2. Dumb rules first
# The ladder: always the biggest type; a rule from elevation alone; a rule from elevation and wilderness area; then a straight-line model and kNN.

# %%
elev = make_pipeline(ColumnTransformer([("c", "passthrough", ["Elevation"])]), DecisionTreeClassifier(max_depth=6, min_samples_leaf=40, random_state=SEED))
elev_w = make_pipeline(ColumnTransformer([("c", "passthrough", ["Elevation"] + [f"Wilderness_Area{i}" for i in range(1, 5)])]), DecisionTreeClassifier(max_depth=8, min_samples_leaf=40, random_state=SEED))
ladder = {"Always the biggest type": DummyClassifier(strategy="prior"), "Elevation-only rule": elev, "Elevation + wilderness rule": elev_w,
          "Logistic regression": zoo()["Logistic regression"], "kNN (k=5)": zoo()["k nearest neighbours"]}
lad = {}
for n, m in ladder.items():
    _, t, _ = oof_run(m, Xt, yt, cv, RAW_FEATS); lad[n] = t
lt = pd.DataFrame({n: {"accuracy": t.accuracy.mean() * 100, "macro F1": t.macro_f1.mean() * 100} for n, t in lad.items()}).T
fig, ax = plt.subplots(figsize=(9, 4)); lt.plot.barh(ax=ax, color=["#4c78a8", "#f58518"]); ax.invert_yaxis(); ax.set_xlabel("score on unseen blocks (%)")
for i, (a_, f_) in enumerate(zip(lt["accuracy"], lt["macro F1"])): ax.text(max(a_, f_) + .5, i, f"{a_:.1f} / {f_:.1f}", va="center", fontsize=8)
rep.fig(fig, "baseline_ladder", f"Always answering the biggest type gives {lt.loc['Always the biggest type','accuracy']:.1f}% accuracy but only {lt.loc['Always the biggest type','macro F1']:.1f}% macro F1, since it never finds the other six types. An elevation-only rule reaches {lt.loc['Elevation-only rule','accuracy']:.1f}%, adding the wilderness area gives {lt.loc['Elevation + wilderness rule','accuracy']:.1f}%, logistic regression {lt.loc['Logistic regression','accuracy']:.1f}% and kNN {lt.loc['kNN (k=5)','accuracy']:.1f}%.", "2. The ladder of simple rules")
rep.result("accuracy elevation-only rule (%)", round(float(lt.loc["Elevation-only rule", "accuracy"]), 2)); rep.result("accuracy always-biggest-type (%)", round(float(lt.loc["Always the biggest type", "accuracy"]), 2))

# %% [markdown]
# **Note 2.2.** Accuracy and macro F1 tell different stories for the dumb rule. That is why both appear in every table from now on. Any model has to clear the elevation rule to be worth anything.
#
# ## 3. Six model families, same folds
# Logistic regression and kNN get scaled inputs (they care about units). Tree models take the raw numbers. All six use the 54 published columns first, so the comparison is about the model and not about extra features.

# %%
oof, tabs, secs = {}, {}, {}
with stage("six models", 1200 if not SMOKE else 400):
    for n, m in zoo().items():
        oof[n], tabs[n], secs[n] = oof_run(m, Xt, yt, cv, RAW_FEATS)
mt = pd.DataFrame({n: {c: t[c].mean() for c in ["accuracy", "balanced_acc", "macro_f1", "weighted_f1", "log_loss"]} | {"fit+predict seconds": secs[n]} for n, t in tabs.items()}).T.sort_values("accuracy", ascending=False)
mt.round(3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
order_m = list(mt.index)
for j, (c, lab) in enumerate([("accuracy", "accuracy (%)"), ("macro_f1", "macro F1 (%)")]):
    ax[j].barh(order_m, [tabs[n][c].mean() * 100 for n in order_m], xerr=[tabs[n][c].std() * 100 for n in order_m], color=["#4c78a8" if "forest" in n or "trees" in n or "gradient" in n.lower() or "LightGBM" in n else "#9aa5b1" for n in order_m], capsize=3)
    ax[j].set_xlabel(lab); ax[j].invert_yaxis(); ax[j].set_xlim(left=max(0, min(tabs[n][c].mean() for n in order_m) * 100 - 15))
    if j == 1: ax[j].set_yticklabels([])  # same order as the left panel; its names ran into the left bars
    for i, n in enumerate(order_m): ax[j].text(tabs[n][c].mean() * 100 + tabs[n][c].std() * 100 + .3, i, f"{tabs[n][c].mean()*100:.1f}", va="center", fontsize=8)
rep.fig(fig, "model_comparison", f"On unseen blocks the order by accuracy is {', '.join(f'{n} {mt.accuracy[n]*100:.1f}' for n in order_m)}. Whiskers are the spread over three folds, so gaps smaller than the whisker length are not clear wins.", "3. Model families")
bestm = order_m[0]
trees = [n for n in order_m if any(k in n for k in ("forest", "trees", "gradient", "LightGBM"))]
ok2 = max(mt.loc[trees, "accuracy"]) > mt.loc["k nearest neighbours", "accuracy"] > mt.loc["Logistic regression", "accuracy"]
vd("G2", "Tree ensembles beat kNN, and kNN beats logistic regression.", bool(ok2), f"Best tree model {max(mt.loc[trees,'accuracy'])*100:.1f}%, kNN {mt.loc['k nearest neighbours','accuracy']*100:.1f}%, logistic {mt.loc['Logistic regression','accuracy']*100:.1f}%.")
rep.result("best model family (published columns)", bestm)

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.3))
for n in order_m: ax.scatter(secs[n], mt.loc[n, "accuracy"] * 100, s=90, label=n)
ax.set_xscale("log"); ax.set_xlabel("seconds to fit and predict all 3 folds (log scale)"); ax.set_ylabel("accuracy (%)"); ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, .5), frameon=False)
fast = min(order_m, key=lambda n: secs[n])
rep.fig(fig, "accuracy_vs_time", f"The fastest model is {fast} ({secs[fast]:.1f} s) with {mt.loc[fast,'accuracy']*100:.1f}% accuracy. The most accurate is {bestm} ({secs[bestm]:.1f} s) with {mt.loc[bestm,'accuracy']*100:.1f}%. Timings come from this machine and shift on others, but the order of magnitude holds.", "3. Model families")

# %%
f1c = pd.DataFrame({n: f1_score(yt, oof[n].argmax(1), average=None, labels=range(7)) for n in order_m}, index=CLASSES).T
fig, ax = plt.subplots(figsize=(9, 3.8)); sns.heatmap(f1c * 100, annot=True, fmt=".0f", cmap="YlGnBu", ax=ax, cbar_kws={"label": "F1 (%), one type at a time"}, annot_kws={"size": 8}); plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
rng_ = (f1c.max() - f1c.min()).sort_values(ascending=False)
rep.fig(fig, "per_type_f1_by_model", f"Models differ most on {rng_.index[0]} (F1 from {f1c[rng_.index[0]].min()*100:.0f} to {f1c[rng_.index[0]].max()*100:.0f}). They differ least on {rng_.index[-1]} ({f1c[rng_.index[-1]].min()*100:.0f} to {f1c[rng_.index[-1]].max()*100:.0f}). One-vs-rest scores show what a single accuracy number hides.", "3. Model families")

# %% [markdown]
# **Note 2.3.** Macro F1 sits below accuracy for the weak models because the small types are where they fail. Weighted F1 follows accuracy closely (see the table), so it adds little. I keep macro F1 as the second headline number.
#
# ## 4. kNN up close: does scaling matter?
# **Why:** kNN measures distance, so a column in metres (elevation, thousands) drowns a column in degrees (slope, tens). Scaling puts all columns on the same footing. I test both, for several k.

# %%
ks = [1, 3, 5, 15, 45] if not SMOKE else [1, 5, 15]
kn = {}
for sc in (True, False):
    for k in ks:
        m = make_pipeline(StandardScaler(), KNeighborsClassifier(k, n_jobs=NJOBS)) if sc else KNeighborsClassifier(k, n_jobs=NJOBS)
        _, t, _ = oof_run(m, Xt, yt, cv, RAW_FEATS[:10]); kn[(sc, k)] = t.accuracy.mean() * 100
fig, ax = plt.subplots(figsize=(7, 4))
for sc, lab in [(True, "scaled columns"), (False, "raw units")]: ax.plot(ks, [kn[(sc, k)] for k in ks], marker="o", label=lab)
ax.set_xscale("log"); ax.set_xticks(ks); ax.set_xticklabels(ks); ax.set_xlabel("k (neighbours that vote)"); ax.set_ylabel("accuracy (%)"); ax.legend()
bk = max(kn, key=kn.get)
rep.fig(fig, "knn_k_and_scaling", f"kNN on the 10 numeric columns peaks at k={bk[1]} with {kn[bk]:.1f}% ({'scaled' if bk[0] else 'raw units'}). At k=5, scaled gives {kn[(True,5)]:.1f}% and raw units {kn[(False,5)]:.1f}%, a gap of {kn[(True,5)]-kn[(False,5)]:+.1f} points. Small k copies the nearest cell, large k smooths.", "4. kNN up close")

# %% [markdown]
# ## 5. Extra columns I made (water, roads, aspect)
# **Why:** notebook 01 said distance to water is where a forester would reason differently from a raw table. The three water columns are straight-line distance, the elevation of the water itself, and elevation lowered by the horizontal distance. Road and fire columns add and subtract the distances, because a tree model can only cut on one column at a time. Aspect becomes sine and cosine so 359 degrees sits next to 1 degree. Each family is added alone to the 54 published columns, same LightGBM, same folds.

# %%
sets = {"published 54 only": RAW_FEATS, "+ water columns": RAW_FEATS + WATER, "+ road/fire sums and gaps": RAW_FEATS + ROADFIRE, "+ aspect sin/cos": RAW_FEATS + ASPECT, "+ all of them": ALL_FEATS}
fe = {n: oof_run(lgb(), Xt, yt, cv, c)[1] for n, c in sets.items()}
base_t = fe["published 54 only"]
ft = pd.DataFrame({n: {"accuracy": t.accuracy.mean() * 100, "macro F1": t.macro_f1.mean() * 100, "sd": t.accuracy.std() * 100,
                      "gain vs 54 (points)": (t.accuracy - base_t.accuracy).mean() * 100, "folds better": int(((t.accuracy - base_t.accuracy) > 0).sum())} for n, t in fe.items()}).T
fig, ax = plt.subplots(figsize=(9, 4)); ax.barh(ft.index, ft["gain vs 54 (points)"], color=["#54a24b" if v > 0 else "#e45756" for v in ft["gain vs 54 (points)"]])
for i, (v, k) in enumerate(zip(ft["gain vs 54 (points)"], ft["folds better"])): ax.text(v + (.03 if v >= 0 else -.03), i, f"{v:+.2f}  ({int(k)}/3 folds)", va="center", ha="left" if v >= 0 else "right", fontsize=8)
ax.axvline(0, c="k", lw=1); ax.invert_yaxis(); ax.set_xlabel("accuracy change versus the 54 published columns (points)"); ax.set_xlim(ax.get_xlim()[0] - 1.2, ax.get_xlim()[1] + 1.2)  # room so the value labels clear the names
bestset = ft["accuracy"].idxmax()
rep.fig(fig, "feature_families", f"Best set: '{bestset}' at {ft.loc[bestset,'accuracy']:.1f}% accuracy ({ft.loc[bestset,'gain vs 54 (points)']:+.2f} points, better in {int(ft.loc[bestset,'folds better'])} of 3 folds). Water columns {ft.loc['+ water columns','gain vs 54 (points)']:+.2f}, road/fire {ft.loc['+ road/fire sums and gaps','gain vs 54 (points)']:+.2f}, aspect {ft.loc['+ aspect sin/cos','gain vs 54 (points)']:+.2f}. Fold-to-fold spread of the baseline is {ft.loc['published 54 only','sd']:.2f} points.", "5. Feature work")
vd("G3", "The water columns lift accuracy by at least 0.3 points.", ft.loc["+ water columns", "gain vs 54 (points)"] >= .3, f"Gain {ft.loc['+ water columns','gain vs 54 (points)']:+.2f} points, better in {int(ft.loc['+ water columns','folds better'])} of 3 folds.")
vd("G4", "Aspect as sine and cosine changes accuracy by under 0.2 points.", abs(ft.loc["+ aspect sin/cos", "gain vs 54 (points)"]) < .2, f"Change {ft.loc['+ aspect sin/cos','gain vs 54 (points)']:+.2f} points.")
use_all = ft.loc["+ all of them", "gain vs 54 (points)"] > 0
feats_final = ALL_FEATS if use_all else RAW_FEATS
rep.result("feature set carried forward", "published 54 + 9 made columns" if use_all else "published 54 only"); rep.result("gain of all made columns (points)", round(float(ft.loc["+ all of them", "gain vs 54 (points)"]), 3))

# %%
rows = {}
for g in GROUPS:
    t = oof_run(lgb(), Xt, yt, cv, drop_group(RAW_FEATS, g))[1]; rows[g] = (base_t.macro_f1 - t.macro_f1).mean() * 100
ab = pd.Series(rows).sort_values()
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.barh(ab.index, ab.values, color="#e45756"); ax.set_xlabel("macro F1 lost when the group is removed (points)"); ax.axvline(0, c="k", lw=1)
rep.fig(fig, "drop_a_group", f"Removing '{ab.index[-1]}' costs {ab.iloc[-1]:.1f} macro-F1 points, the most of any group. Removing '{ab.index[0]}' changes it by {-ab.iloc[0]:+.1f}. Columns that repeat each other cover for each other, so a small loss means the group can be replaced by other columns.", "5. Feature work")
rep.result("most costly group to remove", ab.index[-1])

# %% [markdown]
# **Note 2.4.** Dropping a group tells which information the model cannot get elsewhere. The permutation and SHAP charts in notebook 03 ask a related but different question (how much does the finished model lean on a column), so the two sets of results are compared there.
#
# ## 6. The look-alike types: where do mistakes live?
# **How:** take the out-of-fold answers of LightGBM with the chosen columns and look at the confusion matrix. Then I merge the most confused pair of types into one and recompute, over and over, to see how much of the error lives in a few pairs.

# %%
P, tb, _ = oof_run(lgb(), Xt, yt, cv, feats_final)
pred = P.argmax(1)
cmn = confusion(yt, pred, normalize=True); cmc = confusion(yt, pred)
fig, ax = plt.subplots(1, 2, figsize=(14, 5.2)); heat(ax[0], cmn, CLASSES, ".2f", vmax=1); ax[0].set_title("Where each true type was sent (rows add to 1)")
heat(ax[1], cmc, CLASSES, ".0f", "Greens"); ax[1].set_title("Counts"); ax[1].set_yticks([]); ax[0].set_ylabel("true type"); ax[0].set_xlabel("model's answer")
off = cmc.copy(); np.fill_diagonal(off, 0); pairs = pd.Series({(i, j): off[i, j] + off[j, i] for i in range(7) for j in range(i + 1, 7)}).sort_values(ascending=False)
err = int(off.sum())
rep.fig(fig, "cv_confusion", f"Accuracy {accuracy_score(yt, pred)*100:.1f}%. The most confused pair is {CLASSES[pairs.index[0][0]]} with {CLASSES[pairs.index[0][1]]}: {int(pairs.iloc[0]):,} of {err:,} mistakes ({pairs.iloc[0]/err*100:.0f}%). The next is {CLASSES[pairs.index[1][0]]} with {CLASSES[pairs.index[1][1]]} ({pairs.iloc[1]/err*100:.0f}%). Low-recall type: {CLASSES[int(np.diag(cmn).argmin())]} at {np.diag(cmn).min()*100:.0f}%.", "6. Look-alike types and class merging")
vd("G5", "More than half of all mistakes are Spruce/Fir versus Lodgepole.", pairs.get((0, 1), 0) / err > .5, f"That pair holds {pairs.get((0, 1), 0)/err*100:.0f}% of mistakes.")

# %%
# merge ladder: merge the most confused pair of the current labels, repeat
lab = np.arange(7); groups = {i: [i] for i in range(7)}; steps = []
cur_pred, cur_y = pred.copy(), yt.copy()
for step in range(4):
    k = len(np.unique(cur_y)); acc_map = accuracy_score(cur_y, cur_pred)
    m = LGBMClassifier(n_estimators=150, learning_rate=.1, num_leaves=63, n_jobs=NJOBS, random_state=SEED, verbose=-1)
    remap = {c: i for i, c in enumerate(np.unique(cur_y))}; yy = np.array([remap[c] for c in cur_y])
    acc_ref = np.mean([accuracy_score(yy[b], oof_run(m, Xt, yy, [(a, b)], feats_final)[0][b].argmax(1)) for a, b in cv[:1]]) if step else accuracy_score(yt, pred)
    steps.append({"classes": k, "mapped from 7-type model": acc_map * 100, "refit on merged labels (fold 1)": acc_ref * 100, "merged": " + ".join(CLASSES[c] for c in groups[min(groups)] ) if step else "none"})
    c = confusion(cur_y, cur_pred, k=int(max(cur_y.max(), cur_pred.max())) + 1); np.fill_diagonal(c, 0)
    u = sorted(np.unique(np.r_[cur_y, cur_pred]))
    pr = {(a, b): c[a, b] + c[b, a] for a in u for b in u if a < b}
    a, b = max(pr, key=pr.get)
    cur_y = np.where(cur_y == b, a, cur_y); cur_pred = np.where(cur_pred == b, a, cur_pred)
    groups[a] = groups[a] + groups.pop(b)
    steps[-1]["next merge"] = f"{' + '.join(CLASSES[i] for i in groups[a])}"
mg = pd.DataFrame(steps)
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2), layout="constrained")
ax[0].plot(mg.classes, mg["mapped from 7-type model"], marker="o", label="7-type model, answers merged afterwards"); ax[0].plot(mg.classes[1:], mg["refit on merged labels (fold 1)"][1:], marker="s", label="model refit on merged labels (fold 1)")
ax[0].set_xlabel("number of types left"); ax[0].set_ylabel("accuracy (%)"); ax[0].invert_xaxis(); ax[0].legend(fontsize=8)
top5 = pairs.head(6); ax[1].barh([f"{CLASSES[a]} / {CLASSES[b]}" for a, b in top5.index], top5.values / err * 100, color="#b279a2"); ax[1].invert_yaxis(); ax[1].set_xlabel("% of all mistakes")
rep.fig(fig, "merge_experiment", f"Merging the most confused pair ({mg['next merge'].iloc[0]}) lifts accuracy from {mg.classes.iloc[0]} types at {mg['mapped from 7-type model'].iloc[0]:.1f}% to {mg['mapped from 7-type model'].iloc[1]:.1f}% with {mg.classes.iloc[1]} types. After {len(mg)-1} merges accuracy is {mg['mapped from 7-type model'].iloc[-1]:.1f}%. Training on the merged labels gives {mg['refit on merged labels (fold 1)'].iloc[1]:.1f}% in fold 1 for the first merge. Bars show where the mistakes sit.", "6. Look-alike types and class merging")
rep.result("accuracy after merging most confused pair (%)", round(float(mg["mapped from 7-type model"].iloc[1]), 2))
mg[["classes", "mapped from 7-type model", "refit on merged labels (fold 1)", "next merge"]].round(1)

# %% [markdown]
# **Note 2.5.** Merging a pair removes only the errors inside that pair, so the lift from the first merge is a direct measure of how much the model struggles to tell those two apart. If the merged model refit on merged labels does about the same as the old model with its answers merged afterwards, the model was not wasting effort on the pair. Merging is a way to see where the difficulty is. I do not use merged labels in the final model, because the real question has seven answers.
#
# ## 7. Weighting the rare types
# **How:** `class_weight="balanced"` makes a mistake on a rare type cost more in training. It should find more of the rare types (recall up) while sometimes naming big types wrongly (accuracy down).

# %%
Pb, tbb, _ = oof_run(lgb(class_weight="balanced"), Xt, yt, cv, feats_final)
rec0 = confusion(yt, pred, normalize=True).diagonal() * 100; rec1 = confusion(yt, Pb.argmax(1), normalize=True).diagonal() * 100
fig, ax = plt.subplots(figsize=(9, 4)); xx = np.arange(7)
ax.bar(xx - .2, rec0, .4, label="no weighting", color="#4c78a8"); ax.bar(xx + .2, rec1, .4, label="balanced weights", color="#f58518"); ax.set_xticks(xx); ax.set_xticklabels(CLASSES, rotation=20, ha="right"); ax.set_ylabel("recall (% of the type found)"); ax.legend()
da, dm = (tbb.accuracy.mean() - tb.accuracy.mean()) * 100, (tbb.macro_f1.mean() - tb.macro_f1.mean()) * 100
rep.fig(fig, "class_weights", f"Balanced weights change accuracy by {da:+.2f} points and macro F1 by {dm:+.2f} points. The biggest recall change is for {CLASSES[int(np.abs(rec1-rec0).argmax())]} ({rec0[int(np.abs(rec1-rec0).argmax())]:.0f}% to {rec1[int(np.abs(rec1-rec0).argmax())]:.0f}%).", "6. Look-alike types and class merging")
vd("G6", "Balanced weights raise macro F1 and lower accuracy.", bool(dm > 0 and da < 0), f"Macro F1 {dm:+.2f}, accuracy {da:+.2f} points.")
use_w = bool(dm > 0.2 and da > -0.5)
rep.result("class weights used", "balanced" if use_w else "none")

# %% [markdown]
# ## 8. Tuning the winner
# **How:** a small random search of 8 settings of LightGBM (number of leaves per tree, learning rate, number of trees, minimum cells per leaf, share of columns tried per tree), each scored on the same three block folds. The default is included so I can see what tuning buys.

# %%
space = {"num_leaves": [15, 31, 63, 127, 255], "learning_rate": [.03, .06, .1, .2], "n_estimators": [100, 200, 350], "min_child_samples": [5, 20, 50], "colsample_bytree": [.5, .8, 1.0]}
rs = np.random.RandomState(SEED)
cands = [{"num_leaves": 63, "learning_rate": .1, "n_estimators": 150, "min_child_samples": 20, "colsample_bytree": 1.0}] + [{k: v[rs.randint(len(v))] for k, v in space.items()} for _ in range(7 if not SMOKE else 3)]
wk = {"class_weight": "balanced"} if use_w else {}
tr_rows = []
with stage("tuning", 1500 if not SMOKE else 400):
    for i, c in enumerate(cands):
        _, t, sec = oof_run(lgb(**{**wk, **c}), Xt, yt, cv, feats_final)
        tr_rows.append({**c, "accuracy": t.accuracy.mean() * 100, "macro_f1": t.macro_f1.mean() * 100, "seconds": sec, "default": i == 0})
tn = pd.DataFrame(tr_rows)
best = tn.sort_values("macro_f1", ascending=False).iloc[0]
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.2))
ax[0].scatter(tn.seconds, tn.macro_f1, c=np.where(tn["default"], "#f58518", "#4c78a8"), s=70); ax[0].scatter(best.seconds, best.macro_f1, s=200, facecolors="none", edgecolors="k")
ax[0].set_xlabel("seconds for 3 folds"); ax[0].set_ylabel("macro F1 (%)"); ax[0].set_title("Orange = default settings, ringed = chosen")
sns.stripplot(data=tn, x="num_leaves", y="macro_f1", hue="learning_rate", palette="viridis", ax=ax[1], size=9); ax[1].set_xlabel("leaves per tree"); ax[1].set_ylabel("macro F1 (%)"); ax[1].legend(title="learning rate", fontsize=7)
dflt = tn[tn["default"]].iloc[0]
rep.fig(fig, "tuning_search", f"Default settings score {dflt.macro_f1:.1f}% macro F1 ({dflt.accuracy:.1f}% accuracy). The best of {len(tn)} settings scores {best.macro_f1:.1f}% ({best.accuracy:.1f}%): {int(best.num_leaves)} leaves, learning rate {best.learning_rate}, {int(best.n_estimators)} trees. Tuning gained {best.macro_f1-dflt.macro_f1:+.2f} macro-F1 points on a spread of {tn.macro_f1.std():.2f} across settings.", "7. Tuning and learning curve")
params = {"num_leaves": int(best.num_leaves), "learning_rate": float(best.learning_rate), "n_estimators": int(best.n_estimators), "min_child_samples": int(best.min_child_samples), "colsample_bytree": float(best.colsample_bytree)}
rep.result("tuned LightGBM settings", json.dumps(params)); rep.result("tuned macro F1 on block folds (%)", round(float(best.macro_f1), 2)); rep.result("tuned accuracy on block folds (%)", round(float(best.accuracy), 2))
rep.result("tuning sample size", int(len(ti)))
(CACHE / "best.json").write_text(json.dumps({"params": params, "features": feats_final, "class_weight": "balanced" if use_w else None}))
tn.round(3)

# %% [markdown]
# ## 9. Does more data still help?
# **How:** train on a growing share of each training part and score the same test blocks. If the curve is still climbing, a bigger training set in notebook 03 is worth the time.

# %%
fr = [.1, .2, .4, .7, 1.0]
final = lgb(**{**wk, **params})
lc = []
for f in fr:
    for fi, (a, b) in enumerate(cv):
        sub = np.random.RandomState(SEED + fi).choice(a, int(len(a) * f), replace=False)
        m = clone(final).fit(Xt.iloc[sub][feats_final], yt[sub]); p = m.predict_proba(Xt.iloc[b][feats_final])
        lc.append({"share": f, "rows": len(sub), "fold": fi, "acc": accuracy_score(yt[b], m.classes_[p.argmax(1)]) * 100, "train_acc": accuracy_score(yt[sub], m.predict(Xt.iloc[sub][feats_final])) * 100})
lc = pd.DataFrame(lc); g_ = lc.groupby("share")[["acc", "train_acc"]].agg(["mean", "std"]); rows_ = lc.groupby("share").rows.mean().round().astype(int); g_.index = rows_.values
fig, ax = plt.subplots(figsize=(7.5, 4.2)); ax.errorbar(g_.index, g_[("acc", "mean")], g_[("acc", "std")], marker="o", label="unseen blocks", capsize=3); ax.plot(g_.index, g_[("train_acc", "mean")], marker="s", label="training cells")
ax.set_xscale("log"); ax.set_xlabel("training cells (log scale)"); ax.set_ylabel("accuracy (%)"); ax.legend()
last, prev = g_[("acc", "mean")].iloc[-1], g_[("acc", "mean")].iloc[-2]
rep.fig(fig, "learning_curve", f"From {g_.index[0]:,} to {g_.index[-1]:,} training cells, accuracy on unseen blocks goes {g_[('acc','mean')].iloc[0]:.1f}% to {last:.1f}%. The last step ({g_.index[-2]:,} to {g_.index[-1]:,} cells) adds {last-prev:+.2f} points. Training accuracy is {g_[('train_acc','mean')].iloc[-1]:.1f}%, a gap of {g_[('train_acc','mean')].iloc[-1]-last:.1f} points to the unseen score.", "7. Tuning and learning curve")
vd("G7", "Going from 70% to 100% of the training cells lifts accuracy by at least 0.5 points.", last - prev >= .5, f"The last step adds {last-prev:+.2f} points.")
rep.result("learning curve last step gain (points)", round(float(last - prev), 3))

# %% [markdown]
# ## 10. One type at a time, for the tuned model
# **How:** out-of-fold probabilities from the tuned model. For each type: how well does the score rank cells of that type above the others (AUC, 0.5 is a coin flip), and how pure is the top of the list (average precision)?

# %%
Pf, tf, _ = oof_run(final, Xt, yt, cv, feats_final)
auc = [roc_auc_score(yt == k, Pf[:, k]) for k in range(7)]; ap = [average_precision_score(yt == k, Pf[:, k]) for k in range(7)]
sz = np.bincount(yt, minlength=7) / len(yt) * 100
fig, ax = plt.subplots(1, 2, figsize=(12.5, 4))
xx = np.arange(7); ax[0].bar(xx - .2, auc, .4, label="AUC", color="#4c78a8"); ax[0].bar(xx + .2, ap, .4, label="average precision", color="#54a24b"); ax[0].set_xticks(xx); ax[0].set_xticklabels(CLASSES, rotation=25, ha="right", fontsize=8); ax[0].set_ylim(0, 1.2); ax[0].legend(fontsize=8, loc="upper center", ncol=2)
f1k = f1_score(yt, Pf.argmax(1), average=None, labels=range(7)); ax[1].scatter(sz, f1k * 100, s=80, c=COLORS)
for k in range(7): ax[1].annotate(CLASSES[k], (sz[k], f1k[k] * 100), fontsize=7, xytext=(4, 4), textcoords="offset points")
ax[1].set_xscale("log"); ax[1].set_xlabel("type's share of cells (%, log scale)"); ax[1].set_ylabel("F1 (%)")
rep.fig(fig, "one_vs_rest_scores", f"AUC runs {min(auc):.3f} ({CLASSES[int(np.argmin(auc))]}) to {max(auc):.3f}. Average precision is lowest for {CLASSES[int(np.argmin(ap))]} ({min(ap):.2f}). Right panel: F1 against type size has rank correlation {pd.Series(sz).corr(pd.Series(f1k), method='spearman'):+.2f}.", "8. One type at a time")
rep.result("block-fold accuracy, tuned (%)", round(float(tf.accuracy.mean() * 100), 2)); rep.result("block-fold macro F1, tuned (%)", round(float(tf.macro_f1.mean() * 100), 2))

# %%
cmx = confusion(yt, Pf.argmax(1), normalize=True)
order_c = np.argsort(np.diag(cmx))
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.bar([CLASSES[i] for i in order_c], np.diag(cmx)[order_c] * 100, color=[COLORS[i] for i in order_c]); ax.set_ylabel("recall (%)"); plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
prec = [((Pf.argmax(1) == k) & (yt == k)).sum() / max((Pf.argmax(1) == k).sum(), 1) * 100 for k in range(7)]
ax.plot([CLASSES[i] for i in order_c], [prec[i] for i in order_c], "ko", label="precision"); ax.legend()
rep.fig(fig, "recall_precision_by_type", f"Weakest recall: {CLASSES[order_c[0]]} at {np.diag(cmx)[order_c[0]]*100:.0f}% (precision {prec[order_c[0]]:.0f}%). Strongest: {CLASSES[order_c[-1]]} at {np.diag(cmx)[order_c[-1]]*100:.0f}%. Bars are recall, dots are precision, both on unseen blocks.", "8. One type at a time")

# %%
fig, ax = plt.subplots(figsize=(9.5, 4.8)); ax.axis("off")
cellText = [[t, h[:70] + ("..." if len(h) > 70 else ""), "RIGHT" if ok else "WRONG"] for t, h, ok in scorecard]
tb_ = ax.table(cellText=cellText, colLabels=["", "Guess", "Verdict"], loc="center", cellLoc="left", colWidths=[.07, .78, .15]); tb_.auto_set_font_size(False); tb_.set_fontsize(8); tb_.scale(1, 1.5)
for i, (_, _, ok) in enumerate(scorecard, 1): tb_[i, 2].set_facecolor("#cfe8d0" if ok else "#f4cccc")
nr = sum(ok for *_, ok in scorecard)
rep.fig(fig, "model_guess_scorecard", f"{nr} of {len(scorecard)} guesses in this notebook were right; wrong ones: {', '.join(t for t, _, ok in scorecard if not ok) or 'none'}.", "9. Scorecard")
rep.result("model-notebook guesses right", f"{nr} of {len(scorecard)}")

# %% [markdown]
# ## What I take into notebook 03
# 1. Final model: LightGBM with the settings saved in `data/cache/best.json` (printed above), trained on a much larger share of development cells.
# 2. Rivals on the exam: the elevation rule, logistic regression, kNN and a random forest.
# 3. The exam gets opened **once**. Everything there (scores, ranges, calibration, subgroups, mistakes, explanations) is for the model chosen here.

# %%
print("figures so far:", rep.count()); print(open(CACHE / "best.json").read())
