# %% [markdown]
# # Part 2: what each check catches, and whether combining them helps
#
# The unit here is **one region in one simulated election**. In about half of the regions a random 5% to 50% of stations are tampered with
# in one of three ways (the label and the share come from the stations that really changed): extra ballots for the leader (**stuff**), votes moved from others to the leader (**switch**), or results written up to
# round targets (**round**). The fourth way, small mixed tampering with no targets (**careful**), is kept for the final exam.
# Only the non-exam regions are used here. Honest training worlds are W0 to W3.
#
# Scoring rule used everywhere: set the alarm level so that 5% of honest regions are flagged (**false alarm rate**), then count the share
# of tampered regions that are flagged (**detection rate**). AUC is the chance that a tampered region gets a higher score than an honest one.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, lightgbm as lgb
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, roc_curve
from reportkit import Report
from lib import *
from evalkit import *
rep = Report(PROJ)
S = "3. Power of each check"
d = load()
W = Worlds(d)
dev_regions = sorted(d.g[~d.exam].unique())
TRAIN_WORLDS, KINDS = ["W0", "W1", "W2", "W3"], ["stuff", "switch", "round"]
t0 = time.time()
ex = region_examples(W, np.random.default_rng(1), TRAIN_WORLDS, KINDS, 96, dev_regions)
ex.to_parquet(PROJ / "data" / "examples_dev.parquet")
print(f"{time.time() - t0:.0f}s", ex.shape, "tampered share", ex.tampered.mean().round(2))
y = ex.tampered.values

# %%
thr = {k: float(np.quantile(ex[k][y == 0], .95)) for k in NAMES}
single = pd.DataFrame({"auc": {k: roc_auc_score(y, ex[k]) for k in NAMES},
                       "textbook false alarm": {k: (ex[k][y == 0] > DETECTORS[k][1]).mean() for k in NAMES},
                       "textbook detection": {k: (ex[k][y == 1] > DETECTORS[k][1]).mean() for k in NAMES},
                       "detection at 5%": {k: (ex[k][y == 1] > thr[k]).mean() for k in NAMES},
                       "textbook threshold": {k: DETECTORS[k][1] for k in NAMES}, "calibrated threshold": thr})
single.round(3)

# %%
lab = [DETECTORS[k][0] for k in NAMES]
fig, ax = plt.subplots(figsize=(10, 4.6))
yy = np.arange(len(NAMES))
ax.barh(yy - .2, single["textbook false alarm"] * 100, height=.4, color="#c0504d", label="honest regions flagged")
ax.barh(yy + .2, single["textbook detection"] * 100, height=.4, color="#3f6274", label="tampered regions flagged")
ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("%, textbook thresholds"); ax.legend(fontsize=8)
gap = single["textbook detection"] - single["textbook false alarm"]
rep.fig(fig, "textbook_catch_vs_alarm", f"With textbook thresholds the widest gap between catching and crying wolf is {DETECTORS[gap.idxmax()][0]} ({single['textbook detection'][gap.idxmax()]:.0%} caught, {single['textbook false alarm'][gap.idxmax()]:.0%} false alarms); the narrowest is {DETECTORS[gap.idxmin()][0]} ({single['textbook detection'][gap.idxmin()]:.0%} and {single['textbook false alarm'][gap.idxmin()]:.0%}).", S)

# %%
fig, ax = plt.subplots(figsize=(6.8, 5.6))
for k in NAMES:
    f_, t_, _ = roc_curve(y, ex[k]); ax.plot(f_, t_, label=f"{DETECTORS[k][0].split(' (')[0]} {single.auc[k]:.2f}", lw=1.3)
ax.plot([0, 1], [0, 1], color="grey", ls=":"); ax.axvline(.05, color="black", lw=.8, ls="--"); ax.set_xlabel("false alarm rate"); ax.set_ylabel("detection rate"); ax.legend(fontsize=7, title="AUC", loc="lower right")
rep.fig(fig, "roc_single_checks", f"No single check separates tampered from honest regions well across these worlds: AUC runs from {single.auc.min():.2f} to {single.auc.max():.2f} (0.50 is a coin toss).", S)
rep.result("best single check", DETECTORS[single["detection at 5%"].idxmax()][0]); rep.result("best single detection at 5%", float(single["detection at 5%"].max()))

# %%
fig, ax = plt.subplots(figsize=(10, 4))
rat = pd.DataFrame({"textbook": single["textbook threshold"], "needed for 5% false alarms": single["calibrated threshold"]})
ax.scatter(rat.textbook, yy, color="#c0504d", label="textbook"); ax.scatter(rat["needed for 5% false alarms"], yy, color="#3f6274", label="needed for 5% false alarms")
for i, k in enumerate(NAMES): ax.plot(rat.loc[k].values, [i, i], color="grey", lw=.8)
ax.set_xscale("symlog", linthresh=.01); ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("threshold (each check in its own units, log scale)"); ax.legend(fontsize=8)
rep.fig(fig, "threshold_gap", "Thresholds that give 5% false alarms on honest regions sit " + ("above the textbook ones for " + str(int((rat.iloc[:, 1] > rat.iloc[:, 0]).sum())) + " of " + str(len(NAMES)) + " checks") + f"; for the integer Monte Carlo rule it is {thr['int_mc']:.1f} against 1.6, and for correlation {thr['corr']:.1f} against 1.6.", S)

# %%
bins = [0, .1, .2, .3, .4, .5]; mids = [7.5, 15, 25, 35, 45]
def power(kind, k):
    m = ex.kind == kind
    return [(ex[k][m & (ex.frac > lo) & (ex.frac <= hi)] > thr[k]).mean() for lo, hi in zip(bins[:-1], bins[1:])]
for kind in KINDS:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    P = {k: power(kind, k) for k in NAMES}
    for k in NAMES: ax.plot(mids, np.array(P[k]) * 100, marker="o", label=DETECTORS[k][0].split(" (")[0])
    ax.axhline(5, color="black", ls="--", lw=.8); ax.set_xlabel("share of the region's stations tampered, %"); ax.set_ylabel("% of tampered regions flagged"); ax.set_ylim(0, 102); ax.legend(fontsize=7, ncol=2)
    best = max(NAMES, key=lambda k: P[k][-1]); low = max(P[k][0] for k in NAMES)
    rep.fig(fig, f"power_{kind}", f"Tampering by {TAMPERS[kind]}, every check set to 5% false alarms. At 40 to 50% of stations the best is {DETECTORS[best][0]} with {P[best][-1]:.0%}; with up to 10% changed the best of any check catches {low:.0%}.", S)

# %%
tab = pd.DataFrame({kind: {k: (ex[k][ex.kind == kind] > thr[k]).mean() for k in NAMES} for kind in KINDS})
fig, ax = plt.subplots(figsize=(7.5, 4.6))
ax.imshow(tab.values * 100, cmap="Blues", vmin=0, vmax=100, aspect="auto"); ax.grid(False)
ax.set_xticks(range(3)); ax.set_xticklabels(KINDS); ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=8)
for i in range(len(NAMES)):
    for j in range(3): ax.text(j, i, f"{tab.values[i, j] * 100:.0f}", ha="center", va="center", fontsize=8, color="white" if tab.values[i, j] > .6 else "black")
blind = [DETECTORS[k][0].split(" (")[0] for k in NAMES if tab.loc[k].max() < .15]
rep.fig(fig, "power_by_kind", f"Detection rate by type of tampering (5% false alarms). The Monte Carlo integer check sees round targets ({tab['round']['int_mc']:.0%}) and nearly misses stuffing ({tab['stuff']['int_mc']:.0%}). Checks that never pass 15%: {', '.join(blind) or 'none'}.", S)

# %% [markdown]
# ### A catch in my own planting rule
# Stuffing cannot push a station past 100% turnout, so busy stations hit exactly 100%. That is a whole number, and the flat 10% integer rule
# reacts to it. The figure measures how often this happens, so the stuffing results can be read with it in mind.

# %%
r_ = np.random.default_rng(3)
b0, v0 = W.sample(r_, "W3")
b1, v1 = tamper(r_, "stuff", W.reg, b0, v0, np.ones(len(b0), bool))
full0, full1 = float((b0 == W.reg).mean()), float((b1 == W.reg).mean())
fig, ax = plt.subplots(figsize=(6.5, 3))
ax.bar(["honest (W3)", "after stuffing"], [full0 * 100, full1 * 100], color=["#9db4c0", "#c0504d"]); ax.set_ylabel("% of stations at exactly 100% turnout")
for i, v in enumerate([full0, full1]): ax.text(i, v * 100, f"{v:.1%}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "stuffing_hits_the_cap", f"Stuffing raises the share of stations at exactly 100% turnout from {full0:.1%} to {full1:.1%}. The flat integer rule counts those as round results, which explains part of its success on stuffing.", S)
rep.result("stuffed stations at 100% turnout", full1)

# %% [markdown]
# ## Baselines, then models
# Baseline 1: "flag if any textbook rule fires". Baseline 2: the single best check at its 5% level. Then three models on the same
# eight numbers plus station count and station size. **Validation:** 3 folds that split by region, so a model is scored on regions it never saw.

# %%
S = "4. Combining the checks"
folds = list(GroupKFold(3).split(ex, y, ex.region))
def oof(make, cols=FEATURES):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = make().fit(ex[cols].iloc[tr], y[tr]).predict_proba(ex[cols].iloc[te])[:, 1]
    return p
MODELS = {"logistic regression": lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
          "random forest": lambda: RandomForestClassifier(150, min_samples_leaf=5, n_jobs=1, random_state=0),
          "boosted trees": lambda: lgb.LGBMClassifier(n_estimators=200, num_leaves=15, learning_rate=.03, min_child_samples=40, n_jobs=1, verbose=-1, random_state=0)}
P = {name: oof(m) for name, m in MODELS.items()}
score = {name: (roc_auc_score(y, p), det_at(y, p)) for name, p in P.items()}
anyrule = fires(ex).any(axis=1).values
score = {"any textbook rule": (roc_auc_score(y, anyrule), float(anyrule[y == 1].mean())), "best single check": (single.auc.max(), single["detection at 5%"].max()), **score}
res = pd.DataFrame(score, index=["auc", "detection"]).T
res["false alarm"] = [float(anyrule[y == 0].mean())] + [.05] * (len(res) - 1)
res.round(3)

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
for ax, col, title in zip(axs, ["auc", "detection", "false alarm"], ["AUC", "detection rate", "false alarm rate"]):
    ax.barh(res.index, res[col], color=["#bbbbbb", "#9db4c0", "#3f6274", "#3f6274", "#3f6274"]); ax.set_title(title, fontsize=10); ax.set_xlim(0, 1.1); ax.invert_yaxis()
    for i, v in enumerate(res[col]): ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
best_model = res.detection.iloc[2:].idxmax()
rep.fig(fig, "model_ladder", f"'Any rule fires' catches {res.detection.iloc[0]:.0%} of tampered regions and also flags {res['false alarm'].iloc[0]:.0%} of honest ones. At 5% false alarms the best single check catches {res.detection.iloc[1]:.0%} and {best_model} catches {res.detection[best_model]:.0%}.", S)
rep.result("any textbook rule, false alarm (dev)", float(res['false alarm'].iloc[0])); rep.result("any textbook rule, detection (dev)", float(res.detection.iloc[0]))
for n in MODELS: rep.result(f"dev detection at 5%, {n}", float(res.detection[n])); rep.result(f"dev AUC, {n}", float(res.auc[n]))
rep.result("chosen model", best_model)

# %%
per = pd.DataFrame({n: [det_at(y[te], p[te]) for _, te in folds] for n, p in P.items()})
fig, ax = plt.subplots(figsize=(8, 3))
for i, n in enumerate(per): ax.scatter(per[n], [i] * 3, color="#3f6274")
ax.set_yticks(range(3)); ax.set_yticklabels(per.columns); ax.set_xlabel("detection rate at 5% false alarms, one dot per fold of regions")
rep.fig(fig, "fold_spread", f"Across the three folds of regions the spread within one model is up to {(per.max() - per.min()).max() * 100:.1f} points and the gap between the best and worst model on average is {(per.mean().max() - per.mean().min()) * 100:.1f} points.", S)

# %%
grid = []
for leaves in (7, 15, 31):
    for lr in (.01, .03, .1):
        p = oof(lambda: lgb.LGBMClassifier(n_estimators=200, num_leaves=leaves, learning_rate=lr, min_child_samples=40, n_jobs=1, verbose=-1, random_state=0))
        grid.append((leaves, lr, det_at(y, p)))
gr = pd.DataFrame(grid, columns=["leaves", "rate", "det"]).pivot(index="leaves", columns="rate", values="det")
fig, ax = plt.subplots(figsize=(5.5, 3.6))
ax.imshow(gr.values, cmap="Blues"); ax.grid(False); ax.set_xticks(range(3)); ax.set_xticklabels(gr.columns); ax.set_yticks(range(3)); ax.set_yticklabels(gr.index); ax.set_xlabel("learning rate"); ax.set_ylabel("leaves per tree")
for i in range(3):
    for j in range(3): ax.text(j, i, f"{gr.values[i, j]:.3f}", ha="center", va="center", fontsize=8, color="white" if gr.values[i, j] > gr.values.mean() else "black")
rep.fig(fig, "tuning_grid", f"Nine settings of the boosted model give detection from {gr.values.min():.1%} to {gr.values.max():.1%}, so tuning moves little. The setting used (15 leaves, 0.03) scores {gr.loc[15, .03]:.1%}.", S)

# %%
base = det_at(y, P[best_model])
drop = pd.Series({DETECTORS.get(k, (k,))[0]: base - det_at(y, oof(MODELS[best_model], [c for c in FEATURES if c != k])) for k in FEATURES}).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.barh(drop.index, drop.values * 100, color="#3f6274"); ax.invert_yaxis(); ax.set_xlabel("detection lost when removed, points")
rep.fig(fig, "drop_one_feature", f"Removing one input at a time from the {best_model}, the largest loss is {drop.iloc[0]*100:.1f} points ({drop.index[0]}), so the checks carry overlapping information.", S)

# %%
rs = np.random.default_rng(0)
sizes, curve = [500, 1000, 2000, len(folds[0][0])], []
for n in sizes:
    p = np.zeros(len(y))
    for tr, te in folds:
        sub = rs.choice(tr, min(n, len(tr)), replace=False)
        p[te] = MODELS[best_model]().fit(ex[FEATURES].iloc[sub], y[sub]).predict_proba(ex[FEATURES].iloc[te])[:, 1]
    curve.append(det_at(y, p))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(sizes, np.array(curve) * 100, marker="o", color="#3f6274"); ax.set_xscale("log"); ax.set_xlabel("simulated regions used for training"); ax.set_ylabel("detection at 5% false alarms, %")
rep.fig(fig, "learning_curve", f"Detection of the {best_model} goes from {curve[0]:.0%} with 500 training regions to {curve[-1]:.0%} with {sizes[-1]:,}; the last step changes it by {(curve[-1] - curve[-2]) * 100:+.1f} points, from one random draw per size.", S)

# %%
cross = {}
for w in TRAIN_WORLDS:
    m = MODELS[best_model]().fit(ex[FEATURES][ex.world != w], y[ex.world != w])
    s_, yy_ = m.predict_proba(ex[FEATURES][ex.world == w])[:, 1], y[ex.world == w]
    tr_w = ex[ex.world != w].reset_index(drop=True)          # alarm level comes from practice folds that never saw world w
    p_w = np.zeros(len(tr_w))
    for a_, b_ in GroupKFold(3).split(tr_w, tr_w.tampered, tr_w.region):
        p_w[b_] = MODELS[best_model]().fit(tr_w[FEATURES].iloc[a_], tr_w.tampered.iloc[a_]).predict_proba(tr_w[FEATURES].iloc[b_])[:, 1]
    t_ = threshold(tr_w.tampered, p_w)
    cross[w] = ((s_[yy_ == 0] > t_).mean(), (s_[yy_ == 1] > t_).mean())
cr = pd.DataFrame(cross, index=["false alarm", "detection"]).T
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(4)
ax.bar(x - .2, cr["false alarm"] * 100, .4, color="#c0504d", label="false alarm"); ax.bar(x + .2, cr.detection * 100, .4, color="#3f6274", label="detection"); ax.axhline(5, color="black", ls="--", lw=.8)
ax.set_xticks(x); ax.set_xticklabels([f"tested on {w}\ntrained without it" for w in cr.index], fontsize=8); ax.set_ylabel("%"); ax.legend(fontsize=8)
rep.fig(fig, "leave_one_world_out", f"If the real world is a kind the model never saw, the promised 5% false alarm rate moves: {', '.join(f'{w} {v:.0%}' for w, v in cr['false alarm'].items())}.", S)
rep.result("leave-one-world-out worst false alarm", float(cr["false alarm"].max()))
