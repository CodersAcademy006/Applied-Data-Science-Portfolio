# ---
# jupyter:
#   kernelspec:
#     display_name: adsp
#     language: python
#     name: adsp
# ---

# %% [markdown]
# # 02. Baselines, models and the matching ladder
#
# 20% of applications were set aside as the exam (a fixed random draw). Everything here uses the other 80%.
# Two tools: a model that predicts denial from the recorded columns, and the matching ladder that is the
# point of the study.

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
import lightgbm as lgb
from sklearn.model_selection import KFold, GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, log_loss
from models import CAT, NUM, features, lgbm

d = hmda.load("dev")
y = d.denied.to_numpy()
X = features(d)
sub = np.random.default_rng(1).choice(len(d), 80_000, replace=False)
folds = list(KFold(3, shuffle=True, random_state=1).split(sub))
print(len(d), y.mean())

# %% [markdown]
# ## Baselines
# The simple rule first: guess the denial rate of the same purpose and loan type. Then logistic regression, then boosted trees.
# Race, ethnicity and sex are never inputs.

# %%
def cv(fit_predict, splits, idx=sub):
    a, l = [], []
    for tr, te in splits:
        p = fit_predict(idx[tr], idx[te])
        a.append(roc_auc_score(y[idx[te]], p)); l.append(log_loss(y[idx[te]], np.clip(p, 1e-6, 1 - 1e-6)))
    return np.mean(a), np.mean(l), np.std(a)

def rate_rule(tr, te):
    t = d.iloc[tr].groupby(["purpose", "loan_type"]).denied.mean()
    return d.iloc[te][["purpose", "loan_type"]].join(t, on=["purpose", "loan_type"]).denied.fillna(y[tr].mean()).to_numpy()

def logit(tr, te):
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CAT), ("n", StandardScaler(), NUM)])
    Z = d[CAT].astype(str).join(np.log1p(d[NUM].clip(lower=0)).fillna(0))
    m = make_pipeline(ct, LogisticRegression(C=1, max_iter=300))
    m.fit(Z.iloc[tr], y[tr]); return m.predict_proba(Z.iloc[te])[:, 1]

def trees(tr, te, cols=None, **kw):
    cols = cols or list(X.columns)
    m = lgbm(**kw).fit(X.iloc[tr][cols], y[tr]); return m.predict_proba(X.iloc[te][cols])[:, 1]

base = lambda tr, te: np.full(len(te), y[tr].mean())
res = pd.DataFrame({k: cv(f, folds) for k, f in [("same rate for all", base), ("rate by purpose and type", rate_rule), ("logistic regression", logit), ("boosted trees", trees)]}, index=["auc", "logloss", "sd"]).T
res

# %%
rep.fig(barh(res.auc, "AUC (0.5 is a coin flip)", "Baselines on 3 folds", BLUE, "{:.3f}"), "baseline_auc",
        f"AUC goes from {res.auc.iloc[1]:.3f} for the two-column rule to {res.auc.iloc[2]:.3f} for logistic regression and {res.auc.iloc[3]:.3f} for trees.", "7. Models")
rep.fig(barh(res.logloss, "log loss (lower is better)", "Same models, probability error", ORANGE, "{:.3f}"), "baseline_logloss",
        f"Log loss falls from {res.logloss.iloc[0]:.3f} with no information to {res.logloss.iloc[-1]:.3f} with trees.", "7. Models")

# %% [markdown]
# ## Validation scheme
# A random split lets the model see other applications from the same lender. Holding whole lenders out shows
# what happens on a lender it has never met.

# %%
groups = d.lender.to_numpy()[sub]
gsplit = list(GroupKFold(3).split(sub, groups=groups))
v = pd.DataFrame({"random folds": cv(trees, folds), "unseen lenders": cv(trees, gsplit)}, index=["auc", "logloss", "sd"]).T
rep.fig(barh(v.auc, "AUC", "Random folds against unseen lenders", BLUE, "{:.3f}"), "cv_scheme",
        f"AUC drops from {v.auc.iloc[0]:.3f} to {v.auc.iloc[1]:.3f} on lenders the model never saw. Who the lender is carries part of the outcome.", "7. Models")
rep.result("cv auc random folds", float(v.auc.iloc[0])); rep.result("cv auc unseen lenders", float(v.auc.iloc[1]))

# %% [markdown]
# ## Which recorded things matter for prediction

# %%
blocks = {"loan kind": ["purpose", "loan_type", "property", "lien", "occupancy"], "money": ["income", "amount", "lti", "coapp"],
          "place": ["county", "tract_to_msamd_income", "minority_population"], "lender": ["lender"]}
alone = pd.Series({k: cv(lambda tr, te: trees(tr, te, c), folds)[0] for k, c in blocks.items()})
without = pd.Series({k: res.auc["boosted trees"] - cv(lambda tr, te: trees(tr, te, [x for x in X if x not in c]), folds)[0] for k, c in blocks.items()})
rep.fig(barh(alone.sort_values(ascending=False), "AUC using only this block", "Each block on its own", BLUE, "{:.3f}"), "block_alone",
        f"On its own the strongest block is {alone.idxmax()} (AUC {alone.max():.3f}); the weakest is {alone.idxmin()} ({alone.min():.3f}).", "7. Models")
rep.fig(barh(without.sort_values(ascending=False), "AUC lost when removed", "Removing one block", ORANGE, "{:.3f}"), "block_removed",
        f"Removing {without.idxmax()} costs the most ({without.max():.3f} AUC).", "7. Models")

# %% [markdown]
# ## Tuning and data size

# %%
grid = pd.DataFrame({lr: {lv: cv(lambda tr, te: trees(tr, te, num_leaves=lv, learning_rate=lr), folds)[1] for lv in [15, 31, 63]} for lr in [.03, .07, .15]})
grid.index.name = "leaves"
best_lv, best_lr = grid.stack().idxmin()
rep.fig(heat(grid, "Log loss by leaves (rows) and learning rate (columns)", "{:.4f}"), "tuning",
        f"Best: {best_lv} leaves at rate {best_lr} (log loss {grid.min().min():.4f}); the whole grid spans {grid.max().max()-grid.min().min():.4f}, so tuning matters little.", "7. Models")
rep.result("best leaves", int(best_lv)); rep.result("best learning rate", float(best_lr))

# %%
# a random test slice: the file is sorted by outcome, so the first rows would all look alike
te = np.random.default_rng(4).permutation(np.setdiff1d(np.arange(len(d)), sub))[:40_000]
pool = np.setdiff1d(np.arange(len(d)), te)
sizes = [5_000, 20_000, 80_000, len(pool)]
lc = []
for s in sizes:
    tr = np.random.default_rng(2).choice(pool, s, replace=False)
    lc.append(roc_auc_score(y[te], trees(tr, te, num_leaves=int(best_lv), learning_rate=float(best_lr))))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(sizes, lc, marker="o", color=BLUE); ax.set_xscale("log"); ax.set_xlabel("training rows (log)"); ax.set_ylabel("AUC"); ax.set_title("Learning curve")
rep.fig(fig, "learning_curve", f"AUC rises from {lc[0]:.3f} at {sizes[0]:,} rows to {lc[-1]:.3f} at {sizes[-1]:,}; going from 80,000 to all adds {lc[-1]-lc[-2]:+.3f}.", "7. Models")

# %% [markdown]
# ## The matching ladder
# Exact matching: a member of a group is compared only with White applicants who share every value in the
# cell (same purpose, same income band and so on). Each rung adds columns. A member with no White twin
# cannot be compared and drops out, so the share still matched is tracked next to every gap.

# %%
L = hmda.ladder(d)
steps = [s for s, _ in hmda.LADDER]
gap = 100 * L.pivot(index="rung", columns="group", values="gap")[GROUPS]
share = 100 * L.pivot(index="rung", columns="group", values="share")[GROUPS]
colors = dict(zip(GROUPS, [RED, ORANGE, BLUE, GREEN, GREY]))
fig, ax = plt.subplots(figsize=(9, 4.6))
for g in GROUPS:
    ax.plot(range(len(steps)), gap[g], marker="o", label=g, color=colors[g])
ax.axhline(0, color="black", lw=.8); ax.set_xticks(range(len(steps)), steps, rotation=25, ha="right"); ax.set_ylabel("gap to White (points)"); ax.legend(fontsize=8); ax.set_title("The gap as more of the file is matched")
rep.fig(fig, "ladder", "Gap in points from nothing matched to everything matched, on the 80% development rows: " + ", ".join(f"{g} {gap[g].iloc[0]:.1f} to {gap[g].iloc[-1]:.1f}" for g in GROUPS) + ".", "8. The matching ladder")

# %%
fig, ax = plt.subplots(figsize=(9, 4))
for g in GROUPS:
    ax.plot(range(len(steps)), share[g], marker="o", label=g, color=colors[g])
ax.set_xticks(range(len(steps)), steps, rotation=25, ha="right"); ax.set_ylabel("% of group still matched"); ax.legend(fontsize=8); ax.set_title("Price of matching: people lost")
rep.fig(fig, "ladder_share", f"On the 80% development rows, at the last rung {share.iloc[-1].min():.0f}% to {share.iloc[-1].max():.0f}% of each group still has a White twin.", "8. The matching ladder")

# %%
rep.fig(heat(gap.set_axis(steps), "Gap to White (points) by rung", "{:.1f}", "RdBu_r", center=True), "ladder_table",
        f"On the 80% development rows, Black: {gap.Black.iloc[0]:.1f} points raw, {gap.Black.iloc[-1]:.1f} after the last rung; Hispanic: {gap.Hispanic.iloc[0]:.1f} and {gap.Hispanic.iloc[-1]:.1f}.", "8. The matching ladder")

# %% [markdown]
# A shrinking gap could come from matching, or only from dropping the hard-to-match people. To separate
# the two, the raw gap is recomputed on just those who survive to the last rung.

# %%
last = hmda.cells(d, hmda.rung_cols(len(steps) - 1))
is_w = (d.group == "White").to_numpy()
rows = {}
for g in GROUPS:
    m = hmda.has_match(last, (d.group == g).to_numpy(), is_w)
    w_ok = hmda.has_match(last, is_w, (d.group == g).to_numpy())
    rows[g] = {"raw gap, everyone": gap[g].iloc[0], "raw gap, matchable only": 100 * (y[m].mean() - y[w_ok].mean()), "matched gap": gap[g].iloc[-1]}
S = pd.DataFrame(rows).T
ax = S.plot.barh(figsize=(8, 4.2), color=[GREY, ORANGE, BLUE]); ax.invert_yaxis(); ax.set_xlabel("points"); ax.set_title("Dropping people against holding columns fixed"); ax.legend(fontsize=8)
rep.fig(ax.figure, "selection_split", f"On the 80% development rows, Black: raw {S.iloc[0,0]:.1f}, raw among the matchable {S.iloc[0,1]:.1f}, matched {S.iloc[0,2]:.1f}. Part of the fall comes only from who can be matched.", "8. The matching ladder")

# %% [markdown]
# The order of the rungs decides who gets the credit. Here each block is added alone to nothing, and
# removed alone from everything.

# %%
full = hmda.rung_cols(len(steps) - 1)
parts = {s: c for s, c in hmda.BLOCKS.items() if c}
def gap_for(cols, g):
    return 100 * hmda.matched(hmda.cells(d, cols), y.astype(float), (d.group == g).to_numpy(), is_w)[2]
alone = pd.DataFrame({g: {k: gap_for(c, g) - gap[g].iloc[0] for k, c in parts.items()} for g in GROUPS})
drop = pd.DataFrame({g: {k: gap_for([x for x in full if x not in c], g) - gap[g].iloc[-1] for k, c in parts.items()} for g in GROUPS})
rep.fig(heat(alone, "Change in gap when only this block is matched", "{:+.1f}", "RdBu_r", center=True), "block_alone_gap",
        f"On the 80% development rows, alone, the block that lowers the Black gap most is '{alone.Black.idxmin()}' ({alone.Black.min():+.1f} points); for Hispanic applicants it is '{alone.Hispanic.idxmin()}' ({alone.Hispanic.min():+.1f}).", "8. The matching ladder")
rep.fig(heat(drop, "Change in gap when this block is left out of the full match", "{:+.1f}", "RdBu_r", center=True), "block_drop_gap",
        f"On the 80% development rows, leaving out '{drop.Black.abs().idxmax()}' moves the Black gap most ({drop.Black[drop.Black.abs().idxmax()]:+.1f} points). Leaving a column out is also a rehearsal for a column the file never had.", "8. The matching ladder")
rep.result("H2 lender moves gap (points, Black, leave out)", float(drop.Black["+ lender"]))
rep.result("H2 income moves gap (points, Black, leave out)", float(drop.Black["+ income"]))

# %% [markdown]
# Band width is a choice. Coarse bands keep more people and control less.

# %%
def rebanded(q_inc, q_amt):
    e = d.assign(income_band=hmda.qband(d.income, q_inc), amount_band=hmda.qband(d.amount, q_amt), lti_band=hmda.qband(d.lti, q_amt))
    c = hmda.cells(e, full)
    return {g: 100 * hmda.matched(c, y.astype(float), (e.group == g).to_numpy(), is_w)[2] for g in GROUPS}
B = pd.DataFrame({"coarse (3 and 3)": rebanded(3, 3), "used (10 and 8)": rebanded(10, 8), "fine (20 and 16)": rebanded(20, 16)}).T
rep.fig(heat(B, "Matched gap under three band widths", "{:.1f}"), "bandwidth",
        f"On the 80% development rows, the Black matched gap is {B.Black.min():.1f} to {B.Black.max():.1f} points across band choices, Hispanic {B.Hispanic.min():.1f} to {B.Hispanic.max():.1f}.", "9. Testing my own choices")

# %% [markdown]
# Balance check: after matching, the group and its twins should look alike on the recorded columns.

# %%
cols = {"income ($000)": d.income, "loan amount": d.amount, "loan / income": d.lti, "has co-applicant": d.coapp, "FHA loan": (d.loan_type == "FHA-insured").astype(float), "tract minority %": d.minority_population, "home purchase": (d.purpose == "Home purchase").astype(float)}
def balance(g):
    ig = (d.group == g).to_numpy()
    out = {}
    for k, v in cols.items():
        v = v.to_numpy(float).copy(); v[~np.isfinite(v)] = np.nan
        v = np.nan_to_num(v, nan=np.nanmedian(v))
        sd = np.sqrt((v[ig].var() + v[is_w].var()) / 2)
        before = (v[ig].mean() - v[is_w].mean()) / sd
        a, b, diff, _ = hmda.matched(last, v, ig, is_w)
        out[k] = (before, diff / sd)
    return pd.DataFrame(out, index=["before", "after"]).T
for g in ["Black", "Hispanic"]:
    t = balance(g)
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.scatter(t.before, t.index, color=GREY, label="before"); ax.scatter(t.after, t.index, color=BLUE, label="after matching")
    ax.axvline(0, color="black", lw=.8); ax.axvspan(-.1, .1, color=GREEN, alpha=.1); ax.set_xlabel("standardised difference to White"); ax.legend(); ax.set_title(f"Balance, {g}")
    rep.fig(fig, f"balance_{g}", f"{g}: largest difference goes from {t.before.abs().max():.2f} to {t.after.abs().max():.2f} standard deviations (under 0.1 is the usual mark for balanced).", "9. Testing my own choices")

# %% [markdown]
# ## Two other ways to get the same number
# All three describe the same people: the group members that have a White twin at the last rung. The others
# cannot be matched, so they are left out of the other two methods as well.
# Outcome model: train trees on White applicants only, then ask what they would predict for each group's
# files. Weighting: reweight White applicants until their columns look like the group's (a logistic model
# of group membership gives the weights).

# %%
Xm = X.copy()
white = np.flatnonzero(is_w)
est = {}
pred_white_model = np.empty(len(d))
for tr, te_ in KFold(3, shuffle=True, random_state=3).split(white):
    m = lgbm().fit(Xm.iloc[white[tr]], y[white[tr]])
    pred_white_model[white[te_]] = m.predict_proba(Xm.iloc[white[te_]])[:, 1]
m = lgbm().fit(Xm.iloc[white], y[white])
others = np.flatnonzero(~is_w)
pred_white_model[others] = m.predict_proba(Xm.iloc[others])[:, 1]
Z = d[CAT].astype(str).join(np.log1p(d[NUM].clip(lower=0)).fillna(0))
ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), CAT), ("n", StandardScaler(), NUM)])
Zt = ct.fit_transform(Z)
ess = {}
for g in GROUPS:
    ig = hmda.has_match(last, (d.group == g).to_numpy(), is_w)
    use = np.flatnonzero(ig | is_w)
    p = LogisticRegression(max_iter=200).fit(Zt[use], ig[use]).predict_proba(Zt[white])[:, 1]
    w = p / (1 - p)
    ess[g] = w.sum() ** 2 / (w ** 2).sum()
    est[g] = {"exact matching": gap[g].iloc[-1], "outcome model": 100 * (y[ig].mean() - pred_white_model[ig].mean()), "weighting": 100 * (y[ig].mean() - np.average(y[white], weights=w))}
E = pd.DataFrame(est).T
ax = E.plot.barh(figsize=(8, 4.4), color=[BLUE, ORANGE, GREEN]); ax.invert_yaxis(); ax.set_xlabel("adjusted gap (points)"); ax.set_title("Three estimators"); ax.legend(fontsize=8)
rep.fig(ax.figure, "estimators", "Adjusted gap for the matched applicants of the 80% development rows, lowest to highest of three methods: " + ", ".join(f"{g} {E.loc[g].min():.1f} to {E.loc[g].max():.1f}" for g in GROUPS) + ".", "9. Testing my own choices")
rep.fig(barh(pd.Series(ess), "effective number of White applicants", "What the weights leave to work with"), "weight_ess",
        f"Weighting behaves like a sample of {min(ess.values()):,.0f} to {max(ess.values()):,.0f} White applicants, so the weights are not dominated by a handful of rows.", "9. Testing my own choices")

