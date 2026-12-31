# %% [markdown]
# # ACS PUMS, part 2: predicting hourly pay, and checking what survey weights change
#
# **The task.** Predict a wage worker's log hourly pay from age, schooling, hours, weeks, job and place. (Log pay means a gap of 0.10 is roughly 10%.) A model like this answers "what would a typical person with this profile earn?", which is what a pay-benchmark tool does.
#
# **How I score it.** Three measures, all survey-weighted so they describe the whole state:
# * **Typical miss (MAE):** the average size of the gap between guess and truth, in log points.
# * **RMSE:** like MAE but big misses count more.
# * **Share of spread explained:** 0 means no better than guessing the average, 1 means perfect.
#
# **Validation that matches real use.** The tool would be used on people in households it never saw, so every fold keeps whole households together. A second check holds out whole PUMAs (areas), because a tool might be used in a new area.
#
# **Untouched exam.** 20% of households (a fixed hash of the household number) are set aside and not read here. Notebook 3 opens them once.
#
# **Speed.** Tuning uses a 15% sample, 3 folds and a small grid. Fitted models are cached.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from reportkit import Report, stage
from data import load_raw, split_exam, bucket, SMOKE
import survey as S
from plots import errbar
from features import prepare, wage_workers, FEATS_NUM, FEATS_CAT, FEATS_PROTECTED, GROUPS
from models import CellMean, WRidge, GBM, cv, fold_ids, wmetrics
rep = Report("/tmp/acs_smoke" if SMOKE else PROJ)
CACHE = rep.dir / "cache"; CACHE.mkdir(exist_ok=True)
w_all, _, _ = wage_workers(prepare(load_raw()))
dev, _exam_unseen = split_exam(w_all); del _exam_unseen
dev = dev.reset_index(drop=True)
y, wt = dev.y.to_numpy(), dev.PWGTP.to_numpy(float)
Wd = S.weights_matrix(dev); folds = fold_ids(dev.SERIALNO, 3)
FEATS = FEATS_NUM + FEATS_CAT
NT = 60 if SMOKE else 250
sample_mask = bucket(dev.SERIALNO.astype(str) + "s", 7) < (3 if SMOKE else 1)          # about 15% of households, used for tuning and ablations
print(f"development workers {len(dev):,}; tuning sample {int(sample_mask.sum()):,}")
SEC = "Model"

# %% [markdown]
# ## 1. The target

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); ax[0].hist(dev.hourly.clip(upper=120), bins=60, weights=wt, color="#4c78a8"); ax[0].set_xlabel("hourly wage, $ (120 = 120 or more)"); ax[0].set_ylabel("weighted workers"); ax[0].set_title("Hourly wage")
ax[1].hist(y, bins=60, weights=wt, color="#72b7b2"); ax[1].set_xlabel("log hourly wage"); ax[1].set_title("Log hourly wage (the target)")
sk = lambda v: np.average((v - np.average(v, weights=wt)) ** 3, weights=wt) / S.wvar(v, wt) ** 1.5
rep.fig(fig, "target", f"Raw hourly pay is stretched to the right (skew {sk(dev.hourly.to_numpy()):.2f}); in logs the skew is {sk(y):.2f}. I model the log so a miss of fixed size means the same percentage at low and high pay.", SEC)

# %% [markdown]
# ## 2. Dumb rules first
# **Why:** a model only matters if it beats a one-line rule. Each baseline is "predict the weighted average pay inside a group".

# %%
base_defs = {"everyone gets the average": [], "by education": ["educ"], "by occupation group": ["occ_group"], "by education x occupation group": ["educ", "occ_group"], "by detailed occupation": ["occ_detail"]}
bres = {}
for k, cols in base_defs.items():
    t, _ = cv(lambda c=cols: CellMean(c), dev, y, wt, folds); bres[k] = t
bt = pd.DataFrame({k: v.explained.reset_index(drop=True) for k, v in bres.items()}).T; bt["mean"] = bt.mean(1)
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(bt.index[::-1], bt["mean"][::-1], color="#bab0ac")
for i, (k, r) in enumerate(bt[::-1].iterrows()): ax.scatter(r.drop("mean"), [i] * (bt.shape[1] - 1), color="black", s=12, zorder=3)
ax.set_xlabel("share of pay spread explained (bars = mean of 3 folds, dots = each fold)"); ax.set_title("One-line baselines")
bb = bt["mean"].idxmax(); fcols = bt.drop(columns="mean")
rep.fig(fig, "baselines", f"The best one-line rule is '{bb}' with {bt.loc[bb, 'mean']:.3f} of the spread explained (folds from {fcols.loc[bb].min():.3f} to {fcols.loc[bb].max():.3f}). Education alone gives {bt.loc['by education', 'mean']:.3f}.", SEC)
rep.result("best baseline rule", bb); rep.result("best baseline, share explained (CV)", float(bt.loc[bb, "mean"]))

# %% [markdown]
# ## 3. Models
# * **Ridge:** a straight-line model with all categories one-hot coded and a small penalty. Easy to read, cannot learn interactions.
# * **Gradient boosting (LightGBM):** many small trees that learn curves and interactions.

# %%
zoo = {"Ridge": lambda: WRidge(FEATS_NUM, FEATS_CAT), "Boosting": lambda: GBM(FEATS, n_estimators=NT)}
mres, oof = {}, {}
for k, mk in zoo.items():
    with stage(f"cv {k}", 300): mres[k], oof[k] = cv(mk, dev, y, wt, folds)
mt = pd.DataFrame([(k, t.explained.mean(), t.explained.std(), t.mae.mean(), t.mae.std(), t.rmse.mean()) for k, t in mres.items()], columns=["model", "explained", "explained_sd", "mae", "mae_sd", "rmse"]); print(mt.round(4))
allm = pd.concat([pd.DataFrame({"model": [f"baseline: {bb}"], "explained": [bt.loc[bb, "mean"]], "explained_sd": [fcols.loc[bb].std()], "mae": [bres[bb].mae.mean()], "mae_sd": [bres[bb].mae.std()]}), mt], ignore_index=True)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.4), layout="constrained")
ax[0].barh(allm.model[::-1], allm.explained[::-1], xerr=allm.explained_sd[::-1], color="#4c78a8", capsize=3); ax[0].set_xlabel("share of spread explained")
ax[1].barh(allm.model[::-1], allm.mae[::-1], xerr=allm.mae_sd[::-1], color="#e45756", capsize=3); ax[1].set_xlabel("typical miss (MAE, log points)")
bm = mt.loc[mt.explained.idxmax()]; two = abs(mt.explained.iloc[0] - mt.explained.iloc[1])
rep.fig(fig, "model_comparison", f"{bm.model} explains {bm.explained:.3f} of the spread (sd {bm.explained_sd:.3f} over folds) with a typical miss of {bm.mae:.3f} log points, against {bt.loc[bb, 'mean']:.3f} for the best one-line rule. The gap between the two models is {two:.3f}, {'larger' if two > mt.explained_sd.max() else 'smaller'} than the fold-to-fold spread.", SEC)
rep.result("best model (CV)", bm.model); rep.result("CV share explained, best model", float(bm.explained)); rep.result("CV typical miss, best model (log points)", float(bm.mae))

# %% [markdown]
# ## 4. Does training with weights help?
# Scoring is always weighted (the whole-state view). Training with weights matches that goal; training without weights treats every row alike. Both use the same boosting settings.

# %%
with stage("unweighted training", 300): tu, oof_unw = cv(lambda: GBM(FEATS, n_estimators=NT), dev, y, wt, folds, weight_train=False)
tw = mres["Boosting"]
fig, ax = plt.subplots(figsize=(7, 3.4)); xs = np.arange(3)
for off, t, col, lab in ((-.2, tw, "#4c78a8", "trained with weights"), (.2, tu, "#f58518", "trained without weights")):
    ax.bar(xs + off, [t.explained.mean(), 1 - t.mae.mean(), 1 - t.rmse.mean()], .4, yerr=[t.explained.std(), t.mae.std(), t.rmse.std()], color=col, label=lab, capsize=3)
ax.set_xticks(xs); ax.set_xticklabels(["share explained", "1 - MAE", "1 - RMSE"]); ax.legend(); ax.set_ylim(0, 1); ax.set_title("Weighted scoring: weighted vs unweighted training")
dgap = tw.explained.mean() - tu.explained.mean(); fsd = max(tw.explained.std(), tu.explained.std())
rep.fig(fig, "weighted_training", f"Training with weights gives {tw.explained.mean():.3f} share explained and training without gives {tu.explained.mean():.3f}, a difference of {dgap:+.3f} against a fold spread of {fsd:.3f}. {'The difference is inside the fold spread, so both are about equal here.' if abs(dgap) < fsd else 'The difference is bigger than the fold spread.'}", SEC)
rep.result("weighted minus unweighted training, share explained", float(dgap))
unw_view = [wmetrics(y[folds == f], oof["Boosting"][folds == f], np.ones((folds == f).sum()))["mae"] for f in range(3)]
rep.result("typical miss with no weights in scoring (log points)", float(np.mean(unw_view)))

# %% [markdown]
# ## 5. Tuning on a 15% sample

# %%
Xs, ys, ws, fs = dev[sample_mask].reset_index(drop=True), y[sample_mask], wt[sample_mask], folds[sample_mask]
grid = [(nl, lr) for nl in ((8, 31) if not SMOKE else (8, 15)) for lr in (0.03, 0.06, 0.1)]
gr = []
for nl, lr in grid:
    t, _ = cv(lambda nl=nl, lr=lr: GBM(FEATS, n_estimators=NT, num_leaves=nl, learning_rate=lr), Xs, ys, ws, fs); gr.append((nl, lr, t.explained.mean(), t.explained.std()))
gdf = pd.DataFrame(gr, columns=["leaves", "lr", "explained", "sd"]); pv = gdf.pivot(index="leaves", columns="lr", values="explained")
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.imshow(pv.to_numpy(), cmap="viridis", aspect="auto"); ax.set_xticks(range(pv.shape[1])); ax.set_xticklabels(pv.columns); ax.set_yticks(range(pv.shape[0])); ax.set_yticklabels(pv.index); ax.set_xlabel("learning rate"); ax.set_ylabel("leaves per tree"); ax.grid(False)
for i in range(pv.shape[0]):
    for j in range(pv.shape[1]): ax.text(j, i, f"{pv.iloc[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
best = gdf.loc[gdf.explained.idxmax()]; spread = gdf.explained.max() - gdf.explained.min()
ax.set_title("Tuning grid (share explained, 15% sample)")
rep.fig(fig, "tuning_grid", f"Best setting on the sample: {int(best.leaves)} leaves and learning rate {best.lr} with {best.explained:.3f}. The best and worst settings differ by {spread:.3f}, {'less' if spread < best.sd else 'more'} than the fold spread of {best.sd:.3f}, so {'tuning matters little here' if spread < best.sd else 'the setting matters'}.", SEC)
BEST = dict(num_leaves=int(best.leaves), learning_rate=float(best.lr)); rep.result("tuned settings", str(BEST))

# %% [markdown]
# ## 6. What each block of columns adds
# Drop one block at a time and watch the score fall (15% sample, 3 folds).

# %%
full_s, _ = cv(lambda: GBM(FEATS + FEATS_PROTECTED, n_estimators=NT, **BEST), Xs, ys, ws, fs); ref = full_s.explained.mean()
ab = []
for g, cols in GROUPS.items():
    keep = [c for c in FEATS + FEATS_PROTECTED if c not in cols]; t, _ = cv(lambda k=keep: GBM(k, n_estimators=NT, **BEST), Xs, ys, ws, fs); ab.append((g, ref - t.explained.mean(), t.explained.std()))
ab = pd.DataFrame(ab, columns=["block", "drop", "sd"]).sort_values("drop")
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.barh(ab.block, ab["drop"], color="#e45756"); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("loss in share explained when the block is removed"); ax.set_title(f"Ablation (full model {ref:.3f})")
rep.fig(fig, "ablation_blocks", f"Removing '{ab.block.iloc[-1]}' costs {ab['drop'].iloc[-1]:.3f}, the most of any block. Removing '{ab.block.iloc[0]}' changes the score by {ab['drop'].iloc[0]:+.3f}. {int((ab['drop'] < ab.sd.mean()).sum())} of {len(ab)} blocks cost less than a typical fold spread ({ab.sd.mean():.3f}).", SEC)
rep.result("most important block (ablation)", ab.block.iloc[-1])

# %% [markdown]
# ## 7. Should the model see sex and race?
# The "aware" model has the two columns, the "blind" model does not. Blind models can still learn sex and race through occupation or hours. I compare both the score and what each model says about the men-women gap in predictions.

# %%
mk_ = lambda cols: (lambda: GBM(cols, n_estimators=NT, **BEST))
with stage("aware vs blind", 300):
    t_bl, o_bl = cv(mk_(FEATS), dev, y, wt, folds); t_aw, o_aw = cv(mk_(FEATS + FEATS_PROTECTED), dev, y, wt, folds)
isf = (dev.sex == "Women").to_numpy()
def pgap(p): return np.average(p[isf], weights=wt[isf]) - np.average(p[~isf], weights=wt[~isf])
gaps = {"actual": pgap(y), "blind model": pgap(o_bl), "aware model": pgap(o_aw)}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4)); ax[0].bar(["blind", "aware"], [t_bl.explained.mean(), t_aw.explained.mean()], yerr=[t_bl.explained.std(), t_aw.explained.std()], color=["#72b7b2", "#4c78a8"], capsize=4); ax[0].set_ylim(min(t_bl.explained.mean(), t_aw.explained.mean()) - .1, None); ax[0].set_ylabel("share explained"); ax[0].set_title("Score")
ax[1].bar(list(gaps), [v * 100 for v in gaps.values()], color=["#bab0ac", "#72b7b2", "#4c78a8"]); ax[1].set_ylabel("women minus men, average log wage x100"); ax[1].set_title("Gap in the predictions")
kept = (gaps["blind model"] / gaps["actual"]) * 100
rep.fig(fig, "blind_vs_aware", f"Adding sex and race changes the score by {t_aw.explained.mean() - t_bl.explained.mean():+.4f}. The actual average gap is {gaps['actual'] * 100:.1f} log points; the blind model still predicts {gaps['blind model'] * 100:.1f} ({kept:.0f}% of it) through occupation, hours and industry, and the aware model predicts {gaps['aware model'] * 100:.1f}.", SEC)
rep.result("score change from adding sex and race", float(t_aw.explained.mean() - t_bl.explained.mean())); rep.result("share of the sex gap the blind model still predicts (%)", float(kept))
# decision rule: the aware model ships only when it beats the blind one by more than twice the fold spread
USE_AWARE = bool(t_aw.explained.mean() - t_bl.explained.mean() > 2 * max(t_aw.explained.std(), t_bl.explained.std())); rep.result("final model uses sex and race", USE_AWARE)

# %% [markdown]
# ## 8. Leakage canary
# I add a column I know is built from the answer: the person's total earnings, which contain the wage. A model with a leak scores far too well. If the score jumps, the check can catch leaks; the real feature list stays clean.

# %%
dl = dev.assign(leak=np.log(dev.PERNP.clip(lower=1)))
t_lk, _ = cv(lambda: GBM(FEATS + ["leak"], n_estimators=NT, **BEST), dl, y, wt, folds)
fig, ax = plt.subplots(figsize=(5.5, 3.2)); ax.bar(["clean features", "with leaked\ntotal earnings"], [t_bl.explained.mean(), t_lk.explained.mean()], color=["#4c78a8", "#e45756"]); ax.set_ylabel("share explained"); ax.set_title("Leakage canary")
rep.fig(fig, "leak_canary", f"Adding total earnings moves the score from {t_bl.explained.mean():.3f} to {t_lk.explained.mean():.3f} ({t_lk.explained.mean() - t_bl.explained.mean():+.3f}). The real feature list has no earnings, income or poverty-ratio columns, and its score stays at {t_bl.explained.mean():.3f}.", SEC)
rep.result("leak canary score", float(t_lk.explained.mean()))

# %% [markdown]
# ## 9. New households and new places

# %%
cols_final = FEATS + (FEATS_PROTECTED if USE_AWARE else [])
tref, final_oof = (t_aw, o_aw) if USE_AWARE else (t_bl, o_bl)
pg = bucket(dev.PUMA.astype(str), 3)
with stage("puma cv", 300): t_pu, o_pu = cv(mk_(cols_final), dev, y, wt, pg)
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.bar(["new households\n(same areas)", "new areas"], [tref.explained.mean(), t_pu.explained.mean()], yerr=[tref.explained.std(), t_pu.explained.std()], color=["#4c78a8", "#f58518"], capsize=4); ax.set_ylabel("share explained"); ax.set_title("Where will the model be used?")
a_, b_ = tref.explained.mean(), t_pu.explained.mean()
rep.fig(fig, "geography_check", f"With whole PUMAs held out the score is {b_:.3f} against {a_:.3f} for new households in known areas, a drop of {a_ - b_:.3f}. The place column is {'a small help' if a_ - b_ < 0.01 else 'worth keeping when the area has been seen'}.", SEC)
rep.result("score on held-out PUMAs", float(b_))

# %%
fr = [.1, .25, .5, .75, 1.0]; te = folds == 0; lc = []
rng = np.random.default_rng(0); hh_u = dev.SERIALNO[~te].unique()
for f in fr:
    keep = dev.SERIALNO[~te].isin(rng.choice(hh_u, max(int(len(hh_u) * f), 5), replace=False)).to_numpy(); idx = np.where(~te)[0][keep]
    m = GBM(cols_final, n_estimators=NT, **BEST).fit(dev.iloc[idx], y[idx], sample_weight=wt[idx]); lc.append((f, len(idx), wmetrics(y[te], m.predict(dev[te]), wt[te])["explained"]))
lc = pd.DataFrame(lc, columns=["frac", "n", "explained"])
fig, ax = plt.subplots(figsize=(6.5, 3.4)); ax.plot(lc.n, lc.explained, "o-", color="#4c78a8"); ax.set_xlabel("training workers"); ax.set_ylabel("share explained on fixed test fold"); ax.set_title("Learning curve")
last = lc.explained.iloc[-1] - lc.explained.iloc[-2]
rep.fig(fig, "learning_curve", f"Going from {lc.n.iloc[0]:,} to {lc.n.iloc[-1]:,} training workers moves the score from {lc.explained.iloc[0]:.3f} to {lc.explained.iloc[-1]:.3f}; the last step adds {last:+.3f}. {'More rows would still help a little.' if last > 0.005 else 'The curve has flattened, so more rows of this kind add little.'}", SEC)

# %% [markdown]
# ## 10. Where the chosen model misses (development data only)

# %%
res = y - final_oof
bins = pd.qcut(final_oof, 10, labels=False, duplicates="drop"); cal = np.array([(np.average(final_oof[bins == b], weights=wt[bins == b]), np.average(y[bins == b], weights=wt[bins == b])) for b in sorted(set(bins))])
fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8)); ax[0].plot(cal[:, 0], cal[:, 1], "o-", color="#4c78a8"); lim = [cal.min() - .1, cal.max() + .1]; ax[0].plot(lim, lim, "--", color="grey"); ax[0].set_xlabel("average predicted log wage (decile of prediction)"); ax[0].set_ylabel("average actual log wage"); ax[0].set_title("Calibration")
ax[1].hist(res, bins=60, weights=wt, color="#72b7b2"); ax[1].axvline(0, color="black"); ax[1].set_xlabel("actual minus predicted (log points)"); ax[1].set_title("Residuals")
dd = np.abs(cal[:, 0] - cal[:, 1]); skew = np.average((res - np.average(res, weights=wt)) ** 3, weights=wt) / S.wvar(res, wt) ** 1.5
where = "top" if dd.argmax() == len(dd) - 1 else "bottom" if dd.argmax() == 0 else "middle"
rep.fig(fig, "calibration_residuals", f"Predicted and actual averages stay within {dd.max():.3f} log points in every decile, the biggest gap at the {where}. The residuals have skew {skew:.2f}; {'high earners are under-predicted more often' if skew > .3 else 'the misses are roughly balanced'}.", SEC)
sub = pd.DataFrame({"res": res, "pred": final_oof}); sub["bin"] = pd.qcut(sub.pred, 25, duplicates="drop")
g = sub.groupby("bin", observed=True).agg(p=("pred", "mean"), m=("res", "mean"), s=("res", "std"))
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.errorbar(g.p, g.m, yerr=g.s / 2, fmt="o", color="#4c78a8", capsize=2); ax.axhline(0, color="black"); ax.set_xlabel("predicted log wage"); ax.set_ylabel("mean residual (bar = half a standard deviation)"); ax.set_title("Residuals across the prediction range")
rep.fig(fig, "residual_vs_prediction", f"Residual spread is {g.s.min():.2f} to {g.s.max():.2f} across prediction slices, and the mean residual runs from {g.m.min():+.2f} to {g.m.max():+.2f}. {'Spread is larger at the high end.' if g.s.iloc[-3:].mean() > g.s.iloc[:3].mean() else 'Spread is larger at the low end.'}", SEC)

# %%
ab_ = np.abs(res)
oc = sorted(S.group_stat(ab_, dev.occ_group.astype(str).to_numpy(), Wd, "mean"), key=lambda r: r["est"])
fig, ax = plt.subplots(figsize=(8, 5.5)); errbar(ax, [r["group"] for r in oc], oc, color="#f58518"); ax.set_xlabel("typical miss (MAE, log points), 90% range"); ax.set_title("Where the model misses most: occupation groups")
rep.fig(fig, "error_by_occupation_cv", f"The hardest group is '{oc[-1]['group']}' (miss {oc[-1]['est']:.3f}, range {oc[-1]['lo']:.3f} to {oc[-1]['hi']:.3f}) and the easiest is '{oc[0]['group']}' ({oc[0]['est']:.3f}). The overall miss is {np.average(ab_, weights=wt):.3f}.", SEC)
ed = sorted(S.group_stat(ab_, dev.educ.astype(int).astype(str).to_numpy(), Wd, "mean"), key=lambda r: r["group"])
fig, ax = plt.subplots(figsize=(6.5, 3.4)); errbar(ax, [r["group"] for r in ed], ed, horizontal=False, color="#f58518"); ax.set_xlabel("education level (0 = below high school, 6 = professional or doctorate)"); ax.set_ylabel("typical miss"); ax.set_title("Misses by education")
rep.fig(fig, "error_by_education_cv", f"The miss is {ed[0]['est']:.3f} at education level {ed[0]['group']} and {ed[-1]['est']:.3f} at level {ed[-1]['group']}. The largest miss is at level {max(ed, key=lambda r: r['est'])['group']}.", SEC)

# %% [markdown]
# ## 11. Fit the chosen model once on all development data and cache it

# %%
with stage("final fit", 300):
    final = GBM(cols_final, n_estimators=NT * 2 if not SMOKE else NT, **BEST).fit(dev, y, sample_weight=wt)
    ridge = WRidge(FEATS_NUM, FEATS_CAT).fit(dev, y, sample_weight=wt)
    best_base = CellMean(base_defs[bb]).fit(dev, y, sample_weight=wt)
joblib.dump({"final": final, "ridge": ridge, "baseline": best_base, "cols": cols_final, "baseline_name": bb, "aware": USE_AWARE, "params": BEST}, CACHE / "models.joblib")
rep.result("final feature count", len(cols_final))
print("cached; figures so far:", rep.count())
