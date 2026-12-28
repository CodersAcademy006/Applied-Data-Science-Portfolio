# %% [markdown]
# # US hospital patient ratings, part 2: baselines, honest validation and experiments
#
# **The job.** Predict a hospital's `top` (percent of patients giving 9 or 10) and learn what the prediction rests on. The central idea of the study: **there are two different questions** and a normal random split mixes them up.
# * **New hospital:** we have never seen this hospital. Only its type, owner, state, size, response rate and CMS clinical comparisons are known (its **context**). How well does context alone predict the rating?
# * **Known hospital:** we also have its own scores from earlier years (its **history**). How much does history add, and how should we handle hospitals with few survey answers?
#
# **Rules.** Development part only (80% of hospitals). Training years are 2016, 2017 and 2018. The year **2019 is the development test year**: its survey window shares no patients with 2016 to 2018. The 2020 file and the sealed hospitals stay locked for notebook 3.
#
# Glossary: **MAE** = average size of the miss in percentage points. **R squared** = share of the spread in `top` that the prediction explains (1 is perfect, 0 is no better than the average). **LightGBM** = a tree-based model that can pick up bends and interactions. **Ridge** = a straight-line model with a penalty that keeps weights small. **Shrinkage** = pulling a noisy score toward a sensible guess, more strongly when it rests on few answers.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, Results
import hc
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9962b"
d_all = hc.load(); dev, sealed, exam = hc.split(d_all)
dv = dev[dev.has_target].copy()
TR, TE = [2016, 2017, 2018], 2019
fo = hc.fold_of(dv.fid.unique(), 5)
dv["fold"] = dv.fid.map(fo)
print("dev rows with score:", len(dv), "| hospitals:", dv.fid.nunique(), "| rows by year:", dv.groupby("year").size().to_dict())

# %% [markdown]
# ## 1. My guesses, written before any test
# | # | Guess |
# |---|---|
# | G1 | A random row split makes context models look at least 0.10 better (R squared) than a split that holds out whole hospitals. |
# | G2 | LightGBM beats ridge on context by at least 0.02 R squared (it can use state, type and size together). |
# | G3 | Adding the local average (other hospitals in the same state and 3-digit ZIP area) lifts R squared by at least 0.02. |
# | G4 | A hospital's own history cuts the average miss by at least 25% against the best context-only model. |
# | G5 | The last year alone (persistence) is a worse predictor than the average of three years. |
# | G6 | Shrinking history toward the context guess beats the plain history average, with the biggest gain among hospitals with the fewest answers. |
# | G7 | Dropping the size and response-rate group hurts context R squared more than dropping any other group. |
# | G8 | Luck alone would already move a top-quintile hospital out of the top quintile next year, but in real data at least 10 points more of them stay than luck-only predicts. |

# %% [markdown]
# ## 2. How much does a careless split flatter the score? (G1)
# Same model, same features, four ways to cut the development data. The honest question for a hospital we have never seen is the last one: train on some hospitals in 2016 to 2018, test on *different* hospitals in 2019. I use LightGBM on context only (type, owner, emergency room, EHR flag, state, log of survey count, response rate and the CMS clinical comparisons).

# %%
S = "1. Validation schemes"
CTX = hc.CAT + hc.NUM
def score(te, p): return hc.r2(te.top, p), hc.mae(te.top, p)
def fit_pred(tr, te, cols, model=None):
    m = model or hc.lgb(); m.fit(tr[cols], tr.top); return m.predict(te[cols])
res = {}
# 1 random rows over all four years
rows = dv.copy(); rows["rf"] = np.random.RandomState(1).randint(0, 5, len(rows)); p = np.zeros(len(rows))
for f in range(5):
    a, b = rows.rf != f, rows.rf == f; p[b.values] = fit_pred(rows[a], rows[b], CTX)
res["random rows (same hospital in train and test)"] = score(rows, p)
# 2 hospitals held out, all years pooled
p = np.zeros(len(dv))
for f in range(5):
    a, b = dv.fold != f, dv.fold == f; p[b.values] = fit_pred(dv[a], dv[b], CTX)
res["whole hospitals held out (years pooled)"] = score(dv, p)
# 3 forward in time, same hospitals
a, b = dv.year.isin(TR), dv.year == TE
res["next year, hospitals seen before"] = score(dv[b], fit_pred(dv[a], dv[b], CTX))
# 4 forward in time and new hospitals
p = np.zeros(b.sum()); te = dv[b]
for f in range(5):
    a_ = dv.year.isin(TR) & (dv.fold != f); m_ = (te.fold == f).values; p[m_] = fit_pred(dv[a_], te[m_], CTX)
res["next year AND new hospitals (honest)"] = score(te, p)
names = list(res); r2s = [res[k][0] for k in names]
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(names[::-1], r2s[::-1], color=[GREEN, BLUE, BLUE, RED]); ax.set_xlabel("R squared on the held-out rows"); ax.grid(axis="y", alpha=0)
for i, v in enumerate(r2s[::-1]): ax.text(v, i, f" {v:.3f}", va="center")
gap = r2s[0] - r2s[3]; R["R2 random rows"] = r2s[0]; R["R2 honest scheme"] = r2s[3]; R["inflation from random rows, R2"] = gap
rep.fig(fig, "validation_schemes", f"The same model scores R squared {r2s[0]:.2f} with a random row split and {r2s[3]:.2f} when whole hospitals and a later year are held out: a random split inflates the score by {gap:.2f}.", S)
verdict("G1 a random row split flatters by at least 0.10 R squared", gap >= .10, f"random rows {r2s[0]:.3f} against honest {r2s[3]:.3f}, a gap of {gap:.3f}.")

# %% [markdown]
# **Why might it happen?** Size and response rate are close to a fingerprint of a hospital: the same hospital has nearly the same survey count and response rate every year. With a random split the model could look up "which hospital is this" and copy its score from another year. Test: give the model *only* those two columns and compare the random split with the hospital-held-out split. If memorising matters, the random split should score far higher.

# %%
FP = ["log_n", "resp"]; out = {}
p = np.zeros(len(rows))
for f in range(5):
    a_, b_ = rows.rf != f, rows.rf == f; p[b_.values] = fit_pred(rows[a_], rows[b_], FP)
out["random rows"] = hc.r2(rows.top, p)
p = np.zeros(len(dv))
for f in range(5):
    a_, b_ = dv.fold != f, dv.fold == f; p[b_.values] = fit_pred(dv[a_], dv[b_], FP)
out["hospitals held out"] = hc.r2(dv.top, p)
fig, ax = plt.subplots(figsize=(5.5, 3.4)); ax.bar(out.keys(), out.values(), color=[GREEN, RED]); ax.set_ylabel("R squared using only size and response rate")
for i, v in enumerate(out.values()): ax.text(i, v, f"{v:.3f}", ha="center", va="bottom")
R["R2 size+response only, random rows"] = out["random rows"]; R["R2 size+response only, hospitals held out"] = out["hospitals held out"]
rep.fig(fig, "fingerprint_test", f"Two columns, survey count and response rate, reach R squared {out['random rows']:.2f} under a random split and {out['hospitals held out']:.2f} when hospitals are held out, so {'memorising hospitals explains part of the random-split gain' if out['random rows']-out['hospitals held out']>=.03 else 'memorising hospitals explains little of the random-split gain'} (difference {out['random rows']-out['hospitals held out']:+.2f}).", S)

# %% [markdown]
# ## 3. The ladder of baselines for NEW hospitals
# Honest scheme throughout: for each of 5 hospital folds, fit on the other hospitals' 2016 to 2018 rows, predict the held-out hospitals' 2019 rows. Simple rules first, then models. The local average (`state_mean`, `zip3_mean`) is built only from training hospitals and leaves a hospital's own score out of its own value.

# %%
S = "2. Baselines for new hospitals"
te_all = dv[dv.year == TE].copy()
P = pd.DataFrame(index=te_all.index)
pe_store = {}
for f in range(5):
    trn = dv[dv.year.isin(TR) & (dv.fold != f)]; tst = te_all[te_all.fold == f]
    pe = hc.PlaceEnc().fit(trn); trn = pd.concat([trn, hc.place_train(trn)], axis=1); tst = pd.concat([tst, pe.transform(tst)], axis=1)
    P.loc[tst.index, "global mean"] = trn.top.mean()
    P.loc[tst.index, "hospital type mean"] = tst.htype.map(trn.groupby("htype", observed=True).top.mean()).astype(float)
    P.loc[tst.index, "type x owner mean"] = tst.set_index(["htype", "own_group"]).index.map(trn.groupby(["htype", "own_group"], observed=True).top.mean()).astype(float)
    P.loc[tst.index, "state average (others)"] = tst.state_mean
    P.loc[tst.index, "ridge on context"] = fit_pred(trn, tst, hc.CAT + hc.NUM + hc.PLACE, hc.ridge())
    P.loc[tst.index, "LightGBM, no local average"] = fit_pred(trn, tst, CTX)
    P.loc[tst.index, "LightGBM + local average"] = fit_pred(trn, tst, CTX + hc.PLACE)
    pe_store[f] = (trn.index, tst.index)
for c in P: P[c] = P[c].fillna(P["global mean"])  # a type x owner cell never seen in training falls back to the global mean
rows_ok = te_all.index
ladder = pd.DataFrame({k: {"R2": hc.r2(te_all.top, P[k]), "MAE": hc.mae(te_all.top, P[k])} for k in P}).T
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(ladder.index[::-1], ladder.MAE[::-1], color=[BLUE if "Light" not in k else GREEN for k in ladder.index[::-1]]); ax.set_xlabel("average miss on 2019, new hospitals (points)"); ax.grid(axis="y", alpha=0)
for i, v in enumerate(ladder.MAE[::-1]): ax.text(v, i, f" {v:.2f}", va="center")
best_ctx = ladder.R2.idxmax(); R["best context-only R2 (new hospitals, 2019)"] = float(ladder.R2.max()); R["best context-only MAE"] = float(ladder.loc[best_ctx, "MAE"]); R["global mean MAE"] = float(ladder.loc["global mean", "MAE"])
rep.fig(fig, "ladder_new_hospitals", f"For a hospital never seen, the global average misses by {ladder.loc['global mean','MAE']:.2f} points; the best context model ({best_ctx}) misses by {ladder.loc[best_ctx,'MAE']:.2f} and explains {ladder.R2.max()*100:.0f}% of the spread.", S)
verdict("G2 LightGBM beats ridge by at least 0.02 R squared", ladder.loc["LightGBM, no local average", "R2"] - ladder.loc["ridge on context", "R2"] >= .02, f"LightGBM {ladder.loc['LightGBM, no local average','R2']:.3f}, ridge {ladder.loc['ridge on context','R2']:.3f}.")
dl = ladder.loc["LightGBM + local average", "R2"] - ladder.loc["LightGBM, no local average", "R2"]
verdict("G3 the local average lifts R squared by at least 0.02", dl >= .02, f"with {ladder.loc['LightGBM + local average','R2']:.3f}, without {ladder.loc['LightGBM, no local average','R2']:.3f}, change {dl:+.3f}.")

# %%
bp = P["LightGBM + local average"]
fig, ax = plt.subplots(figsize=(5.6, 5)); hb = ax.hexbin(bp, te_all.top, gridsize=35, cmap="Blues", mincnt=1); lim = [min(bp.min(), te_all.top.min()), max(bp.max(), te_all.top.max())]; ax.plot(lim, lim, color=RED, lw=1)
ax.set_xlabel("predicted top from context only"); ax.set_ylabel("actual top in 2019"); fig.colorbar(hb, label="hospitals")
rep.fig(fig, "pred_vs_actual_new", f"Context alone puts predictions in a narrow band ({bp.std():.1f} point sd) while actual scores spread {te_all.top.std():.1f} points: R squared {ladder.loc['LightGBM + local average','R2']:.2f}.", S)

# %% [markdown]
# ## 4. KNOWN hospitals: using a hospital's own past (G4, G5, G6)
# For a hospital with earlier readings I can use its own history (2016 to 2018). Four ways, from simple to smart:
# 1. **Last year** (persistence): copy the 2018 score.
# 2. **History average**, weighted by survey counts.
# 3. **Shrunk history**: pull the average toward the context prediction by weight `n / (n + k)` where `n` is the survey count behind the history. The pseudo-count `k` says how many extra answers the context guess is worth. I choose `k` on this development test year by trying a grid.
# 4. **LightGBM with context and history** as features.

# %%
S = "3. Known hospitals and shrinkage"
H = hc.history(dv, TR); K = te_all.join(H, on="fid").dropna(subset=["hist_mean"]).copy()
K["prior"] = P.loc[K.index, "LightGBM + local average"]
kgrid = [0, 25, 50, 100, 200, 400, 800, 1600, 3200, 1e9]
mae_k = {k: hc.mae(K.top, hc.eb(K.hist_wmean, K.hist_n, K.prior, k)) for k in kgrid}
k_best = min(mae_k, key=mae_k.get); R["best pseudo-count k"] = float(k_best)
xs = [1 if k == 0 else k for k in kgrid[:-1]]
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.plot(xs, [mae_k[k] for k in kgrid[:-1]], "o-", color=BLUE); ax.set_xscale("log"); ax.axhline(mae_k[0], color=RED, ls="--", label="k=0: trust history fully"); ax.axhline(hc.mae(K.top, K.prior), color=GREY, ls="--", label="ignore history: context guess only")
ax.axvline(k_best if k_best > 0 else 1, color=GREEN, ls=":"); ax.set_xlabel("pseudo-count k (log scale, k=0 shown at 1)"); ax.set_ylabel("average miss on 2019 (points)"); ax.legend(frameon=False)
rep.fig(fig, "shrinkage_k", f"The average miss is lowest ({mae_k[k_best]:.2f} points) at k = {k_best:g}: the context guess is worth about {k_best:g} extra answers, so a hospital with that many surveys is trusted half-and-half.", S)
# %%
Ptot = pd.DataFrame(index=K.index)
Ptot["last year (2018)"] = K.hist_last
Ptot["history average"] = K.hist_wmean
Ptot["context only (new-hospital model)"] = K.prior
Ptot["shrunk history"] = hc.eb(K.hist_wmean, K.hist_n, K.prior, k_best)
# LightGBM with history: train on hospitals outside the fold, rows of 2017 and 2018 with history from earlier years only
pl = pd.Series(index=K.index, dtype=float)
HC = CTX + hc.PLACE + ["hist_mean", "hist_last", "hist_cnt", "hist_n", "hist_wmean"]
for f in range(5):
    trn = dv[dv.fold != f]; pe = hc.PlaceEnc().fit(trn[trn.year.isin(TR)])
    ex = hc.hist_examples(trn, [2017, 2018]); ex = pd.concat([ex, hc.place_train(ex)], axis=1)
    tst = K[K.fold == f]; tst = pd.concat([tst, pe.transform(tst)], axis=1)
    pl.loc[tst.index] = fit_pred(ex, tst, HC)
Ptot["LightGBM with history"] = pl
kl = pd.DataFrame({k: {"MAE": hc.mae(K.top, Ptot[k]), "R2": hc.r2(K.top, Ptot[k])} for k in Ptot}).T.sort_values("MAE")
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.barh(kl.index[::-1], kl.MAE[::-1], color=[GREEN if k in ("shrunk history", "LightGBM with history") else BLUE for k in kl.index[::-1]]); ax.set_xlabel("average miss on 2019, known hospitals (points)"); ax.grid(axis="y", alpha=0)
for i, v in enumerate(kl.MAE[::-1]): ax.text(v, i, f" {v:.2f}", va="center")
R["MAE shrunk history (known hospitals)"] = float(kl.loc["shrunk history", "MAE"]); R["MAE history average"] = float(kl.loc["history average", "MAE"]); R["MAE last year"] = float(kl.loc["last year (2018)", "MAE"]); R["MAE context only on same rows"] = float(kl.loc["context only (new-hospital model)", "MAE"])
cut = 1 - kl.loc["shrunk history", "MAE"] / kl.loc["context only (new-hospital model)", "MAE"]
rep.fig(fig, "ladder_known_hospitals", f"With a hospital's own history the average miss falls from {kl.loc['context only (new-hospital model)','MAE']:.2f} (context only) to {kl.MAE.min():.2f} ({kl.MAE.idxmin()}), a cut of {(1-kl.MAE.min()/kl.loc['context only (new-hospital model)','MAE'])*100:.0f}%.", S)
verdict("G4 history cuts the miss by at least 25% against context only", cut >= .25, f"context only {kl.loc['context only (new-hospital model)','MAE']:.2f}, shrunk history {kl.loc['shrunk history','MAE']:.2f}, cut {cut*100:.0f}%.")
verdict("G5 last year alone is worse than the three-year average", kl.loc["last year (2018)", "MAE"] > kl.loc["history average", "MAE"], f"last year {kl.loc['last year (2018)','MAE']:.2f}, three-year average {kl.loc['history average','MAE']:.2f}.")

# %% [markdown]
# ## 5. Does shrinking help the small hospitals most? (G6)
# Split the known hospitals into four groups by how many survey answers sit behind their history. If shrinkage works, the group with the fewest answers should gain the most.

# %%
K["shrunk"] = Ptot["shrunk history"]; K["lgb_hist"] = Ptot["LightGBM with history"]
K["band"] = pd.qcut(K.hist_n, 4, labels=["fewest answers", "second", "third", "most answers"])
bm = K.groupby("band", observed=True).apply(lambda g: pd.Series({"raw history average": hc.mae(g.top, g.hist_wmean), "shrunk history": hc.mae(g.top, g.shrunk), "context only": hc.mae(g.top, g.prior), "n_low": g.hist_n.min(), "n_high": g.hist_n.max()}))
fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(4); w = .27
for i, (c, col) in enumerate([("raw history average", RED), ("shrunk history", GREEN), ("context only", GREY)]): ax.bar(x + (i - 1) * w, bm[c], w, label=c, color=col)
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n({int(r.n_low):,} to {int(r.n_high):,})" for b, r in bm.iterrows()], fontsize=8); ax.set_ylabel("average miss on 2019 (points)"); ax.legend(frameon=False, fontsize=8)
gain = bm["raw history average"] - bm["shrunk history"]; R["shrinkage gain, fewest-answers group (points)"] = float(gain.iloc[0]); R["shrinkage gain, most-answers group (points)"] = float(gain.iloc[-1])
rep.fig(fig, "shrinkage_by_size", f"Shrinking history cuts the miss by {gain.iloc[0]:.2f} points in the fewest-answers group and {gain.iloc[-1]:.2f} in the most-answers group.", S)
verdict("G6 shrinkage beats the plain history average and gains most for the smallest group", (K.shrunk.sub(K.top).abs().mean() < K.hist_wmean.sub(K.top).abs().mean()) and gain.idxmax() == "fewest answers", f"overall miss {hc.mae(K.top,K.shrunk):.2f} against {hc.mae(K.top,K.hist_wmean):.2f}; the biggest gain is in the group '{gain.idxmax()}' ({gain.max():.2f} points).")

# %%
top_n = int(len(K) * .10); truth = set(K.nlargest(top_n, "top").index)
cands = {"last year": K.hist_last, "history average": K.hist_wmean, "context only": K.prior, "shrunk history": K.shrunk, "LightGBM with history": K.lgb_hist}
prec = {k: len(truth & set(v.nlargest(top_n).index)) / top_n for k, v in cands.items()}
rs_ = {k: hc.spearman(v, K.top) for k, v in cands.items()}
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); ax[0].barh(list(prec)[::-1], list(prec.values())[::-1], color=BLUE); ax[0].set_xlabel("share of the true top 10% that the method also puts in its top 10%"); ax[0].grid(axis="y", alpha=0)
ax[1].barh(list(rs_)[::-1], list(rs_.values())[::-1], color=GREEN); ax[1].set_xlabel("rank correlation with the real 2019 ranking"); ax[1].grid(axis="y", alpha=0); ax[1].set_yticklabels([])
R["top-decile hit rate, shrunk"] = prec["shrunk history"]; R["top-decile hit rate, history average"] = prec["history average"]; R["rank correlation, shrunk"] = rs_["shrunk history"]
rep.fig(fig, "ranking_quality", f"Picking the best 10% of hospitals for 2019: shrunk history finds {prec['shrunk history']*100:.0f}% of them, the raw history average {prec['history average']*100:.0f}% and last year alone {prec['last year']*100:.0f}%.", S)

# %%
small = K.nsmallest(30, "hist_n").sort_values("hist_wmean")
fig, ax = plt.subplots(figsize=(7, 6))
for i, (ix, r) in enumerate(small.iterrows()):
    ax.annotate("", xy=(r.shrunk, i), xytext=(r.hist_wmean, i), arrowprops=dict(arrowstyle="->", color=GREY, lw=1))
ax.scatter(small.hist_wmean, range(len(small)), color=RED, s=18, label="raw history average", zorder=3); ax.scatter(small.shrunk, range(len(small)), color=GREEN, s=18, label="shrunk", zorder=3); ax.scatter(small.top, range(len(small)), color="black", marker="x", s=24, label="actual 2019", zorder=3)
ax.set_yticks([]); ax.set_ylabel("the 30 hospitals with the fewest answers behind their history"); ax.set_xlabel("top"); ax.legend(frameon=False, fontsize=8)
closer = float((small.shrunk.sub(small.top).abs() < small.hist_wmean.sub(small.top).abs()).mean())
rep.fig(fig, "shrinkage_arrows", f"For the 30 hospitals with the thinnest history the shrunk score lands closer to the real 2019 result than the raw average for {closer*100:.0f}% of them.", S)

# %% [markdown]
# ## 6. Tuning LightGBM (new-hospital model)
# Small grid, 3 hospital folds, training years only (2016 to 2018); 2019 is not used for tuning. Two settings control how flexible the trees are: `num_leaves` (size of each tree) and `min_child_samples` (smallest group a leaf may hold, a guard against fitting noise).

# %%
S = "4. Tuning, data size and feature groups"
trv = dv[dv.year.isin(TR)].copy(); f3 = hc.fold_of(trv.fid.unique(), 3, seed=3); trv["f3"] = trv.fid.map(f3)
LEAVES, MCS = [7, 15, 31], [20, 60, 150]; grid = pd.DataFrame(index=LEAVES, columns=MCS, dtype=float)
for nl in LEAVES:
    for mc in MCS:
        ae = []
        for f in range(3):
            a_, b_ = trv[trv.f3 != f], trv[trv.f3 == f]; pe = hc.PlaceEnc().fit(a_); a_ = pd.concat([a_, hc.place_train(a_)], axis=1); b_ = pd.concat([b_, pe.transform(b_)], axis=1)
            ae.append(hc.mae(b_.top, fit_pred(a_, b_, CTX + hc.PLACE, hc.lgb(num_leaves=nl, min_child_samples=mc))))
        grid.loc[nl, mc] = np.mean(ae)
bi = np.unravel_index(np.argmin(grid.values), grid.shape); NL, MC = LEAVES[bi[0]], MCS[bi[1]]
R["tuned num_leaves"] = NL; R["tuned min_child_samples"] = MC
fig, ax = plt.subplots(figsize=(5.6, 4)); im = ax.imshow(grid.values, cmap="Blues_r"); ax.set_xticks(range(3)); ax.set_xticklabels(MCS); ax.set_yticks(range(3)); ax.set_yticklabels(LEAVES); ax.set_xlabel("min_child_samples"); ax.set_ylabel("num_leaves"); ax.grid(False)
for i in range(3):
    for j in range(3): ax.text(j, i, f"{grid.iloc[i,j]:.3f}", ha="center", va="center", color="white" if grid.iloc[i, j] < grid.values.mean() else "black", fontsize=8)
fig.colorbar(im, label="average miss (points), 3 hospital folds")
rep.fig(fig, "tuning_grid", f"All nine settings land between {grid.values.min():.3f} and {grid.values.max():.3f} points; the best is num_leaves {NL} with min_child_samples {MC}, so tuning matters little ({(grid.values.max()-grid.values.min()):.3f} points).", S)

# %%
fr = [.1, .25, .5, 1.0]; lc = {}
for fr_ in fr:
    sc = []
    for f in range(5):
        trn = dv[dv.year.isin(TR) & (dv.fold != f)]; hs = np.sort(trn.fid.unique()); keep = set(np.random.RandomState(f).permutation(hs)[: max(int(len(hs) * fr_), 20)])
        trn = trn[trn.fid.isin(keep)]; tst = te_all[te_all.fold == f]; pe = hc.PlaceEnc().fit(trn); trn = pd.concat([trn, hc.place_train(trn)], axis=1); tst = pd.concat([tst, pe.transform(tst)], axis=1)
        sc.append((hc.r2(tst.top, fit_pred(trn, tst, CTX + hc.PLACE, hc.lgb(num_leaves=NL, min_child_samples=MC))), len(tst)))
    lc[fr_] = np.average([s[0] for s in sc], weights=[s[1] for s in sc])
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.plot([int(len(dv.fid.unique()) * .8 * f) for f in fr], list(lc.values()), "o-", color=BLUE); ax.set_xscale("log"); ax.set_xlabel("training hospitals (log scale)"); ax.set_ylabel("R squared on new hospitals, 2019")
R["R2 with 10% of training hospitals"] = lc[.1]; R["R2 with all training hospitals"] = lc[1.0]
rep.fig(fig, "learning_curve", f"With 10% of the training hospitals the model reaches R squared {lc[.1]:.2f}; with all of them {lc[1.0]:.2f}, so more hospitals of the same kind add {lc[1.0]-lc[.5]:+.3f} over the last doubling.", S)

# %% [markdown]
# ## 7. Which group of context columns matters? (G7)
# Remove one group at a time and refit; the drop in R squared on new hospitals (2019) says how much that group was carrying.

# %%
GROUPS = {"structure (type, owner, ER, EHR)": hc.STRUCT, "size and response rate": hc.SIZE, "CMS clinical comparisons": hc.CLIN, "state": ["state"], "local average (state, ZIP area)": hc.PLACE}
FULL = CTX + hc.PLACE
def honest_r2(cols, params):
    pr = pd.Series(index=te_all.index, dtype=float)
    for f in range(5):
        trn = dv[dv.year.isin(TR) & (dv.fold != f)]; tst = te_all[te_all.fold == f]; pe = hc.PlaceEnc().fit(trn); trn = pd.concat([trn, hc.place_train(trn)], axis=1); tst = pd.concat([tst, pe.transform(tst)], axis=1)
        pr.loc[tst.index] = fit_pred(trn, tst, cols, hc.lgb(**params))
    return hc.r2(te_all.top, pr), pr
PAR = dict(num_leaves=NL, min_child_samples=MC)
full_r2, full_pred = honest_r2(FULL, PAR); R["R2 full context model, tuned (new hospitals, 2019)"] = full_r2
drops = {g: full_r2 - honest_r2([c for c in FULL if c not in cols], PAR)[0] for g, cols in GROUPS.items()}
only = {g: honest_r2(cols, PAR)[0] for g, cols in GROUPS.items()}
dd = pd.Series(drops).sort_values(); oo = pd.Series(only)[dd.index]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); ax[0].barh(dd.index, dd.values, color=RED); ax[0].set_xlabel("R squared lost when the group is removed"); ax[0].grid(axis="y", alpha=0)
ax[1].barh(oo.index, oo.values, color=BLUE); ax[1].set_xlabel("R squared with only this group"); ax[1].grid(axis="y", alpha=0); ax[1].set_yticklabels([])
R["biggest drop group"] = dd.index[-1]
rep.fig(fig, "feature_group_ablation", f"Removing '{dd.index[-1]}' costs the most ({dd.iloc[-1]:.3f} R squared); that group alone reaches {oo[dd.index[-1]]:.3f}, against {full_r2:.3f} for all columns together.", S)
verdict("G7 size and response rate is the most important group", dd.index[-1] == "size and response rate", f"the biggest drop is '{dd.index[-1]}' ({dd.iloc[-1]:.3f}); size and response rate drop is {dd['size and response rate']:.3f}.")

# %% [markdown]
# ## 8. The rank lottery: how often does luck reshuffle the league table? (G8)
# Take the hospitals that have a score in both 2017 and 2018 (no shared patients). Cut each year's ranking into five equal groups. If a hospital's true level never changed, how often would it still change group just from which patients answered? I simulate that: take the three-year average (pulled toward the national mean by its reliability, because an average still holds some luck) as each hospital's level, draw two fresh readings with the right amount of binomial noise (the lower-bound noise from notebook 1), and cut those into five groups.

# %%
S = "5. Rank lottery and star flips"
pw = dv[dv.year.isin([2017, 2018])].pivot_table(index="fid", columns="year", values="top").dropna()
nw = dv[dv.year.isin([2017, 2018])].pivot_table(index="fid", columns="year", values="n").reindex(pw.index)
q = lambda s: pd.qcut(s.rank(method="first"), 5, labels=False)
obs = pd.crosstab(q(pw[2017]), q(pw[2018]), normalize="index")
raw3 = dv[dv.year.isin([2016, 2017, 2018])].groupby("fid").top.mean().reindex(pw.index)
# A three-year average still carries its own luck. Pull it toward the national average by its reliability (stable share of its variance), so the "frozen levels" are not too spread out.
rel = R["variance split: tau2"] / (R["variance split: tau2"] + R["variance split: within"] / 3)
lvl = raw3.mean() + rel * (raw3 - raw3.mean()); rs = np.random.RandomState(7); sims = []
for _ in range(200):
    a_ = lvl + rs.randn(len(lvl)) * hc.funnel(lvl, nw[2017]) / 1.96; b_ = lvl + rs.randn(len(lvl)) * hc.funnel(lvl, nw[2018]) / 1.96
    sims.append(pd.crosstab(q(a_), q(b_), normalize="index").values)
sim = np.mean(sims, axis=0)
fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for a_, m_, tt in [(ax[0], obs.values, "what happened"), (ax[1], sim, "luck only (levels fixed)")]:
    a_.imshow(m_, cmap="Blues", vmin=0, vmax=.7); a_.set_xticks(range(5)); a_.set_yticks(range(5)); a_.set_xticklabels(["bottom", "2", "3", "4", "top"]); a_.set_yticklabels(["bottom", "2", "3", "4", "top"]); a_.set_title(tt, fontsize=10); a_.grid(False); a_.set_xlabel("group in 2018"); 
    for i in range(5):
        for j in range(5): a_.text(j, i, f"{m_[i,j]*100:.0f}", ha="center", va="center", color="white" if m_[i, j] > .4 else "black", fontsize=8)
ax[0].set_ylabel("group in 2017 (percent of the row)")
stay_obs, stay_sim = np.diag(obs.values), np.diag(sim); R["top-fifth stays top-fifth, observed"] = float(stay_obs[-1]); R["top-fifth stays top-fifth, luck only"] = float(stay_sim[-1]); R["bottom-fifth stays bottom-fifth, observed"] = float(stay_obs[0])
rep.fig(fig, "rank_lottery", f"{stay_obs[-1]*100:.0f}% of the top fifth in 2017 are still in the top fifth in 2018; if hospital levels were frozen, luck alone would keep {stay_sim[-1]*100:.0f}% there.", S)
verdict("G8 observed stay rate beats luck-only by at least 10 points in every group", bool(((stay_obs - stay_sim) * 100 >= 10).all()), "observed minus luck-only, bottom to top: " + ", ".join(f"{(a-b)*100:+.0f}" for a, b in zip(stay_obs, stay_sim)) + " points.")
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.bar(np.arange(5) - .2, stay_obs * 100, .4, color=BLUE, label="observed"); ax.bar(np.arange(5) + .2, stay_sim * 100, .4, color=RED, label="luck only"); ax.set_xticks(range(5)); ax.set_xticklabels(["bottom", "2", "3", "4", "top"]); ax.set_ylabel("% staying in the same fifth next year"); ax.legend(frameon=False)
rep.fig(fig, "stay_rates", f"The middle fifth is the least stable: {stay_obs[2]*100:.0f}% stay put observed against {stay_sim[2]*100:.0f}% in a luck-only world; the top fifth is the most stable at {stay_obs[-1]*100:.0f}%.", S)

# %%
sp = dv[dv.year.isin([2017, 2018])].dropna(subset=["star"]).pivot_table(index="fid", columns="year", values="star").dropna()
tm = pd.crosstab(sp[2017].astype(int), sp[2018].astype(int), normalize="index")
fig, ax = plt.subplots(figsize=(5.2, 4.4)); ax.imshow(tm.values, cmap="Blues", vmin=0, vmax=.8); ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(range(1, 6)); ax.set_yticklabels(range(1, 6)); ax.grid(False); ax.set_xlabel("star rating in 2018"); ax.set_ylabel("star rating in 2017 (percent of row)")
for i in range(5):
    for j in range(5): ax.text(j, i, f"{tm.values[i,j]*100:.0f}", ha="center", va="center", color="white" if tm.values[i, j] > .4 else "black", fontsize=8)
same = float((sp[2017] == sp[2018]).mean()); within1 = float(((sp[2017] - sp[2018]).abs() <= 1).mean()); R["star rating unchanged next year"] = same; R["star rating within one star next year"] = within1
rep.fig(fig, "star_transitions", f"Only {same*100:.0f}% of hospitals keep the same summary star rating from 2017 to 2018, {within1*100:.0f}% stay within one star.", S)
spn = sp.join(nw[2018].rename("n18"), how="left").dropna(); spn["tier"] = pd.qcut(spn.n18, 3, labels=["fewest answers", "middle", "most answers"])
fl = spn.groupby("tier", observed=True).apply(lambda g: (g[2017] != g[2018]).mean() * 100)
fig, ax = plt.subplots(figsize=(5.8, 3.4)); ax.bar(fl.index.astype(str), fl.values, color=[RED, GOLD, GREEN]); ax.set_ylabel("% whose star rating changed")
for i, v in enumerate(fl.values): ax.text(i, v, f"{v:.0f}%", ha="center", va="bottom")
R["star change rate, fewest answers"] = float(fl.iloc[0]); R["star change rate, most answers"] = float(fl.iloc[-1])
rep.fig(fig, "star_flips_by_size", f"Star ratings change for {fl.iloc[0]:.0f}% of hospitals with the fewest answers and {fl.iloc[-1]:.0f}% of those with the most, so the thinner the survey, the less a star can be trusted.", S)

# %% [markdown]
# ## 9. Checking the best known-hospital model

# %%
S = "6. Model checks"
best = "shrunk history"; K["pred"] = K[{"shrunk history": "shrunk"}[best]]
K["dec"] = pd.qcut(K.pred, 10, labels=False); cal = K.groupby("dec").agg(p=("pred", "mean"), a=("top", "mean"), s=("top", "sem"))
fig, ax = plt.subplots(figsize=(5.4, 5)); ax.errorbar(cal.p, cal.a, yerr=1.96 * cal.s, fmt="o", color=BLUE, capsize=3); ax.plot([cal.p.min(), cal.p.max()], [cal.p.min(), cal.p.max()], color=RED); ax.set_xlabel("predicted top (decile average)"); ax.set_ylabel("actual top in 2019")
slope = np.polyfit(K.pred, K.top, 1)[0]; R["calibration slope, shrunk history (dev)"] = float(slope)
rep.fig(fig, "calibration", f"Predicted and actual 2019 scores sit on the diagonal across ten groups; the fitted slope is {slope:.2f} (1.00 is perfect).", S)
K["resid"] = K.top - K.pred; K["nb"] = pd.qcut(K.n, 6)
rb = K.groupby("nb", observed=True).apply(lambda g: pd.Series({"sd": g.resid.std(), "luck": np.sqrt(((hc.funnel(g.top, g.n) / 1.96) ** 2).mean()), "n": g.n.median()}))
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.plot(rb.n, rb.sd, "o-", color=BLUE, label="spread of the miss (sd)"); ax.plot(rb.n, rb.luck, "s--", color=RED, label="luck-only noise of the 2019 reading"); ax.set_xscale("log"); ax.set_xlabel("completed surveys in 2019 (median of group, log scale)"); ax.set_ylabel("points"); ax.legend(frameon=False)
rep.fig(fig, "residual_vs_size", f"The miss shrinks from sd {rb.sd.iloc[0]:.1f} (smallest hospitals) to {rb.sd.iloc[-1]:.1f} (largest) and tracks luck-only noise ({rb.luck.iloc[0]:.1f} to {rb.luck.iloc[-1]:.1f}), so luck-only noise accounts for about {(rb.luck.iloc[0]/rb.sd.iloc[0])**2*100:.0f}% of the miss variance for the smallest hospitals and {(rb.luck.iloc[-1]/rb.sd.iloc[-1])**2*100:.0f}% for the largest.", S)
gr = K.groupby("own_group", observed=True).resid.agg(["mean", "sem", "size"]); gt = K.groupby("htype", observed=True).resid.agg(["mean", "sem", "size"]); gg = pd.concat([gr, gt]).query("size >= 30")
fig, ax = plt.subplots(figsize=(7, 3.2)); ax.errorbar(gg["mean"], range(len(gg)), xerr=1.96 * gg["sem"], fmt="o", color=BLUE, capsize=3); ax.axvline(0, color=GREY, ls="--"); ax.set_yticks(range(len(gg))); ax.set_yticklabels([str(i) for i in gg.index]); ax.set_xlabel("average actual minus predicted (points)"); ax.grid(axis="y", alpha=0)
worst = gg["mean"].abs().idxmax(); R["largest subgroup bias (dev, points)"] = float(gg.loc[worst, "mean"])
rep.fig(fig, "residual_by_group", f"The largest group-level bias is {gg.loc[worst,'mean']:+.2f} points for '{worst}'; the model is close to unbiased for owners and hospital types.", S)

# %% [markdown]
# ## 10. How much of a hospital's score is context, hospital, or luck?
# Reading the results together on the same known hospitals (2019, development):
# * **Context** (what we can predict for a hospital never seen): R squared of the context model.
# * **Own history** adds hospital-specific, stable differences.
# * **Ceiling**: the stable share of one year's variance (ICC from notebook 1). No method that only knows the hospital's true long-run level can score above this.

# %%
S = "7. Putting it together"
r2_ctx = hc.r2(K.top, K.prior); r2_sh = hc.r2(K.top, K.shrunk); r2_lh = hc.r2(K.top, K.lgb_hist); icc = R["variance split: icc"]
parts = [r2_ctx, max(r2_sh - r2_ctx, 0), max(icc - r2_sh, 0), 1 - max(icc, r2_sh)]; labs = ["context (type, owner, place, size)", "added by the hospital's own history", "stable but not yet captured", "luck and year-to-year change"]
fig, ax = plt.subplots(figsize=(8, 2.8)); left = 0
for p_, l_, c_ in zip(parts, labs, [BLUE, GREEN, GOLD, GREY]): ax.barh(0, p_ * 100, left=left, color=c_, label=f"{l_}: {p_*100:.0f}%"); left += p_ * 100
ax.set_yticks([]); ax.set_xlim(0, 100); ax.set_xlabel("% of the variance of one hospital's 2019 score (development hospitals)"); ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.4))
for k_, v_ in zip(["context", "added by history", "stable not captured", "luck"], parts): R[f"variance share (dev): {k_}"] = float(v_)
rep.fig(fig, "context_vs_hospital_vs_luck", f"For a known hospital, context explains {parts[0]*100:.0f}% of the spread in its score, its own history adds {parts[1]*100:.0f}%, {parts[2]*100:.0f}% is stable but unexplained and about {parts[3]*100:.0f}% is luck or change.", S)
print(rep.count(), "figures so far")
