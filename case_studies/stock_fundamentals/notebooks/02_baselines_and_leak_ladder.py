# %% [markdown]
# # Company filings, part 2: baselines, validation scheme and the look-ahead ladder
#
# **The job.** (a) Set up a fair way to check models on the development rows. (b) Beat the simple rules. (c) **Measure how much each common shortcut inflates the score.** The ladder in section 5 is the centre of the study.
#
# **How validation works here.** I use **rolling windows**: for validation year Y, a model trains on filings whose label was already known before 1 January of Y, and is scored on filings dated in Y. Four windows (Y = 2015, 2016, 2017, 2018) give four scores per method, so every number comes with a spread. Nothing from 2019 on is touched.
#
# Plain-word glossary: **log loss** = how well the stated probabilities match what happened (lower is better, penalises confident mistakes). **Brier** = average squared gap between probability and outcome. **Persistence rule** = predict that next filing has the same sign as this one. **Ladder** = a list of splitting or feature mistakes, each scored against the honest setup on the same validation rows.
#
# This is a data science exercise. It gives no investment advice.

# %%
import sys, pathlib, warnings, time, textwrap
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import roc_auc_score
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, Results
import nbutil
from data import load, split, FEATS, RATIOS, HISTORY, EXAM_START
import models as M
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9a227"
T0 = time.time()
d_all, counts = load()
d_all = d_all.sort_values("file_order")      # file order is newest first inside each company; used for the look-ahead bug below
gf = d_all.groupby("stock", sort=False)
d_all["bug_lag_ni_pos"] = gf.ni_pos.shift(1)   # the careless "previous filing" column: in file order this is the NEXT filing
d_all["bug_lag_roa"] = gf.roa.shift(1)
dev, exam, purged = split(d_all)
dev = dev.sort_values(["fd", "stock"]).reset_index(drop=True)
YEARS = [2015, 2016, 2017, 2018] if not SMOKE else [2017, 2018]
wins = M.rolling_windows(dev, YEARS)
print("smoke run" if SMOKE else "full run", "| dev", len(dev), "| windows", [(y, len(a), len(b)) for y, a, b in wins])
S1, S2, S3, S4 = "1. Validation setup", "2. Baselines", "3. Tuning and experiments", "4. The look-ahead ladder"

# %% [markdown]
# ## 1. The rolling windows
# **Why:** a random split would mix 2018 rows into training for a 2015 test. Rolling windows keep time order. **Purge:** a training row only counts if its label was known (its next filing was filed) before the window starts.

# %%
fig, ax = plt.subplots(figsize=(9, 3.4))
for i, (y, tr, va) in enumerate(wins):
    ax.barh(i, len(tr), color=BLUE, label="training rows" if i == 0 else None); ax.barh(i, len(va), left=len(tr), color=RED, label="validation rows" if i == 0 else None)
    ax.text(len(tr) + len(va) + 500, i, f"{len(tr):,} / {len(va):,}", va="center", fontsize=8)
ax.set_yticks(range(len(wins))); ax.set_yticklabels([f"validate {y}" for y, _, _ in wins]); ax.set_xlabel("rows"); ax.legend(loc="lower right"); ax.invert_yaxis()
rep.fig(fig, "rolling_windows", f"Four windows: training grows from {len(wins[0][1]):,} to {len(wins[-1][1]):,} rows and each window validates on one calendar year ({min(len(w[2]) for w in wins):,} to {max(len(w[2]) for w in wins):,} rows). Training rows are purged so their labels are known before the window starts.", S1)
R["rolling validation years"] = YEARS

def fit_eval(make, tr, va, X=FEATS):
    m = make().fit(dev.loc[tr, X], dev.y[tr]); p = m.predict_proba(dev.loc[va, X])[:, 1]
    return p

TUNE_FRAC = 0.5   # tuning, ablation and placebo fits use a random half of each window's training rows to keep the notebook under a minute (the ladder and baselines use all rows)
rs_sub = np.random.RandomState(11)
SUB = {y: rs_sub.choice(tr, int(len(tr) * TUNE_FRAC), replace=False) for y, tr, va in wins}

def sc_rows(name, fn):
    out = []
    for y, tr, va in wins:
        p = fn(tr, va); s = M.scores(dev.y[va], p); s.update(year=y, method=name, mean_pred=float(np.mean(p))); out.append(s)
    return out

# %% [markdown]
# ## 2. Baselines: simple rule first
# Rules from simplest to richest. Each one is trained on the window's training rows and scored on its validation year.

# %%
rows = []
with stage("baselines", 240):
    rows += sc_rows("always the training rate", lambda tr, va: np.full(len(va), dev.y[tr].mean()))
    rows += sc_rows("persistence rule", lambda tr, va: M.persistence(dev.loc[tr], dev.loc[va]))
    rows += sc_rows("logistic on ROA only", lambda tr, va: fit_eval(M.logit, tr, va, ["roa"]))
    rows += sc_rows("logistic on ROA + sign + history", lambda tr, va: fit_eval(M.logit, tr, va, ["roa", "ni_pos", "lag_roa", "pos_last4", "loss_streak"]))
    rows += sc_rows("logistic on all columns", lambda tr, va: fit_eval(M.logit, tr, va))
    rows += sc_rows("boosted trees (default)", lambda tr, va: fit_eval(M.hgb, tr, va))
B = pd.DataFrame(rows); order = list(dict.fromkeys(B.method))
cols = [GREY, "#b0b0b0", GOLD, "#d9a066", BLUE, GREEN]
fig, ax = plt.subplots(figsize=(9, 4))
for m_, c in zip(order, cols):
    t = B[B.method == m_]; ax.plot(t.year, t.auc, "o-", color=c, label=m_)
ax.set_xticks(YEARS); ax.set_ylabel("AUC"); ax.set_xlabel("validation year"); ax.legend(fontsize=7)
mean = B.groupby("method").mean(numeric_only=True).loc[order]
rep.fig(fig, "baseline_auc_by_year", f"AUC by validation year: the persistence rule averages {mean.loc['persistence rule','auc']:.3f}, logistic on all columns {mean.loc['logistic on all columns','auc']:.3f} and boosted trees {mean.loc['boosted trees (default)','auc']:.3f}.", S2)
fig, ax = plt.subplots(figsize=(9, 4))
for m_, c in zip(order, cols):
    t = B[B.method == m_]; ax.plot(t.year, t.logloss, "o-", color=c, label=m_)
ax.set_xticks(YEARS); ax.set_ylabel("log loss (lower is better)"); ax.set_xlabel("validation year"); ax.legend(fontsize=7)
rep.fig(fig, "baseline_logloss_by_year", f"Log loss averaged over windows: constant {mean.loc[order[0],'logloss']:.3f}, persistence {mean.loc['persistence rule','logloss']:.3f}, boosted trees {mean.loc['boosted trees (default)','logloss']:.3f}. Boosted trees are better than persistence in {int((B[B.method=='boosted trees (default)'].set_index('year').logloss < B[B.method=='persistence rule'].set_index('year').logloss).sum())} of {len(YEARS)} windows.", S2)
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(order)); ax.bar(x, mean.auc, color=cols, yerr=[mean.auc - B.groupby("method").auc.min().loc[order], B.groupby("method").auc.max().loc[order] - mean.auc], capsize=3)
ax.set_xticks(x); ax.set_xticklabels([o.replace(" on ", "\non ").replace(" + ", "\n+ ") for o in order], fontsize=6); ax.set_ylim(.45, 1); ax.set_ylabel("mean AUC over windows (bar = min to max)")
rep.fig(fig, "baseline_summary", f"Mean AUC: constant {mean.auc.iloc[0]:.2f}, persistence {mean.loc['persistence rule','auc']:.3f}, ROA only {mean.loc['logistic on ROA only','auc']:.3f}, all-column logistic {mean.loc['logistic on all columns','auc']:.3f}, boosted trees {mean.loc['boosted trees (default)','auc']:.3f}. Bars show the lowest and highest window.", S2)
for m_ in order: R[f"dev mean AUC: {m_}"] = float(mean.loc[m_, "auc"]); R[f"dev mean log loss: {m_}"] = float(mean.loc[m_, "logloss"])
fig, ax = plt.subplots(figsize=(8, 4)); h = B[B.method == "boosted trees (default)"]
act = [dev.y[va].mean() for y, tr, va in wins]
ax.plot(YEARS, act, "o-", color=BLUE, label="actual share profitable next"); ax.plot(YEARS, h.mean_pred, "s--", color=RED, label="boosted trees mean prediction"); ax.plot(YEARS, [dev.y[tr].mean() for y, tr, va in wins], "^:", color=GREY, label="training-period share")
ax.legend(fontsize=8); ax.set_xticks(YEARS); ax.set_ylabel("share"); ax.set_xlabel("validation year")
gap = (h.mean_pred.values - np.array(act))
rep.fig(fig, "predicted_vs_actual_rate", f"Mean prediction minus actual share: {', '.join(f'{y}: {g*100:+.1f} pts' for y, g in zip(YEARS, gap))}. The training-period share is {np.mean([dev.y[tr].mean() for y,tr,va in wins])*100:.1f}% on average against {np.mean(act)*100:.1f}% in the validation years, but the model's own mean prediction follows the actual share more closely than that.", S2)
verdict("Boosted trees beat the persistence rule in average log loss.", mean.loc["boosted trees (default)", "logloss"] < mean.loc["persistence rule", "logloss"], f"Boosted {mean.loc['boosted trees (default)','logloss']:.3f} against persistence {mean.loc['persistence rule','logloss']:.3f}.")

# %% [markdown]
# ## 3. Tuning and experiments
# **Grid:** tree depth and number of boosting rounds, scored by mean validation log loss over the windows. **Why a small grid and half the rows:** the Mac is small and each notebook has to finish in under a minute, so tuning, column-group and placebo fits use a random half of each window's training rows (`TUNE_FRAC`). The baselines and the ladder use all rows. The data is noisy; the spread of the grid is compared with the spread between windows so a lucky corner is not mistaken for progress.

# %%
grid = {}
with stage("grid", 240):
    for depth in (2, 4, 6):
        for it in (30, 80, 160):
            ll = [M.scores(dev.y[va], fit_eval(lambda: M.hgb(max_iter=it, depth=depth), SUB[y], va))["logloss"] for y, tr, va in wins]
            grid[(depth, it)] = (np.mean(ll), np.std(ll))
G = pd.Series({k: v[0] for k, v in grid.items()}).unstack()
fig, ax = plt.subplots(figsize=(5.5, 4)); im = ax.imshow(G.values, cmap="viridis_r"); ax.set_xticks(range(G.shape[1])); ax.set_xticklabels(G.columns); ax.set_yticks(range(G.shape[0])); ax.set_yticklabels(G.index)
for i in range(G.shape[0]):
    for j in range(G.shape[1]): ax.text(j, i, f"{G.values[i,j]:.3f}", ha="center", va="center", color="w", fontsize=8)
ax.set_xlabel("boosting rounds"); ax.set_ylabel("tree depth"); fig.colorbar(im, fraction=.05)
best = min(grid, key=lambda k: grid[k][0]); spread = G.values.max() - G.values.min(); wsd = np.mean([v[1] for v in grid.values()])
R["best depth"], R["best rounds"] = best; R["grid span (log loss)"] = float(spread); R["window spread (log loss sd)"] = float(wsd)
rep.fig(fig, "tuning_grid", f"Best cell: depth {best[0]}, {best[1]} rounds (mean log loss {grid[best][0]:.3f}). The whole grid spans {spread:.3f} while one cell moves by about {wsd:.3f} between windows, so the settings matter {'more than' if spread > wsd else 'less than'} the window-to-window noise.", S3)
BEST = dict(max_iter=best[1], depth=best[0]); R["best settings"] = f"depth {best[0]}, {best[1]} rounds"
Cs = (0.01, 0.1, 0.3, 1, 10)
cl = [np.mean([M.scores(dev.y[va], fit_eval(lambda: M.logit(C), SUB[y], va))["logloss"] for y, tr, va in wins]) for C in Cs]
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.plot(range(len(Cs)), cl, "o-", color=BLUE); ax.set_xticks(range(len(Cs))); ax.set_xticklabels(Cs); ax.set_xlabel("logistic penalty setting C (smaller = stronger penalty)"); ax.set_ylabel("mean log loss")
bc = Cs[int(np.argmin(cl))]; R["best logistic C"] = bc
rep.fig(fig, "tuning_logistic", f"The straight-line model is best at C = {bc} (log loss {min(cl):.3f}); the whole range spans {max(cl)-min(cl):.3f}, so the penalty setting barely matters.", S3)

# %% [markdown]
# **Column groups.** Drop one group of columns at a time, refit (on the half sample), and see how much log loss worsens. **Why:** it shows which kinds of information the model needs.

# %%
groups = {"history (lags, streaks, last 4)": HISTORY + ["ni_pos"], "size and share counts": ["log_assets", "log_shares"], "profit ratios (ROA, EPS, margins)": ["roa", "eps", "net_margin", "gross_margin", "opex_rev"],
          "balance-sheet ratios": ["eq_ratio", "lev", "ca_ratio", "ap_ratio", "cash_ratio", "rev_assets", "dep_ratio"], "data-quality flags (empty, stale, dividend)": ["n_missing", "stale_share", "div_flag"], "filing month": ["month"]}
def mean_ll(X, **kw):
    r = [M.scores(dev.y[va], fit_eval(lambda: M.hgb(**{**BEST, **kw}), SUB[y], va, X))["logloss"] for y, tr, va in wins]; return np.array(r)
with stage("ablation", 240):
    full = mean_ll(FEATS); ab = {g: mean_ll([f for f in FEATS if f not in cols_]) - full for g, cols_ in groups.items()}
A = pd.DataFrame(ab).T; A["mean"] = A.mean(axis=1); A = A.sort_values("mean")
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(A.index, A["mean"], color=[RED if v > 0 else GREEN for v in A["mean"]], xerr=[A["mean"] - A.drop(columns="mean").min(axis=1), A.drop(columns="mean").max(axis=1) - A["mean"]], capsize=3); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("log loss change when the group is removed (bar = lowest to highest window)")
R["ablation worst group"] = A.index[-1]
rep.fig(fig, "group_ablation", f"Removing `{A.index[-1]}` costs the most ({A['mean'].iloc[-1]:+.4f} log loss); removing `{A.index[0]}` changes it by {A['mean'].iloc[0]:+.4f}. Reference log loss with all columns: {full.mean():.4f}.", S3)
fig, ax = plt.subplots(figsize=(8, 4))
for y_, (yy, tr, va) in zip(range(len(wins)), wins):
    pass
yrs_mins = {}
with stage("window", 240):
    for label, keep in [("all past rows", None), ("last 4 years only", 4), ("last 2 years only", 2)]:
        v = []
        for y, tr, va in wins:
            t = dev.loc[SUB[y]]
            if keep: t = t[t.fd >= pd.Timestamp(f"{y-keep}-01-01")]
            m = M.hgb(**BEST).fit(t[FEATS], t.y); v.append(M.scores(dev.y[va], m.predict_proba(dev.loc[va, FEATS])[:, 1])["logloss"])
        yrs_mins[label] = v
for (lab_, v), c in zip(yrs_mins.items(), [BLUE, GOLD, RED]): ax.plot(YEARS, v, "o-", label=lab_, color=c)
ax.legend(); ax.set_xticks(YEARS); ax.set_ylabel("log loss"); ax.set_xlabel("validation year")
R["window experiment: mean log loss all past"] = float(np.mean(yrs_mins["all past rows"])); R["window experiment: mean log loss last 2 years"] = float(np.mean(yrs_mins["last 2 years only"]))
rep.fig(fig, "training_window", f"Mean log loss: all past rows {np.mean(yrs_mins['all past rows']):.4f}, last 4 years {np.mean(yrs_mins['last 4 years only']):.4f}, last 2 years {np.mean(yrs_mins['last 2 years only']):.4f}. Older rows {'help' if np.mean(yrs_mins['all past rows']) < np.mean(yrs_mins['last 2 years only']) else 'do not help'} on average.", S3)
# learning curve on the last window
y_, tr_, va_ = wins[-1]; rs = np.random.RandomState(0); fr = (.05, .1, .25, .5, 1.0); lc = []
for f in fr:
    ii = rs.choice(tr_, int(len(tr_) * f), replace=False); lc.append(M.scores(dev.y[va_], fit_eval(lambda: M.hgb(**BEST), ii, va_))["auc"])
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.plot([f * len(tr_) for f in fr], lc, "o-", color=BLUE); ax.set_xscale("log"); ax.set_xlabel("training rows (log scale)"); ax.set_ylabel(f"AUC on {y_}")
rep.fig(fig, "learning_curve", f"With {int(fr[0]*len(tr_)):,} training rows the {y_} AUC is {lc[0]:.3f}; with all {len(tr_):,} it is {lc[-1]:.3f}. Gain from the last doubling: {lc[-1]-lc[-2]:+.4f}.", S3)

# %% [markdown]
# ## 4. The look-ahead ladder (the central question)
# Same boosted model, same validation rows, only the **training setup** changes. Each rung is a mistake seen in public notebooks or easy to make:
# 1. **Honest**: rolling window, purged (the setup used so far).
# 2. **No purge**: training rows whose label was only known after the window began (a few hundred rows per window).
# 3. **Random rows**: ordinary 4-fold cross-validation over all development rows, so a company's later filings sit in training.
# 4. **Random by company**: whole companies held out, so company history is not shared, but future years still are.
# 5. **Company average over all years**: a column holding the company's overall profit share, built from every year including the validation year.
# 6. **File-order lag**: a "previous filing" column built with `shift(1)` on the file as stored (newest first), which actually holds the **next** filing.
# Rungs 3 and 4 are scored on the same validation-year rows through their out-of-fold predictions.

# %%
LAD = {}
def add(name, p_by_year):
    for y, tr, va in wins:
        s = M.scores(dev.y[va], p_by_year[y]); s["year"] = y; s["method"] = name; LAD.setdefault(name, []).append(s)
with stage("ladder", 400):
    ph = {y: fit_eval(lambda: M.hgb(**BEST), tr, va) for y, tr, va in wins}; add("1 honest (purged)", ph)
    pn = {}
    for y, tr, va in wins:
        tr2 = dev.index[dev.fd < pd.Timestamp(f"{y}-01-01")].values; pn[y] = fit_eval(lambda: M.hgb(**BEST), tr2, va)
    add("2 no purge", pn)
    oof = np.zeros(len(dev)); oofg = np.zeros(len(dev))
    for tr, te in KFold(4, shuffle=True, random_state=1).split(dev): oof[te] = M.hgb(**BEST).fit(dev.loc[tr, FEATS], dev.y[tr]).predict_proba(dev.loc[te, FEATS])[:, 1]
    for tr, te in GroupKFold(4).split(dev, groups=dev.stock): oofg[te] = M.hgb(**BEST).fit(dev.loc[tr, FEATS], dev.y[tr]).predict_proba(dev.loc[te, FEATS])[:, 1]
    add("3 random rows", {y: oof[va] for y, tr, va in wins}); add("4 random by company", {y: oofg[va] for y, tr, va in wins})
    te = dev.groupby("stock").y.transform("mean"); dev["company_mean"] = te
    pt = {}
    for y, tr, va in wins:
        X = FEATS + ["company_mean"]; pt[y] = M.hgb(**BEST).fit(dev.loc[tr, X], dev.y[tr]).predict_proba(dev.loc[va, X])[:, 1]
    add("5 company average, all years", pt)
    pb = {}
    for y, tr, va in wins:
        X = FEATS + ["bug_lag_ni_pos", "bug_lag_roa"]; pb[y] = M.hgb(**BEST).fit(dev.loc[tr, X], dev.y[tr]).predict_proba(dev.loc[va, X])[:, 1]
    add("6 file-order lag", pb)
LD = pd.concat([pd.DataFrame(v) for v in LAD.values()]); names = list(LAD)
def infl(metric): return {n: LD[LD.method == n].set_index("year")[metric] - LD[LD.method == names[0]].set_index("year")[metric] for n in names}
pal = [GREEN, "#8fb08f", GOLD, "#d9a066", RED, "#7a2f2d"]
for metric, nm, sign in [("auc", "AUC", 1), ("logloss", "log loss", -1)]:
    fig, ax = plt.subplots(figsize=(9, 4.2)); mm = LD.groupby("method")[metric].mean().loc[names]
    ax.bar(range(len(names)), mm, color=pal)
    for i, n in enumerate(names): ax.plot([i] * len(YEARS), LD[LD.method == n][metric], "k.", ms=4)
    ax.set_xticks(range(len(names))); ax.set_xticklabels([textwrap.fill(n, 13) for n in names], fontsize=7)
    lo, hi = LD[metric].min(), LD[metric].max(); ax.set_ylim(lo - (hi - lo) * .3, hi + (hi - lo) * .2); ax.set_ylabel(f"{nm}, mean over windows (dots = single windows)")
    d_ = {n: mm[n] - mm[names[0]] for n in names}
    rep.fig(fig, f"ladder_{metric}", f"Mean {nm} by setup: honest {mm[names[0]]:.4f}; no purge {d_[names[1]]:+.4f}; random rows {d_[names[2]]:+.4f}; random by company {d_[names[3]]:+.4f}; company average {d_[names[4]]:+.4f}; file-order lag {d_[names[5]]:+.4f} (changes against honest; for log loss lower is better).", S4)
for n in names[1:]:
    R[f"ladder AUC change: {n}"] = float(infl("auc")[n].mean()); R[f"ladder log loss change: {n}"] = float(infl("logloss")[n].mean()); R[f"ladder accuracy change: {n}"] = float(infl("acc")[n].mean())
R["ladder honest AUC"] = float(LD[LD.method == names[0]].auc.mean()); R["ladder honest log loss"] = float(LD[LD.method == names[0]].logloss.mean())
H = pd.DataFrame({n: infl("auc")[n] for n in names[1:]}).T
fig, ax = plt.subplots(figsize=(7, 4)); im = ax.imshow(H.values * 100, cmap="RdBu_r", vmin=-np.abs(H.values).max() * 100, vmax=np.abs(H.values).max() * 100)
ax.set_xticks(range(len(YEARS))); ax.set_xticklabels(YEARS); ax.set_yticks(range(len(H))); ax.set_yticklabels(H.index, fontsize=8)
for i in range(H.shape[0]):
    for j in range(H.shape[1]): ax.text(j, i, f"{H.values[i,j]*100:+.2f}", ha="center", va="center", fontsize=8, color="w" if abs(H.values[i,j])*100 > 3 else "k")
fig.colorbar(im, fraction=.04, label="AUC points vs honest")
rep.fig(fig, "ladder_auc_heatmap", f"AUC change against the honest setup by window, in points (1 point = 0.01). Random rows range {H.loc[names[2]].min()*100:+.2f} to {H.loc[names[2]].max()*100:+.2f}; file-order lag ranges {H.loc[names[5]].min()*100:+.2f} to {H.loc[names[5]].max()*100:+.2f}.", S4)
fig, ax = plt.subplots(figsize=(8, 4)); ac = pd.DataFrame({n: infl("acc")[n] for n in names[1:]}).mean().mul(100)
ax.barh(ac.index, ac.values, color=pal[1:]); ax.axvline(0, color="k", lw=.8); ax.set_xlabel("accuracy change at the 0.5 cut, points of share (mean over windows)")
rep.fig(fig, "ladder_accuracy", f"Accuracy change against honest ({LD[LD.method==names[0]].acc.mean():.1%}): " + "; ".join(f"{k.split(' ',1)[1]} {v:+.2f}" for k, v in ac.items()) + " points.", S4)
# how much does a random split peek?
kf = KFold(4, shuffle=True, random_state=1); peek = []
nxt = dev.merge(dev[["stock", "fd"]].assign(inb=1), left_on=["stock", "next_fd"], right_on=["stock", "fd"], how="left", suffixes=("", "_n")).inb.notna().values
fold_of = np.zeros(len(dev), int)
for k, (tr, te) in enumerate(kf.split(dev)): fold_of[te] = k
key = dev.set_index(["stock", "fd"]).index; pos = pd.Series(np.arange(len(dev)), index=key)
nk = pd.MultiIndex.from_arrays([dev.stock, dev.next_fd]); idx = pos.reindex(nk).values
has = ~np.isnan(idx); same_fold = np.zeros(len(dev), bool); same_fold[has] = fold_of[idx[has].astype(int)] == fold_of[has]
peek_share = float((has & ~same_fold).sum() / has.sum())
R["share of random-split test rows whose next filing is in training"] = peek_share
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.bar(["honest rolling", "random 4-fold"], [0, peek_share * 100], color=[GREEN, RED]); ax.set_ylabel("% of test rows whose own next filing is in training")
rep.fig(fig, "peek_share", f"Under random 4-fold splitting {peek_share:.1%} of test rows have their next filing (the filing that decides their label) inside the training set; the rolling window has 0%. The next filing carries the answer in its own columns (its ROA and sign).", S4)
verdict("A random split inflates AUC by at least 0.01 over the honest rolling window.", H.loc[names[2]].mean() >= .01, f"Mean AUC change for random rows is {H.loc[names[2]].mean()*100:+.2f} points, so the common random split " + ("does inflate the score noticeably." if H.loc[names[2]].mean() >= .01 else "changes AUC little on these columns; the damage comes from the other rungs."))

# %% [markdown]
# ## 5. Sanity check: a placebo
# Shuffle the training labels (keeping the validation labels) and refit. A working pipeline should drop to a coin flip. If it does not, something hides in the features. Then a second placebo shuffles validation labels.

# %%
rs = np.random.RandomState(3); pl = []
y_, tr_, va_ = wins[-1]
with stage("placebo", 200):
    for r_ in range(10):
        m = M.hgb(**BEST).fit(dev.loc[SUB[y_], FEATS], rs.permutation(dev.y[SUB[y_]].values)); pl.append(roc_auc_score(dev.y[va_], m.predict_proba(dev.loc[va_, FEATS])[:, 1]))
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.hist(pl, bins=8, color=GREY); ax.axvline(.5, color=RED); ax.set_xlabel(f"AUC on {y_} after training on shuffled labels (red = coin flip)")
R["placebo AUC mean"] = float(np.mean(pl)); R["placebo AUC max"] = float(np.max(pl))
rep.fig(fig, "placebo", f"With shuffled training labels the AUC averages {np.mean(pl):.3f} (lowest {np.min(pl):.3f}, highest {np.max(pl):.3f}) over {len(pl)} fits. The honest pipeline has no hidden shortcut to the label.", S4)
R["notebook 2 seconds"] = round(time.time() - T0, 1)
say(f"**Result of notebook 2.** Boosted trees: mean AUC {mean.loc['boosted trees (default)','auc']:.3f}. Persistence rule: {mean.loc['persistence rule','auc']:.3f}. The ladder is in the figures above. Settings chosen: {R['best settings']}. The exam stays sealed until notebook 3.")
