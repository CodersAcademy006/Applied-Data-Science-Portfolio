# %% [markdown]
# # Ethereum forecast, part 2: rules first, then models, all tested in time order
#
# Part 1 found almost no memory in daily returns (a faint negative lag-1 link) and strong memory in the size of moves. This notebook turns that into forecasts and scores them honestly.
#
# **Rules of the test**
# * **Rolling-origin backtest.** Pretend it is a date in the past, fit on everything before it, forecast the next 180 days, score them. Then move the date forward and repeat. Four rounds. Each round trains on more history than the one before, like a real forecaster would.
# * **Labels stay in the past.** A training row's label is the return to the next close; the last training row's label is known at the close just before the first forecast. Nothing from a scored day leaks into training.
# * **The last 365 days are sealed.** Nothing here touches them. They are the final exam in part 3.
# * **The target** is tomorrow's log return. A price forecast is today's close times exp(forecast return). Scores are on both scales.
#
# **Words used here**
# * **Naive rule**: tomorrow's price equals today's close, which is a forecast return of exactly 0.
# * **Seasonal naive**: tomorrow's price equals the price a week before it (same weekday last week).
# * **MAE (mean absolute error)**: the average size of the miss. On the log scale 0.03 means about 3% off.
# * **Skill vs naive**: 1 minus (model MAE / naive MAE). Positive means better than naive, 0.02 means the average miss is 2% smaller.
# * **Ridge regression**: a straight-line model with a penalty (alpha) that shrinks its weights, which keeps it calm on noisy data.
# * **Gradient boosting (LightGBM)**: many small decision trees added one after another, each fixing the mistakes of the ones before.
# * **LSTM**: a small neural network that reads a window of recent days in order and keeps a memory. Here it is a tiny one with 8 memory units, written in numpy.
# * **Diebold-Mariano test**: asks whether the gap between two forecasts' errors is bigger than luck would give.
#
# **A fairness note.** Settings are chosen on these same four folds, so the dev numbers are a little optimistic for the models. Part 3 is the check.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from reportkit import Report, stage
from data import OUT_DIR, load_daily, EXAM_DAYS, FOLD_DAYS, N_FOLDS, SEED, knob
from features import make_xy, GROUPS
from models import (split_positions, rules, NAIVE, fit_predict, fit_predict_window, fit_predict_shuffled, fit_predict_lstm, score, abs_err, skill,
                    dm_test, block_bootstrap_mean, make_model)
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(OUT_DIR)
d = load_daily(); X, y, c = make_xy(d)
folds, exam = split_positions(len(X))
assert folds[-1][2] == exam[1], "the last scored block must end where the sealed exam starts"
test_idx = X.index[folds[0][1]:folds[-1][2]]
R = rules(d, 1).reindex(X.index)
naive_err = y.loc[test_idx].abs()
fold_names = [f"fold {i+1}" for i in range(N_FOLDS)]
def fold_idx(f): return X.index[f[1]:f[2]]
def pooled(fn): return pd.concat([fn(f) for f in folds])
def sk(pred): return skill(abs_err(pred, y), naive_err)
def sk_folds(pred): return [skill(abs_err(pred.loc[fold_idx(f)], y), y.loc[fold_idx(f)].abs()) for f in folds]
print(f"{len(X):,} usable days. Folds (train rows up to, scored rows):")
for i, f in enumerate(folds, 1):
    print(f"  fold {i}: train {X.index[0].date()} to {X.index[f[0]].date()} ({f[0]+1:,} rows) | scored {X.index[f[1]].date()} to {X.index[f[2]-1].date()}")
print(f"sealed exam: {X.index[exam[1]].date()} to {X.index[-1].date()} ({EXAM_DAYS} rows). Naive average miss on dev folds: {naive_err.mean()*100:.2f}%")
rep.result("dev days scored", len(test_idx)); rep.result("naive MAE dev (log)", naive_err.mean())
board = {}; allpred = {}

# %% [markdown]
# ## 1. The test, drawn
# **Why:** a schedule that quietly overlaps would make every number below too good. Drawing it makes an overlap visible.

# %%
fig, ax = plt.subplots(figsize=(11, 3.2)); t0 = X.index[0]
for i, (tl, a, b) in enumerate(folds):
    ax.barh(i, tl, left=0, color="#9ecae1", height=.55, label="training days" if i == 0 else None)
    ax.barh(i, b - a, left=a, color="#e6550d", height=.55, label="scored block" if i == 0 else None)
ax.barh(1.5, EXAM_DAYS, left=exam[1], color="#31a354", height=3.6, alpha=.25, label="sealed exam (part 3)")
ax.set_yticks(range(N_FOLDS)); ax.set_yticklabels(fold_names); ax.invert_yaxis(); ax.set_xlabel(f"row number (day 0 is {t0.date()})"); ax.legend(ncol=3, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.0))
rep.fig(fig, "schedule", f"Four folds, each scoring {FOLD_DAYS} days. Training grows from {folds[0][0]+1:,} to {folds[-1][0]+1:,} rows. The last scored day is {X.index[folds[-1][2]-1].date()}, the sealed exam starts {X.index[exam[1]].date()}.", "1. Test design")

# %% [markdown]
# ## 2. Dumb rules first
# **Why:** a model only means something if it beats rules that cost nothing. Each rule uses only data up to today's close.

# %%
rule_pred = {k: R.loc[test_idx, k] for k in R.columns}
rule_tab = pd.DataFrame({k: [abs_err(v.loc[fold_idx(f)], y).mean() for f in folds] for k, v in rule_pred.items()}, index=fold_names).T
rule_tab["mean"] = [abs_err(v, y).mean() for v in rule_pred.values()]
rule_tab.round(4)

# %%
order = rule_tab["mean"].sort_values().index
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(order, rule_tab.loc[order, "mean"] * 100, color=["#31a354" if k == NAIVE else "#bdbdbd" for k in order]); ax.invert_yaxis(); ax.set_xlabel("average miss per day (% of price), all four folds")
best_rule = next(k for k in order if k != NAIVE)
rep.fig(fig, "rule_scoreboard", f"The naive rule misses by {rule_tab.loc[NAIVE,'mean']*100:.2f}% a day. The best other rule is '{best_rule}' at {rule_tab.loc[best_rule,'mean']*100:.2f}% ({(1-rule_tab.loc[best_rule,'mean']/rule_tab.loc[NAIVE,'mean'])*100:+.1f}% vs naive); the worst is '{order[-1]}' at {rule_tab['mean'].max()*100:.2f}%. The same weekday last week misses by {rule_tab.loc['seasonal naive: same weekday last week','mean']*100:.2f}%.", "2. Rules")
rep.result("best rule on dev", best_rule); rep.result("naive MAE dev (%)", rule_tab.loc[NAIVE, "mean"] * 100)
for k in R.columns: rep.result(f"dev MAE {k} (log)", rule_tab.loc[k, "mean"])

# %%
sk_tab = pd.DataFrame({k: sk_folds(v) for k, v in rule_pred.items()}, index=fold_names).T.drop(NAIVE) * 100
fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(sk_tab, annot=True, fmt=".1f", cmap="RdBu", center=0, ax=ax, cbar_kws={"label": "skill vs naive (%)"}, vmin=-30, vmax=30)
rep.fig(fig, "rule_skill_by_fold", f"Skill of each rule against naive, fold by fold (blue is better than naive, red is worse). {int((sk_tab>0).sum().sum())} of {sk_tab.size} cells are positive; the best cell is {sk_tab.max().max():+.1f}% and the worst is {sk_tab.min().min():+.1f}%.", "2. Rules")

# %%
usd = pd.Series({k: score(v, y, c)["mae_usd"] for k, v in rule_pred.items()}).sort_values()
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(usd.index, usd.values, color=["#31a354" if k == NAIVE else "#bdbdbd" for k in usd.index]); ax.invert_yaxis(); ax.set_xlabel("average miss in dollars per day, all four folds")
rep.fig(fig, "rule_scoreboard_usd", f"In dollars the naive rule misses by {usd[NAIVE]:.0f} dollars a day, the best other rule by {usd.drop(NAIVE).min():.0f} dollars ({usd.drop(NAIVE).idxmin()}). Dollar errors are dominated by the high-price stretches, which is why part 2 tunes on the log scale.", "2. Rules")

# %% [markdown]
# ## 3. A first model: ridge on lagged returns, volume, range and weekday
# **Why:** linear models are the standard first try. Two settings matter: how many lagged returns it sees, and how strongly it is shrunk (alpha).

# %%
def lag_cols(k): return [f"r_lag{i}" for i in range(1, k + 1)] + [c_ for c_ in X.columns if not c_.startswith("r_lag")]
alphas = [1, 30, 300, 3000, 30000, 300000]; ks = [1, 3, 5, 10]
grid = pd.DataFrame({k: {a: sk(pooled(lambda f: fit_predict("ridge", X, y, f, lag_cols(k), alpha=a))) * 100 for a in alphas} for k in ks})
grid.columns.name = "lags"; grid.index.name = "alpha"
fig, ax = plt.subplots(figsize=(6.5, 4))
sns.heatmap(grid, annot=True, fmt=".2f", cmap="RdBu", center=0, ax=ax, cbar_kws={"label": "skill vs naive (%)"})
ba, bk = grid.stack().idxmax(); ba, bk = int(ba), int(bk)
rep.fig(fig, "ridge_grid", f"Ridge settings tried on the four folds: skill ranges from {grid.min().min():+.2f}% to {grid.max().max():+.2f}%. Best cell is alpha {ba} with {bk} lagged returns. Every cell sits within {max(abs(grid.min().min()), abs(grid.max().max())):.1f} percentage points of naive.", "3. Linear model")
rep.result("ridge alpha", ba); rep.result("ridge lags", bk); rep.result("ridge dev skill (%)", grid.loc[ba, bk])
ridge_kw = dict(alpha=ba)
ridge_pred = pooled(lambda f: fit_predict("ridge", X, y, f, lag_cols(bk), **ridge_kw)); allpred["ridge"] = ridge_pred
ar1_pred = pooled(lambda f: fit_predict("ridge", X, y, f, ["r_lag1"], alpha=1.0)); allpred["AR(1)"] = ar1_pred
print(f"ridge dev skill {sk(ridge_pred)*100:+.2f}%, AR(1) {sk(ar1_pred)*100:+.2f}%")

# %% [markdown]
# ## 4. Gradient boosting
# **Why:** trees can catch curved and interacting patterns a straight line cannot, such as "a big move after a calm spell". I keep them small (a handful of leaves) because there are only about 1,900 training days and the signal is faint.

# %%
leaves = [3, 5, 9]; ns = [50, 150, 400]
gb = pd.DataFrame({n: {lv: sk(pooled(lambda f: fit_predict("lgbm", X, y, f, leaves=lv, n=n))) * 100 for lv in leaves} for n in ns})
gb.columns.name = "trees"; gb.index.name = "leaves"
fig, ax = plt.subplots(figsize=(6.5, 3.6))
sns.heatmap(gb, annot=True, fmt=".2f", cmap="RdBu", center=0, ax=ax, cbar_kws={"label": "skill vs naive (%)"})
bl, bn = gb.stack().idxmax(); bl, bn = int(bl), int(bn)
rep.fig(fig, "lgbm_grid", f"Boosting settings tried: skill ranges from {gb.min().min():+.2f}% to {gb.max().max():+.2f}%. Best is {bl} leaves and {bn} trees. Bigger forests {'help' if gb.iloc[:, -1].mean() > gb.iloc[:, 0].mean() else 'hurt'}: the 400-tree column averages {gb.iloc[:, -1].mean():+.2f}% against {gb.iloc[:, 0].mean():+.2f}% for 50 trees.", "4. Boosting")
rep.result("lgbm leaves", bl); rep.result("lgbm trees", bn); rep.result("lgbm dev skill (%)", gb.loc[bl, bn])
lgbm_kw = dict(leaves=bl, n=bn)
lgbm_pred = pooled(lambda f: fit_predict("lgbm", X, y, f, **lgbm_kw)); allpred["boosting"] = lgbm_pred

# %% [markdown]
# ## 5. A small LSTM
# **Why:** the original project used an LSTM, so it gets a fair chance here: a window of the last T days (return, change in volume, range), 8 memory units, one output. It is trained with Adam, with the most recent 15% of its training rows held back to stop early. It runs on the CPU in well under a second per fit.

# %%
hs = [4, 8, 16]; Ts = [5, 10, 20]; seeds = knob([0, 1], [0])
lg = pd.DataFrame({T: {h: np.mean([sk(pooled(lambda f: fit_predict_lstm(X, y, f, T=T, hidden=h, seed=s))) for s in seeds]) * 100 for h in hs} for T in Ts})
lg.columns.name = "window (days)"; lg.index.name = "memory units"
fig, ax = plt.subplots(figsize=(6.5, 3.6))
sns.heatmap(lg, annot=True, fmt=".2f", cmap="RdBu", center=0, ax=ax, cbar_kws={"label": "skill vs naive (%)"})
bh, bT = lg.stack().idxmax(); bh, bT = int(bh), int(bT)
rep.fig(fig, "lstm_grid", f"LSTM sizes tried (average of {len(seeds)} seeds): skill ranges from {lg.min().min():+.2f}% to {lg.max().max():+.2f}%. Best is {bh} memory units with a {bT}-day window.", "5. LSTM")
rep.result("lstm hidden", bh); rep.result("lstm window", bT)
lstm_pred = pd.concat([pd.concat([fit_predict_lstm(X, y, f, T=bT, hidden=bh, seed=s) for f in folds]).rename(s) for s in range(5)], axis=1)
allpred["LSTM"] = lstm_pred.mean(axis=1)
lstm_each = [sk(lstm_pred[s]) * 100 for s in lstm_pred]
rep.result("lstm dev skill, mean of 5 seeds (%)", np.mean(lstm_each)); rep.result("lstm dev skill, seed spread (%)", float(np.std(lstm_each)))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
hist = []
for s in range(3):
    p_, h_ = fit_predict_lstm(X, y, folds[-1], T=bT, hidden=bh, seed=s, return_hist=True); hist.append(h_)
    ax[0].plot([a for a, _ in h_], color="#4c78a8", alpha=.7, label="training loss" if s == 0 else None); ax[0].plot([b for _, b in h_], color="#e6550d", alpha=.7, label="held-back loss" if s == 0 else None)
ax[0].set_xlabel("epoch"); ax[0].set_ylabel("squared error (scaled units)"); ax[0].legend()
ax[1].hist(lstm_each, bins=6, color="#9ecae1"); ax[1].axvline(0, color="k", ls="--", lw=.8); ax[1].set_xlabel("dev skill vs naive (%) of 5 seeds"); ax[1].set_ylabel("seeds"); ax[1].yaxis.set_major_locator(plt.MaxNLocator(integer=True))
stops = [len(h_) for h_ in hist]
rep.fig(fig, "lstm_training", f"Training loss keeps falling while the held-back loss flattens early: training stopped after {min(stops)} to {max(stops)} epochs. Across 5 seeds the dev skill runs from {min(lstm_each):+.2f}% to {max(lstm_each):+.2f}%, so one seed can look better or worse than the next by chance.", "5. LSTM")

# %% [markdown]
# ## 6. Everyone on one scoreboard

# %%
allpred["best rule: " + best_rule] = rule_pred[best_rule]; allpred["seasonal naive"] = rule_pred["seasonal naive: same weekday last week"]
names = ["seasonal naive", "best rule: " + best_rule, "AR(1)", "ridge", "boosting", "LSTM"]
skf = pd.DataFrame({n: sk_folds(allpred[n]) for n in names}, index=fold_names).T * 100
skf["pooled"] = [sk(allpred[n]) * 100 for n in names]
fig, ax = plt.subplots(figsize=(10, 4))
ax.axvline(0, color="k", lw=.8)
pn = names[1:]          # seasonal naive is 170% worse than naive and would squash the axis; its numbers are in the takeaway
for j, f_ in enumerate(fold_names):
    ax.scatter(skf.loc[pn, f_], range(len(pn)), s=40, label=f_, alpha=.8)
ax.scatter(skf.loc[pn, "pooled"], range(len(pn)), marker="D", s=70, color="k", label="pooled", zorder=5)
ax.set_yticks(range(len(pn))); ax.set_yticklabels(pn); ax.invert_yaxis(); ax.set_xlabel("skill vs naive (%): right of 0 beats naive"); ax.legend(fontsize=8, ncol=5, loc="lower center", bbox_to_anchor=(.5, 1))
bestm = skf["pooled"].idxmax()
rep.fig(fig, "model_scoreboard", f"Pooled skill vs naive (seasonal naive, off the chart, is in the list but not drawn): " + ", ".join(f"{n} {skf.loc[n,'pooled']:+.2f}%" for n in names) + f". Best is {bestm}. Folds disagree on sign for {int(((skf[fold_names]>0).sum(axis=1).between(1, N_FOLDS-1)).sum())} of {len(names)} models.", "6. Scoreboard")
for n in names: rep.result(f"dev skill {n} (%)", skf.loc[n, "pooled"])

# %%
rows = []
base_e = {n: abs_err(allpred[n], y) for n in names}
fig, ax = plt.subplots(figsize=(10, 3.8))
for i, n in enumerate(names):
    dlt = (naive_err - base_e[n].reindex(naive_err.index)).values       # positive: model beats naive that day
    bs = block_bootstrap_mean(dlt, 10)
    lo_, hi_ = np.percentile(bs, [2.5, 97.5]) * 100; m_ = dlt.mean() * 100
    _, pdm = dm_test(naive_err, base_e[n].reindex(naive_err.index)); rows.append((n, m_, lo_, hi_, pdm))
    if i > 0: ax.errorbar(m_, i - 1, xerr=[[m_ - lo_], [hi_ - m_]], fmt="o", color="#e6550d" if lo_ > 0 else "#4c78a8", capsize=4)
ax.axvline(0, color="k", ls="--", lw=.8); ax.set_yticks(range(len(names) - 1)); ax.set_yticklabels(names[1:]); ax.invert_yaxis(); ax.set_xlabel("average daily gain over naive, in percentage points of price (95% block-bootstrap range)")
fr = pd.DataFrame(rows, columns=["model", "gain", "lo", "hi", "dm_p"]).set_index("model")
rep.fig(fig, "gain_forest", f"Gain over naive with a 95% range (seasonal naive, far below zero, is not drawn): seasonal naive {fr.loc[names[0],'gain']:+.3f}; " + "; ".join(f"{n} {fr.loc[n,'gain']:+.3f} ({fr.loc[n,'lo']:+.3f} to {fr.loc[n,'hi']:+.3f})" for n in names[2:]) + f". {int((fr.lo>0).sum())} of {len(names)} ranges sit fully above zero (orange).", "6. Scoreboard")
for n in names: rep.result(f"dev DM p vs naive {n}", fr.loc[n, "dm_p"])

# %% [markdown]
# ## 7. Which inputs matter? Dropping one group at a time
# **Why:** if a group of inputs carries the signal, removing it hurts. If removing it changes nothing, the group was not helping.

# %%
base_sk = {"ridge": sk(allpred["ridge"]) * 100, "boosting": sk(allpred["boosting"]) * 100}
rows = {}
for g_, cols_ in GROUPS.items():
    keep = [c_ for c_ in X.columns if c_ not in cols_]
    rows[g_] = {"ridge": sk(pooled(lambda f: fit_predict("ridge", X, y, f, keep, **ridge_kw))) * 100 - base_sk["ridge"],
                "boosting": sk(pooled(lambda f: fit_predict("lgbm", X, y, f, keep, **lgbm_kw))) * 100 - base_sk["boosting"]}
ab = pd.DataFrame(rows).T
fig, ax = plt.subplots(figsize=(9, 3.8)); ab.plot.barh(ax=ax, color=["#4c78a8", "#e6550d"]); ax.axvline(0, color="k", lw=.7); ax.invert_yaxis(); ax.set_xlabel("change in skill when the group is removed (percentage points)")
rep.fig(fig, "group_ablation", f"Removing a group of inputs moves skill by at most {ab.abs().max().max():.2f} percentage points. The group whose removal hurts ridge most is '{ab['ridge'].idxmin()}' ({ab['ridge'].min():+.2f}); for boosting it is '{ab['boosting'].idxmin()}' ({ab['boosting'].min():+.2f}).", "7. What the models use")

# %% [markdown]
# ## 8. How much history? Expanding or rolling window
# **Why:** crypto changed a lot between 2018 and 2022. A model that forgets old years might do better than one that remembers everything.

# %%
wins = [250, 500, 1000, None]
wr = {}
for w in wins:
    for nm, kind, kw in (("ridge", "ridge", ridge_kw), ("boosting", "lgbm", lgbm_kw)):
        pr = pooled(lambda f: fit_predict(kind, X, y, f, **kw) if w is None else fit_predict_window(kind, X, y, f, w, **kw))
        wr[(nm, "all history" if w is None else f"last {w} days")] = sk(pr) * 100
wdf = pd.Series(wr).unstack(0)[["ridge", "boosting"]].reindex(["last 250 days", "last 500 days", "last 1000 days", "all history"])
fig, ax = plt.subplots(figsize=(8, 3.6)); wdf.plot.bar(ax=ax, color=["#4c78a8", "#e6550d"]); ax.axhline(0, color="k", lw=.7); ax.set_ylabel("skill vs naive (%)"); plt.setp(ax.get_xticklabels(), rotation=0)
rep.fig(fig, "window_length", f"Skill by training window: ridge from {wdf['ridge'].min():+.2f}% to {wdf['ridge'].max():+.2f}%, boosting from {wdf['boosting'].min():+.2f}% to {wdf['boosting'].max():+.2f}%. The best choice for ridge is '{wdf['ridge'].idxmax()}' and for boosting '{wdf['boosting'].idxmax()}'.", "8. Experiments")

# %% [markdown]
# ## 9. Is the skill real? A shuffled-target test
# **Why:** a model always finds some pattern in noise. I train each model on targets whose order in time has been shuffled (so features and target no longer belong together) and score it the same way. If the real model does not stand out from these, its skill is what noise gives for free.

# %%
nsh = knob(25, 4)
null = {nm: [sk(pooled(lambda f: fit_predict_shuffled(kind, X, y, f, s, **kw))) * 100 for s in range(nsh)] for nm, kind, kw in (("ridge", "ridge", ridge_kw), ("boosting", "lgbm", lgbm_kw))}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for a_, nm in zip(ax, null):
    a_.hist(null[nm], bins=10, color="#bdbdbd"); a_.axvline(base_sk[nm], color="#e6550d", lw=2, label=f"real model {base_sk[nm]:+.2f}%"); a_.set_title(nm); a_.set_xlabel("skill vs naive (%) with shuffled targets"); a_.legend(fontsize=8)
ax[0].set_ylabel("shuffles")
pr_ = {nm: (np.array(null[nm]) >= base_sk[nm]).mean() for nm in null}
rep.fig(fig, "shuffled_null", f"With the link between features and target destroyed, ridge scores {np.mean(null['ridge']):+.2f}% on average (range {min(null['ridge']):+.2f} to {max(null['ridge']):+.2f}) and boosting {np.mean(null['boosting']):+.2f}% ({min(null['boosting']):+.2f} to {max(null['boosting']):+.2f}). The real models score {base_sk['ridge']:+.2f}% and {base_sk['boosting']:+.2f}%; the share of shuffles that match or beat them is {pr_['ridge']:.2f} (ridge) and {pr_['boosting']:.2f} (boosting).", "8. Experiments")
rep.result("shuffle share >= real ridge", pr_["ridge"]); rep.result("shuffle share >= real boosting", pr_["boosting"])

# %% [markdown]
# ## 10. Do the forecasts line up with what happened?
# **Why:** a forecast can be small but well aimed. Regress the actual return on the forecast: a slope near 1 means the forecast size is right, near 0 means it is noise.

# %%
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True); slopes = {}
for a_, nm in zip(ax, ["AR(1)", "ridge", "boosting"]):
    p_ = allpred[nm].loc[test_idx]; yy = y.loc[test_idx]
    lr_ = stats.linregress(p_, yy); slopes[nm] = (lr_.slope, lr_.stderr, lr_.rvalue ** 2)
    a_.scatter(p_ * 100, yy * 100, s=4, alpha=.4, color="#4c78a8"); xs = np.linspace(p_.min(), p_.max(), 10); a_.plot(xs * 100, (lr_.intercept + lr_.slope * xs) * 100, color="#e6550d", lw=2)
    a_.set_title(f"{nm}: slope {lr_.slope:.2f}"); a_.set_xlabel("forecast return (%)"); a_.set_ylim(-20, 20)
ax[0].set_ylabel("actual return (%)")
rep.fig(fig, "forecast_vs_actual", f"Slope of actual on forecast: " + ", ".join(f"{k} {v[0]:.2f} (+-{1.96*v[1]:.2f}), R-squared {v[2]*100:.2f}%" for k, v in slopes.items()) + ". The forecasts explain well under 1% of the variation of returns.", "9. Calibration")
for k, v in slopes.items(): rep.result(f"dev calibration slope {k}", v[0]); rep.result(f"dev R2 {k} (%)", v[2] * 100)

# %% [markdown]
# ## 11. Direction: up or down?
# **Why:** some users care less about the size of the miss and more about whether the sign is right. The yardstick is the share of up days (always guessing "up").

# %%
def dir_acc(pred_up, idx): return float((pred_up.loc[idx] == (y.loc[idx] > 0)).mean())
dirs = {"always up": pd.Series(True, index=test_idx), "yesterday's direction": R.loc[test_idx, "repeat today's move"] > 0, "reverse yesterday": R.loc[test_idx, "repeat today's move"] < 0,
        "AR(1)": allpred["AR(1)"].loc[test_idx] > 0, "ridge": allpred["ridge"].loc[test_idx] > 0, "boosting": allpred["boosting"].loc[test_idx] > 0, "LSTM": allpred["LSTM"].loc[test_idx] > 0}
dirs["logistic"] = pooled(lambda f: fit_predict("logit", X, y, f)).loc[test_idx] > .5
dirs["boosted classifier"] = pooled(lambda f: fit_predict("lgbm_clf", X, y, f)).loc[test_idx] > .5
da = pd.Series({k: dir_acc(v, test_idx) for k, v in dirs.items()}) * 100; ne = len(test_idx)
fig, ax = plt.subplots(figsize=(10, 4)); ax.barh(da.index, da.values, xerr=1.96 * np.sqrt(.25 / ne) * 100, color="#9ecae1", capsize=3); ax.axvline(50, color="k", ls="--", lw=.8); ax.set_xlim(40, 60); ax.invert_yaxis(); ax.set_xlabel("days with the right direction (%), error bar = coin-flip noise")
rep.fig(fig, "direction_accuracy", f"Right direction on {da.min():.1f}% to {da.max():.1f}% of {ne} days. Always saying 'up' gets {da['always up']:.1f}%. The best is '{da.idxmax()}' at {da.max():.1f}%, {(da.max()-50)/(1.96*np.sqrt(.25/ne)*100):.1f} times the coin-flip noise width above 50%.", "10. Direction")
rep.result("dev direction always up (%)", da["always up"]); rep.result("dev direction best (%)", da.max()); rep.result("dev direction best model", da.idxmax())

# %% [markdown]
# ## 12. How far ahead? Skill against horizon
# **Why:** tomorrow is the hardest horizon for a model because day-to-day noise is large; longer horizons carry slower trends. The question is whether the gap to naive grows with the horizon.

# %%
hz = [1, 3, 7, 14, 30]; hrows = {}
for h in hz:
    Xh, yh, ch = make_xy(d, h); fh, _ = split_positions(len(Xh), h)
    ti = Xh.index[fh[0][1]:fh[-1][2]]; nv = yh.loc[ti].abs()
    ridge_h = pd.concat([fit_predict("ridge", Xh, yh, f, **ridge_kw) for f in fh]); gb_h = pd.concat([fit_predict("lgbm", Xh, yh, f, **lgbm_kw) for f in fh])
    drift = rules(d, h).reindex(Xh.index)["average of the last 30 daily returns"].loc[ti]
    hrows[h] = {"ridge": skill(abs_err(ridge_h, yh), nv) * 100, "boosting": skill(abs_err(gb_h, yh), nv) * 100, "average of last 30 returns": skill(abs_err(drift, yh), nv) * 100}
hd = pd.DataFrame(hrows).T
fig, ax = plt.subplots(figsize=(8, 3.8)); hd.plot(ax=ax, marker="o", color=["#4c78a8", "#e6550d", "#31a354"]); ax.axhline(0, color="k", lw=.7, ls="--"); ax.set_xlabel("days ahead"); ax.set_ylabel("skill vs naive (%)")
rep.fig(fig, "horizon_curve", f"Skill against naive by horizon. Tomorrow: ridge {hd.loc[1,'ridge']:+.2f}%, boosting {hd.loc[1,'boosting']:+.2f}%. At 7 days: ridge {hd.loc[7,'ridge']:+.2f}%, boosting {hd.loc[7,'boosting']:+.2f}%. At 30 days: ridge {hd.loc[30,'ridge']:+.2f}%, boosting {hd.loc[30,'boosting']:+.2f}%. The best single cell is {hd.max().max():+.2f}% (horizon {int(hd.max(axis=1).idxmax())} days).", "11. Horizon")
for h_ in hz:
    for m_ in ("ridge", "boosting", "average of last 30 returns"): rep.result(f"horizon {h_}d skill {m_} (%)", hd.loc[h_, m_])

# %% [markdown]
# ## 13. The leak audit: how much does the usual public notebook flatter a model?
# **Why:** this is the idea of the whole study. The usual Ethereum notebook scales all prices together, cuts windows of the last few days, trains an LSTM to predict the next scaled close, splits train and test (often at random), and shows a plot with an R-squared near 1. I rebuild that notebook and switch each shortcut on and off, then score every version two ways: the R-squared it would print, and the dollar miss relative to "tomorrow equals today" on the very same test rows. Only development days are used here, so the sealed exam stays sealed.
#
# * **Random split**: test windows are picked at random, so their neighbours on both sides are in the training set.
# * **Scaler on all rows**: the min and max used for scaling come from every row, test rows included.
# * **Price level target**: the model predicts the price itself, not the change.
# * **Walk-forward on returns**: the study's honest set-up from sections 1 to 12.

# %%
from audit import COLS, run_variant
devA = d.loc[:X.index[exam[1]]][COLS].values
assert devA.shape[0] == len(d.loc[:X.index[exam[1]]]) and d.index[devA.shape[0] - 1] == X.index[exam[1]], 'the audit may not see exam days'
variants = {"usual: random split,\nscaler on all rows": ("random", "all"), "random split,\nscaler on train rows": ("random", "train"),
            "time split,\nscaler on all rows": ("time", "all"), "time split,\nscaler on train rows": ("time", "train")}
aud, diag = {}, {}
for nm, (sk_, sc_) in variants.items():
    aud[nm], diag[nm] = run_variant(devA, sk_, sc_)
mods = ["ridge", "boosting", "LSTM"]
r2 = pd.DataFrame({nm: {m: aud[nm][m]["r2"] for m in mods} for nm in variants}).T
r2n = pd.Series({nm: aud[nm]["ridge"]["naive_r2"] for nm in variants})
ratio = pd.DataFrame({nm: {m: aud[nm][m]["mae"] / aud[nm][m]["naive_mae"] for m in mods} for nm in variants}).T
wf_ratio = pd.Series({m: score(allpred[k], y, c)["mae_usd"] / score(R[NAIVE].loc[test_idx], y, c)["mae_usd"] for m, k in (("ridge", "ridge"), ("boosting", "boosting"), ("LSTM", "LSTM"))})
print(r2.round(3)); print(ratio.round(2)); print(wf_ratio.round(3))

# %%
fig, ax = plt.subplots(figsize=(11, 3.8)); r2.plot.bar(ax=ax, rot=0, color=["#4c78a8", "#e6550d", "#31a354"])
for i, v in enumerate(r2n.values): ax.hlines(v, i - .45, i + .45, color="k", ls="--", lw=1.2, label="tomorrow equals today" if i == 0 else None)
ax.set_ylim(.85, 1.005); ax.set_ylabel("R-squared on scaled test prices"); ax.legend(fontsize=8, ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False)
rep.fig(fig, "audit_r2", f"The score a public notebook would print: R-squared {r2.loc[list(variants)[0]].min():.3f} to {r2.loc[list(variants)[0]].max():.3f} for the usual set-up, and {r2.loc[list(variants)[3]].min():.3f} to {r2.loc[list(variants)[3]].max():.3f} with time order and a train-only scaler. The dashed line is what 'tomorrow equals today' scores on the same rows: {r2n.iloc[0]:.3f} (random) and {r2n.iloc[3]:.3f} (time order). A high R-squared on a price level mostly measures that prices are smooth.", "12. Leak audit")

# %%
rt = pd.concat([ratio, pd.DataFrame({"walk-forward on returns\n(this study)": wf_ratio}).T]); 
fig, ax = plt.subplots(figsize=(11, 3.9)); rt.plot.bar(ax=ax, rot=0, color=["#4c78a8", "#e6550d", "#31a354"]); ax.axhline(1, color="k", ls="--", lw=.9); ax.set_ylabel("dollar miss relative to 'tomorrow equals today'\n(1 = same, above 1 = worse)")
u = list(variants)[0]; h_ = list(variants)[3]
rep.fig(fig, "audit_ratio", f"Against 'tomorrow equals today' on the same rows, every set-up is worse than naive: the usual random split gives {ratio.loc[u,'ridge']:.2f} (ridge), {ratio.loc[u,'boosting']:.2f} (boosting) and {ratio.loc[u,'LSTM']:.2f} (LSTM). With time order they become {ratio.loc[h_,'ridge']:.2f}, {ratio.loc[h_,'boosting']:.2f} and {ratio.loc[h_,'LSTM']:.2f}. Walk-forward on returns gives {wf_ratio['ridge']:.2f}, {wf_ratio['boosting']:.2f} and {wf_ratio['LSTM']:.2f}.", "12. Leak audit")
for m in mods:
    rep.result(f"audit usual set-up ratio to naive {m}", ratio.loc[u, m]); rep.result(f"audit time order ratio to naive {m}", ratio.loc[h_, m]); rep.result(f"audit walk-forward ratio to naive {m}", wf_ratio[m])
    rep.result(f"audit usual R2 {m}", r2.loc[u, m]); rep.result(f"audit time order R2 {m}", r2.loc[h_, m])
rep.result("audit naive R2 random split", r2n.iloc[0]); rep.result("audit naive R2 time split", r2n.iloc[3])

# %%
L1, L2, L3 = "step 1: random split to time split", "step 2: scaler on all rows to train rows", "step 3: price level to return target\n(time order)"
lad = pd.DataFrame({m: {L1: ratio.loc[list(variants)[3], m] - ratio.loc[list(variants)[1], m],
                         L2: ratio.loc[list(variants)[3], m] - ratio.loc[list(variants)[2], m],
                         L3: wf_ratio[m] - ratio.loc[h_, m]} for m in mods})
fig, ax = plt.subplots(figsize=(10, 3.8)); lad.plot.barh(ax=ax, color=["#4c78a8", "#e6550d", "#31a354"]); ax.axvline(0, color="k", lw=.7); ax.invert_yaxis(); ax.set_xlabel("change in the dollar-miss ratio at each step (positive = looks worse)")
rep.fig(fig, "audit_ladder", f"Removing the shortcuts one at a time. Step 1 (random to time split) makes the ratio worse by {lad.loc[L1].min():+.2f} to {lad.loc[L1].max():+.2f}, which is how much the random split flattered each model. Step 2 (scaler fitted on train rows only) moves it by {lad.loc[L2].abs().max():.3f} at most, because the last quarter of development days stays inside the earlier price range. Step 3 (predict the return) changes it by {lad.loc[L3].min():+.2f} to {lad.loc[L3].max():+.2f}: the honest model ends at about naive.", "12. Leak audit")
rep.result("audit scaler effect max abs ratio change", lad.loc[L2].abs().max())
for m in mods: rep.result(f"audit random split flattery {m} (ratio points)", -lad.loc[L1, m])

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
dr, dt = diag[u], diag[list(variants)[2]]
def nearest(te_pos, tr_pos):
    tr_sorted = np.sort(tr_pos); i = np.searchsorted(tr_sorted, te_pos); lo_ = np.abs(te_pos - tr_sorted[np.clip(i - 1, 0, len(tr_sorted) - 1)]); hi_ = np.abs(tr_sorted[np.clip(i, 0, len(tr_sorted) - 1)] - te_pos); return np.minimum(lo_, hi_)
nr, nt = nearest(dr["te_pos"], dr["tr_pos"]), nearest(dt["te_pos"], dt["tr_pos"])
ax[0].hist(np.clip(nr, 0, 10), bins=np.arange(.5, 11.5, 1), color="#e6550d", alpha=.8); ax[0].set_title("random split"); ax[0].set_xlabel("days to the nearest training window (clipped at 10)"); ax[0].set_ylabel("test windows")
ax[1].hist(np.clip(nt, 0, 60), bins=30, color="#4c78a8", alpha=.8); ax[1].set_title("time split"); ax[1].set_xlabel("days to the nearest training window (clipped at 60)")
tgt_seen = float(np.isin(dr["te_pos"] + 1, dr["tr_pos"]).mean()); both = float((np.isin(dr["te_pos"] + 1, dr["tr_pos"]) & np.isin(dr["te_pos"] - 1, dr["tr_pos"])).mean())
rep.fig(fig, "audit_overlap", f"In the random split the median test window sits {np.median(nr):.0f} day from a training window, {tgt_seen*100:.0f}% of test targets show up as the newest input of a training window, and {both*100:.0f}% have a training window on both sides. In the time split the nearest training window is at least {nt.min():.0f} day away and the median is {np.median(nt):.0f} days away.", "12. Leak audit")
rep.result("audit share of random-split test targets seen as a training input (%)", tgt_seen * 100)

# %% [markdown]
# ## 14. Picking the finalists
# **Why:** part 3 opens the sealed exam once, with settings fixed now. I write the picks down here so nothing changes after the peek.

# %%
fin = pd.DataFrame({"dev skill (%)": skf["pooled"], "folds above naive": (skf[fold_names] > 0).sum(axis=1), "DM p vs naive": fr["dm_p"]}).round(3)
fin["settings"] = ["same weekday last week", f"{best_rule}", "lag-1 only, alpha 1", f"alpha {ba}, {bk} lagged returns", f"{bl} leaves, {bn} trees", f"{bh} units, {bT}-day window, mean of 5 seeds"]
fig, ax = plt.subplots(figsize=(11, 2.6)); ax.axis("off")
tb = ax.table(cellText=fin.reset_index().values, colLabels=["model"] + list(fin.columns), loc="center", cellLoc="left"); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.5)
tb.auto_set_column_width(list(range(5)))
rep.fig(fig, "finalists", f"Finalists fixed before the exam. Best dev skill is {skf['pooled'].max():+.2f}% ({skf['pooled'].idxmax()}); the most folds any model wins against naive is {int(fin['folds above naive'].max())} of {N_FOLDS}.", "13. Finalists")
rep.result("dev best model", bestm); rep.result("dev champion skill (%)", skf["pooled"].max())
json.dump({"ridge": dict(alpha=ba, lags=int(bk)), "lgbm": dict(leaves=int(bl), n=int(bn)), "lstm": dict(hidden=int(bh), T=int(bT)), "best_rule": best_rule}, open(rep.dir / "finalists.json", "w"), indent=1)
