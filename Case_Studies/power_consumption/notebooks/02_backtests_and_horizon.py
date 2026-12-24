# %% [markdown]
# # Household power, part 2: backtests, and how far ahead is too far
#
# Part 1 showed a strong weekly rhythm, a strong yearly wave, and a leftover that still carries memory of the last few days. This notebook turns that into forecasts and tests them honestly.
#
# **Rules of the test**
# * **Rolling-origin backtest.** Pretend it is a date in the past, train on everything before it, forecast the next 90 days, score them. Then move the date forward and repeat. Three rounds. Each round trains on more history than the one before, just as a real forecaster would.
# * **A gap.** Training stops 7 days before each scored block. A forecast made a week ahead cannot have seen that week.
# * **The last 180 days are sealed.** Nothing here touches them. They are the final exam in part 3.
# * **Missing days stay unknown.** Days with no data are never scored, and never turned into zero.
#
# **Words used here**
# * **Horizon**: how many days ahead we forecast. Horizon 1 means tomorrow.
# * **MAE (mean absolute error)**: the average miss in kWh, ignoring direction. 4 kWh means the forecast is off by 4 kWh on a typical day.
# * **Skill vs a rule**: how much smaller our MAE is than the rule's MAE, in percent. 10% means the average miss shrank by a tenth.
# * **Seasonal naive**: "tomorrow equals the same weekday last week".
# * **Holt-Winters (ETS)**: keeps a running level and a running weekly pattern, and nudges both after each new day. Needs no features.
# * **Gradient boosting**: many small decision trees added one after another, each fixing the mistakes of the ones before.
# * **Prediction interval**: a range that should hold the true value, for example 90% of the time. *Coverage* is how often it really does.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from statsmodels.graphics.tsaplots import plot_acf
from reportkit import Report, stage
from data import SMOKE, OUT_DIR, GAP, VAL_DAYS, EXAM_DAYS, load_hourly, daily_frame, hourly_series, split_dates, knob
from features import daily_features, groups, rules, hw_forecasts, fit_hw, hourly_features
from models import zoo, hgb, score, folds, backtest, per_fold, rule_backtest, fit_predict, conformal_halfwidth, coverage, SEED
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(OUT_DIR)
hourly = load_hourly(); d = daily_frame(hourly); hs = hourly_series(hourly).rename_axis(None)
exam_start, last_day, dev_end = split_dates(d)
fl = folds(dev_end)
assert fl[-1][2] <= dev_end < exam_start, "scored blocks must stay inside the development part"
X, y = daily_features(d, 1); R = rules(d, 1); G = groups(1); ALL = [c for g in G.values() for c in g]
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
print(f"development part ends {dev_end.date()}, sealed exam {exam_start.date()} to {last_day.date()} ({EXAM_DAYS} days), gap {GAP} days")
for i, (te, vs, ve) in enumerate(fl, 1):
    print(f"fold {i}: train targets up to {te.date()} | scored {vs.date()} to {ve.date()} | scored days {int(y[vs:ve].notna().sum())}")
board, fam = {}, {}

# %% [markdown]
# ## 1. The test, drawn
# **Why:** the schedule is easy to get wrong silently. Drawing it makes any overlap visible.

# %%
fig, ax = plt.subplots(figsize=(11, 3.2))
t0 = d.index.min()
for i, (te, vs, ve) in enumerate(fl):
    ax.barh(i, (te - t0).days, left=0, color="#9ecae1", height=.55, label="training days" if i == 0 else None)
    ax.barh(i, (vs - te).days - 1, left=(te - t0).days, color="#bdbdbd", height=.55, label="gap" if i == 0 else None)
    ax.barh(i, (ve - vs).days + 1, left=(vs - t0).days, color="#e6550d", height=.55, label="scored block" if i == 0 else None)
ax.barh(1, EXAM_DAYS, left=(exam_start - t0).days, color="#31a354", height=2.55, alpha=.25, label="sealed exam (part 3)")
ax.set_yticks(range(3)); ax.set_yticklabels([f"fold {i+1}" for i in range(3)]); ax.set_xlabel(f"days since {t0.date()}"); ax.legend(ncol=4, fontsize=8, loc="lower center", bbox_to_anchor=(.5, 1.0))
n_tr = [int(y[:te].notna().sum()) for te, _, _ in fl]
rep.fig(fig, "rolling_origin_schematic", f"Three folds, each scoring {VAL_DAYS} days after a {GAP}-day gap. Training grows from {n_tr[0]:,} to {n_tr[-1]:,} measured days. The last scored day is {fl[-1][2].date()}, {(exam_start - fl[-1][2]).days} days before the sealed exam starts.", "1. Backtest design")

# %% [markdown]
# ## 2. Dumb rules first
# **Why:** a model only means something if it beats rules that cost nothing. Each rule uses only days up to the day before the target. When a rule's input day is unknown, it uses the last value that was known at that time.

# %%
rb = rule_backtest(R, y, fl)
rule_f = {k: per_fold(v).mae for k, v in rb.items()}
for k, v in rule_f.items(): board[k] = v; fam[k] = "rule"
tab = pd.DataFrame(rule_f).T; tab["mean"] = tab.mean(axis=1); tab["days scored"] = [len(rb[k]) for k in tab.index]
tab.round(2)

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
order = tab["mean"].sort_values().index
ax.barh(order, tab.loc[order, "mean"], xerr=[rule_f[k].std() for k in order], color="#bdbdbd", capsize=3); ax.invert_yaxis(); ax.set_xlabel("average miss per day (kWh), mean and std over 3 folds")
best_rule = tab["mean"].idxmin(); worst_rule = tab["mean"].idxmax()
rep.fig(fig, "rule_scoreboard", f"The best simple rule is '{best_rule}' with an average miss of {tab['mean'].min():.2f} kWh per day; the worst is '{worst_rule}' at {tab['mean'].max():.2f} kWh. Yesterday's value misses by {tab.loc['last value (carry latest day forward)','mean']:.2f} kWh and the same weekday last week by {tab.loc['seasonal naive (same weekday)','mean']:.2f} kWh.", "2. Rules and Holt-Winters")
rep.result("best simple rule on dev", best_rule); rep.result("best simple rule MAE on dev (kWh)", round(float(tab["mean"].min()), 3))

# %% [markdown]
# ## 3. Holt-Winters
# **Why:** it is the classic forecaster for a series with a weekly beat, and it needs no feature building. Its two smoothing numbers (how fast the level and the weekly pattern adapt) are picked from training days only, by trying a small grid.

# %%
te3 = fl[-1][0]
ga, gg = (.05, .1, .2, .3, .5), (.02, .05, .1, .2, .4)
grid = pd.DataFrame({g_: [(y[:te3] - hw_forecasts(y[:te3], a_, g_, hmax=1)[1]).abs().iloc[14:].mean() for a_ in ga] for g_ in gg}, index=ga)
fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(grid, annot=True, fmt=".2f", cmap="viridis_r", ax=ax, cbar_kws={"label": "one-day-ahead miss on training days (kWh)"}); ax.set_xlabel("weekly-pattern speed (gamma)"); ax.set_ylabel("level speed (alpha)")
bi = np.unravel_index(np.argmin(grid.values), grid.shape)
rep.fig(fig, "hw_grid", f"On fold 3's training days the best pair is level speed {ga[bi[0]]} and weekly-pattern speed {gg[bi[1]]} with a miss of {grid.values.min():.2f} kWh; the worst pair misses by {grid.values.max():.2f} kWh. A slow weekly pattern and a fast level win.", "2. Rules and Holt-Winters")
hw_f, hw_par = [], []
for i, (te, vs, ve) in enumerate(fl):
    a_, g_ = fit_hw(y, te); hw_par.append((a_, g_))
    F = hw_forecasts(y, a_, g_, hmax=1)[1]; idx = y.index[(y.index >= vs) & (y.index <= ve) & y.notna()]
    hw_f.append(score(y[idx], F[idx])["mae"])
board["Holt-Winters (level + weekly pattern)"] = pd.Series(hw_f, index=[1, 2, 3]); fam["Holt-Winters (level + weekly pattern)"] = "ETS"
print("chosen (alpha, gamma) per fold:", hw_par)

# %% [markdown]
# ## 4. Gradient boosting and friends on lag features
# **Why:** these models can combine yesterday, last week, the 7- and 28-day averages, the season, holidays and the other meters. Ridge is the plain straight-line blend, random forest and gradient boosting can bend. Features for a target day use only earlier days.

# %%
models = zoo(jobs=1)
bts = {}
for n, m in models.items():
    with stage(n, 300):
        bts[n] = backtest(m, X, y, fl, ALL)
    board[n] = per_fold(bts[n]).mae; fam[n] = "learned"
lb = pd.DataFrame(board).T; lb["mean"] = lb.mean(axis=1); lb["std"] = lb.iloc[:, :3].std(axis=1); lb = lb.sort_values("mean")
lb.round(2)

# %%
fig, ax = plt.subplots(figsize=(10, 4.4))
col = {"rule": "#bdbdbd", "ETS": "#fd8d3c", "learned": "#3182bd"}
ax.barh(lb.index, lb["mean"], xerr=lb["std"], color=[col[fam[k]] for k in lb.index], capsize=3); ax.invert_yaxis(); ax.set_xlabel("average miss per day (kWh), mean and std over 3 folds")
bm = lb.index[lb.index.map(fam.get) == "learned"][0]; skill = 100 * (1 - lb.loc[bm, "mean"] / tab["mean"].min())
rep.fig(fig, "leaderboard_dev", f"Best learned model on the backtest: {bm} with {lb.loc[bm,'mean']:.2f} kWh average miss (std over folds {lb.loc[bm,'std']:.2f}). That is {skill:.0f}% {'below' if skill > 0 else 'above'} the best simple rule ({tab['mean'].min():.2f} kWh). Holt-Winters scores {lb.loc['Holt-Winters (level + weekly pattern)','mean']:.2f} kWh.", "3. Learned models")
rep.result("best learned model on dev", bm); rep.result("best learned MAE on dev (kWh)", round(float(lb.loc[bm, 'mean']), 3)); rep.result("skill vs best rule on dev (%)", round(float(skill), 1))

# %%
fig, ax = plt.subplots(figsize=(10, 3.8))
tr = pd.DataFrame(board).T
ax.plot(tr.columns, tr.loc[lb.index[0]], marker="o", label=lb.index[0]); ax.plot(tr.columns, tr.loc[best_rule], marker="s", label=best_rule)
ax.plot(tr.columns, tr.loc["Holt-Winters (level + weekly pattern)"], marker="^", label="Holt-Winters"); ax.set_xticks([1, 2, 3]); ax.set_xlabel("fold (3 = most recent)"); ax.set_ylabel("average miss (kWh)"); ax.legend(fontsize=8)
rng = (tr.max(axis=1) - tr.min(axis=1)).loc[lb.index[0]]
rep.fig(fig, "fold_stability", f"Fold by fold the top model scores {', '.join(f'{v:.2f}' for v in tr.loc[lb.index[0]])} kWh, a range of {rng:.2f} kWh. The folds cover different seasons, so a single split would have given a different story.", "3. Learned models")

# %%
bt = bts[bm] if bm in bts else bts["Gradient boosting"]
last = bt[bt.fold == 3]
a_, g_ = hw_par[-1]; hwF = hw_forecasts(y, a_, g_, hmax=1)[1][last.index]; sn = R["seasonal naive (same weekday)"][last.index]
fig, ax = plt.subplots(figsize=(12, 3.8))
ax.plot(last.index, last.y, color="k", lw=1.4, label="actual"); ax.plot(last.index, last.pred, lw=1.1, label=bm); ax.plot(last.index, hwF, lw=1, label="Holt-Winters", alpha=.8); ax.plot(last.index, sn, lw=.9, ls="--", label="seasonal naive", alpha=.7)
ax.set_ylabel("energy per day (kWh)"); ax.legend(ncol=4, fontsize=8)
rep.fig(fig, "forecast_vs_actual_dev", f"In fold 3 ({last.index.min().date()} to {last.index.max().date()}) the model follows the level and the weekly beat. Its worst single day is {last.index[np.argmax(np.abs(last.y - last.pred))].date()} with a miss of {np.abs(last.y - last.pred).max():.1f} kWh; the median miss is {np.abs(last.y - last.pred).median():.1f} kWh.", "3. Learned models")

# %% [markdown]
# ## 5. Tuning gradient boosting
# **Why:** tree depth and learning speed control how much the model can bend. Too much and it memorises, too little and it misses the shape. A small grid is enough here: the training set is only a few hundred to a thousand days.

# %%
depths, lrs = knob([2, 3, 4, 6], [2, 3]), knob([.03, .06, .1], [.05, .1])
grid_g = pd.DataFrame({lr_: [per_fold(backtest(hgb(dp, lr_), X, y, fl, ALL)).mae.mean() for dp in depths] for lr_ in lrs}, index=depths)
bd = np.unravel_index(np.argmin(grid_g.values), grid_g.shape); best_depth, best_lr = depths[bd[0]], lrs[bd[1]]
fig, ax = plt.subplots(figsize=(5.8, 4)); sns.heatmap(grid_g, annot=True, fmt=".2f", cmap="viridis_r", ax=ax, cbar_kws={"label": "backtest miss (kWh)"}); ax.set_xlabel("learning rate"); ax.set_ylabel("tree depth")
rep.fig(fig, "gbm_tuning_grid", f"Across {grid_g.size} settings the backtest miss runs from {grid_g.values.min():.2f} to {grid_g.values.max():.2f} kWh. Best: depth {best_depth}, learning rate {best_lr}. The whole grid spans {grid_g.values.max()-grid_g.values.min():.2f} kWh, so tuning matters less than the choice of features.", "4. Experiments")
base_cv = per_fold(backtest(hgb(best_depth, best_lr), X, y, fl, ALL)).mae; base = float(base_cv.mean())
exps = {}
for loss in ("absolute_error",):
    exps[f"loss: {loss}"] = float(per_fold(backtest(hgb(best_depth, best_lr, loss=loss), X, y, fl, ALL)).mae.mean()) - base
rep.result("tuned depth", int(best_depth)); rep.result("tuned learning rate", float(best_lr)); rep.result("tuned gradient boosting MAE on dev (kWh)", round(base, 3))

# %% [markdown]
# ## 6. Which kinds of information help? (ablation)
# **Why:** an ablation removes one group of features at a time and re-runs the backtest. If the miss barely moves, that group is not pulling its weight. A second chart adds groups one by one to show what each addition buys.

# %%
drop = {k: float(per_fold(backtest(hgb(best_depth, best_lr), X, y, fl, [c for c in ALL if c not in set(v)])).mae.mean()) - base for k, v in G.items()}
dd = pd.Series(drop).sort_values()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.barh(dd.index, dd.values, color=["#3182bd" if v >= 0 else "#e6550d" for v in dd.values]); ax.axvline(0, color="k", lw=.8); ax.invert_yaxis()
ax.set_xlabel("change in average miss when the group is removed (kWh; positive = the group helped)")
rep.fig(fig, "ablation_drop_group", f"Removing '{dd.index[-1]}' hurts most (+{dd.iloc[-1]:.2f} kWh). Removing '{dd.index[0]}' changes the miss by {dd.iloc[0]:+.2f} kWh. {int((dd > .05).sum())} of {len(dd)} groups are worth more than 0.05 kWh each.", "4. Experiments")
keep_groups = [k for k, v in drop.items() if v > -0.05]
FINAL = [c for k in G for c in G[k] if k in keep_groups]
for k, v in drop.items(): exps[f"drop {k}"] = v

# %%
order_g = ["recent days", "calendar", "same weekday", "rolling averages", "holidays and breaks", "same day last year", "other meters (yesterday)", "missing-data flags"]
cum, used = [], []
for k in order_g:
    used += G[k]; cum.append(float(per_fold(backtest(hgb(best_depth, best_lr), X, y, fl, used)).mae.mean()))
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(range(len(cum)), cum, marker="o"); ax.set_xticks(range(len(cum))); ax.set_xticklabels([f"+ {k}" for k in order_g], rotation=30, ha="right", fontsize=8); ax.set_ylabel("average miss (kWh)")
ax.axhline(tab["mean"].min(), color="grey", ls="--", label="best simple rule"); ax.legend()
steps = np.diff(cum); k_best = int(np.argmin(steps)) + 1
rep.fig(fig, "ablation_build_up", f"Adding groups in this order takes the miss from {cum[0]:.2f} kWh (recent days alone) to {cum[-1]:.2f} kWh. The biggest single improvement comes from '{order_g[k_best]}' ({steps[k_best-1]:+.2f} kWh).", "4. Experiments")

# %% [markdown]
# ## 7. What to do about unknown days
# **Why:** this is the honest-data question. Four ways to feed a model a series with holes, all scored on real, measured days only:
# * **keep the hole** (NaN; gradient boosting handles it natively)
# * **carry forward** the last known value into the hole
# * **zero-fill**, the trap: a missing day becomes a day with no electricity
# * **drop** training rows whose yesterday or last-week input is unknown

# %%
def cv_with(series, drop_rows=False):
    d2 = d.copy(); d2["kwh"] = series
    X2, _ = daily_features(d2, 1)
    if not drop_rows:
        return per_fold(backtest(hgb(best_depth, best_lr), X2, y, fl, ALL)).mae.mean()
    keep = X2.index[(X2["lag1"].notna() & X2["lag7"].notna())]
    Xd = X2.copy(); yd = y.where(y.index.isin(keep))        # unknown-input rows lose their label, so they leave training (and scoring)
    return per_fold(backtest(hgb(best_depth, best_lr), Xd, yd, fl, ALL)).mae.mean()
mh = pd.Series({"keep the hole (NaN)": base, "carry forward": cv_with(d.kwh.ffill()), "zero-fill": cv_with(d.kwh.fillna(0)), "drop affected rows": cv_with(d.kwh, True)})
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.barh(mh.index, mh.values, color=["#3182bd", "#9ecae1", "#e6550d", "#bdbdbd"]); ax.invert_yaxis(); ax.set_xlabel("average miss (kWh)")
rep.fig(fig, "missing_data_handling", f"Zero-filling gives a miss of {mh['zero-fill']:.2f} kWh against {mh['keep the hole (NaN)']:.2f} kWh for keeping the hole ({mh['zero-fill']-mh['keep the hole (NaN)']:+.2f} kWh). Carrying the last value forward gives {mh['carry forward']:.2f} kWh and dropping affected rows {mh['drop affected rows']:.2f} kWh. Only {int(d.kwh.isna().sum())} days are unknown, so differences are small except for the zero-fill trap.", "4. Experiments")
for k in mh.index[1:]: exps[f"unknown days: {k}"] = float(mh[k] - base)

# %% [markdown]
# ## 8. How much history, and does the gap matter?
# **Why:** tastes and appliances change. Training on the last year only might beat training on everything. And the 7-day gap could cost accuracy; if it does not, it is free insurance.

# %%
def sliding(days):
    out = []
    for te, vs, ve in fl:
        tr_idx = (X.index <= te) & (X.index > te - pd.Timedelta(days=days)) & y.notna(); va = (X.index >= vs) & (X.index <= ve) & y.notna()
        m = hgb(best_depth, best_lr).fit(X.loc[tr_idx, ALL], y[tr_idx]); out.append(score(y[va], m.predict(X.loc[va, ALL]))["mae"])
    return float(np.mean(out))
wins = pd.Series({"all history": base, "last 730 days": sliding(730), "last 365 days": sliding(365)})
gaps = {}
for g_ in (0, 7, 28):
    flg = [(vs - pd.Timedelta(days=g_ + 1), vs, ve) for _, vs, ve in fl]; gaps[f"gap {g_} days"] = float(per_fold(backtest(hgb(best_depth, best_lr), X, y, flg, ALL)).mae.mean())
gaps = pd.Series(gaps)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.4)); ax[0].barh(wins.index, wins.values, color="#3182bd"); ax[0].invert_yaxis(); ax[0].set_xlabel("average miss (kWh)"); ax[0].set_title("Training window")
ax[1].barh(gaps.index, gaps.values, color="#756bb1"); ax[1].invert_yaxis(); ax[1].set_xlabel("average miss (kWh)"); ax[1].set_title("Gap before the scored block")
rep.fig(fig, "window_and_gap", f"Training on all history gives {wins['all history']:.2f} kWh, the last 730 days {wins['last 730 days']:.2f} and the last 365 days {wins['last 365 days']:.2f}. The gap changes the miss from {gaps.iloc[0]:.2f} (no gap) to {gaps.iloc[1]:.2f} (7 days) and {gaps.iloc[2]:.2f} (28 days).", "4. Experiments")
for k in wins.index[1:]: exps[f"window: {k}"] = float(wins[k] - base)

# %% [markdown]
# ## 9. How far ahead can we see?
# **Why:** a forecast for tomorrow is a different job than a forecast for next week. Each horizon gets its own model (a *direct* forecast), and features for horizon h only use days up to h days before the target. The rules and Holt-Winters are scored on the same days.

# %%
HS = knob([1, 2, 3, 5, 7, 10, 14], [1, 3, 7])
hz = {k: [] for k in ["Gradient boosting", "seasonal naive (same weekday)", "moving average of last 7 days", "Holt-Winters"]}
hw_all = {i: hw_forecasts(y, *hw_par[i], hmax=max(HS)) for i in range(3)}
for h_ in HS:
    Xh, _ = daily_features(d, h_); Rh = rules(d, h_); Gh = [c for g in groups(h_).values() for c in g]
    row = {k: [] for k in hz}
    for i, (te, vs, ve) in enumerate(fl):
        idx = y.index[(y.index >= vs) & (y.index <= ve) & y.notna() & Rh["seasonal naive (same weekday)"].notna() & Rh["moving average of last 7 days"].notna()]
        p, _ = fit_predict(hgb(best_depth, best_lr), Xh, y, te, vs, ve, Gh)
        row["Gradient boosting"].append(score(y[p.index.intersection(idx)], p[p.index.intersection(idx)])["mae"])
        for k in ("seasonal naive (same weekday)", "moving average of last 7 days"): row[k].append(score(y[idx], Rh[k][idx])["mae"])
        row["Holt-Winters"].append(score(y[idx], hw_all[i][h_][idx])["mae"])
    for k in hz: hz[k].append(row[k])
hzm = {k: np.array(v) for k, v in hz.items()}
fig, ax = plt.subplots(figsize=(9, 4.2))
for k, v in hzm.items():
    ax.plot(HS, v.mean(axis=1), marker="o", label=k); ax.fill_between(HS, v.min(axis=1), v.max(axis=1), alpha=.12)
ax.set_xlabel("days ahead (horizon)"); ax.set_ylabel("average miss (kWh)"); ax.legend(fontsize=8)
g_m = hzm["Gradient boosting"].mean(axis=1); s_m = hzm["seasonal naive (same weekday)"].mean(axis=1)
rep.fig(fig, "horizon_curve", f"Gradient boosting misses by {g_m[0]:.2f} kWh at {HS[0]} day ahead and {g_m[-1]:.2f} kWh at {HS[-1]} days ahead. Seasonal naive goes from {s_m[0]:.2f} to {s_m[-1]:.2f}. Shaded bands span the three folds. Forecasts get worse with distance for every method.", "5. Forecast horizon")
fig, ax = plt.subplots(figsize=(9, 3.6))
for k in ("Gradient boosting", "Holt-Winters", "moving average of last 7 days"):
    ax.plot(HS, 100 * (1 - hzm[k].mean(axis=1) / s_m), marker="o", label=k)
ax.axhline(0, color="k", lw=.8); ax.set_xlabel("days ahead (horizon)"); ax.set_ylabel("skill vs seasonal naive (%)"); ax.legend(fontsize=8)
sk = 100 * (1 - g_m / s_m)
rep.fig(fig, "horizon_skill", f"Compared with seasonal naive, gradient boosting is {sk[0]:.0f}% better at {HS[0]} day ahead and {sk[-1]:.0f}% better at {HS[-1]} days ahead. The advantage {'shrinks' if sk[-1] < sk[0] else 'grows'} with distance, since recent days say less about the far future.", "5. Forecast horizon")
rep.result("skill vs seasonal naive at 1 day ahead on dev (%)", round(float(sk[0]), 1)); rep.result("skill vs seasonal naive at longest horizon on dev (%)", round(float(sk[-1]), 1))

# %% [markdown]
# ## 10. Are the misses well behaved?
# **Why:** residuals (forecast minus truth) should have no leftover pattern. Bias on a weekday, or correlation between neighbouring days' misses, would mean the model leaves information on the table.

# %%
bt = backtest(hgb(best_depth, best_lr), X, y, fl, ALL); bt["resid"] = bt.pred - bt.y
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].hist(bt.resid, bins=40, color="#4c78a8"); ax[0].axvline(0, color="k"); ax[0].set_xlabel("forecast minus truth (kWh)")
plot_acf(bt.resid.sort_index().groupby(level=0).first(), lags=20, ax=ax[1], zero=False, title="Autocorrelation of the misses")
wb = bt.groupby(bt.index.dayofweek).resid.mean(); ax[2].bar(DOW, wb.values, color="#9ecae1"); ax[2].axhline(0, color="k", lw=.8); ax[2].set_ylabel("average signed miss (kWh)")
from statsmodels.tsa.stattools import acf as _acf
ar = _acf(bt.resid.sort_index(), nlags=7)
rep.fig(fig, "residual_diagnostics", f"The misses average {bt.resid.mean():+.2f} kWh with standard deviation {bt.resid.std():.2f}; {100*(bt.resid>0).mean():.0f}% of forecasts are too high. Neighbouring days' misses correlate {ar[1]:.2f} at lag 1. The largest weekday bias is {wb.abs().max():.2f} kWh ({DOW[int(wb.abs().idxmax())]}).", "6. Honesty checks")
bt.to_csv(f"{OUT_DIR}/reports/dev_oof.csv")
rep.result("dev out-of-fold residual lag-1 autocorrelation", round(float(ar[1]), 3))

# %% [markdown]
# ## 11. Prediction intervals: do they hold what they promise?
# **Why:** a forecast with no range hides how unsure it is. Three ways to build a range, each scored by **coverage** (how often the true value landed inside) at the 50%, 80% and 90% levels:
# * **Normal**: forecast plus or minus a multiple of the typical miss in earlier folds.
# * **Conformal**: forecast plus or minus the miss size that covered the wanted share of earlier days. It assumes nothing about the shape of misses.
# * **Quantile boosting**: two extra models that predict the 5% and 95% points of the day directly.
#
# Folds 2 and 3 use the misses of earlier folds to set widths (fold 1 has none).

# %%
from scipy.stats import norm
levels = [.5, .8, .9]; res = []
for i in (1, 2):
    te, vs, ve = fl[i]; prior = bt[bt.fold <= i]; cur = bt[bt.fold == i + 1]
    for L in levels:
        z = norm.ppf(.5 + L / 2); hwn = z * prior.resid.std(); hwc = conformal_halfwidth(prior.resid.abs(), L)
        res.append((i + 1, L, "normal", coverage(cur.y, cur.pred - hwn, cur.pred + hwn), 2 * hwn)); res.append((i + 1, L, "conformal", coverage(cur.y, cur.pred - hwc, cur.pred + hwc), 2 * hwc))
        lo, _ = fit_predict(hgb(best_depth, best_lr, quantile=(1 - L) / 2), X, y, te, vs, ve, ALL); hi, _ = fit_predict(hgb(best_depth, best_lr, quantile=(1 + L) / 2), X, y, te, vs, ve, ALL)
        idx = cur.index; res.append((i + 1, L, "quantile boosting", coverage(cur.y, lo[idx], hi[idx]), float((hi[idx] - lo[idx]).mean())))
iv = pd.DataFrame(res, columns=["fold", "level", "method", "coverage", "width"])
piv = iv.groupby(["method", "level"]).coverage.mean().unstack()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k, row in piv.iterrows(): ax[0].plot(levels, row.values, marker="o", label=k)
ax[0].plot([.4, 1], [.4, 1], color="k", ls="--", lw=.8); ax[0].set_xlabel("promised coverage"); ax[0].set_ylabel("actual coverage (mean of folds 2 and 3)"); ax[0].legend(fontsize=8)
wid = iv.groupby(["method", "level"]).width.mean().unstack(); wid.T.plot(marker="o", ax=ax[1]); ax[1].set_ylabel("average interval width (kWh)"); ax[1].set_xlabel("promised coverage")
gap90 = (piv[.9] - .9)
rep.fig(fig, "interval_coverage_dev", f"At the 90% level the actual coverage is {', '.join(f'{k} {v:.0%}' for k, v in piv[.9].items())}. Widths at 90%: {', '.join(f'{k} {v:.1f} kWh' for k, v in wid[.9].items())}. The method with coverage closest to its promise is {gap90.abs().idxmin()}.", "6. Honesty checks")
rep.result("interval method with coverage closest to the promise on dev", gap90.abs().idxmin())

# %% [markdown]
# ## 12. The same question by hour
# **Why:** part 3 asks when in the day the forecast fails. The hourly version forecasts every hour of tomorrow at midnight. It uses the same hour yesterday and last week, the average of the same hour over the last 7 days, yesterday's daily mean, the hour of day and the calendar. Two rules to beat: the same hour yesterday, and the same hour a week ago.

# %%
XH = hourly_features(hs, d.kwh); yh = hs
te3, vs3, ve3 = fl[-1]
trm = (XH.index <= te3 + pd.Timedelta(hours=23)) & yh.notna(); vam = (XH.index >= vs3) & (XH.index < ve3 + pd.Timedelta(days=1)) & yh.notna()
hm = hgb(best_depth, best_lr, iters=knob(200, 60)).fit(XH[trm], yh[trm]); ph = pd.Series(hm.predict(XH[vam]), index=XH.index[vam])
rows = pd.DataFrame({"y": yh[vam], "model": ph, "same hour yesterday": XH.lag24[vam], "same hour last week": XH.lag168[vam]}).dropna()
ebh = rows.drop(columns="y").sub(rows.y, axis=0).abs().groupby(rows.index.hour).mean()
fig, ax = plt.subplots(figsize=(10, 3.8)); ebh.plot(ax=ax, marker="o", ms=3); ax.set_xlabel("hour of the day"); ax.set_ylabel("average miss (kW)"); ax.set_xticks(range(0, 24, 2))
tot = rows.drop(columns="y").sub(rows.y, axis=0).abs().mean()
rep.fig(fig, "hourly_dev", f"Over fold 3 ({len(rows):,} hours) the hourly model misses by {tot['model']:.2f} kW on average, the same hour yesterday by {tot['same hour yesterday']:.2f} kW and the same hour last week by {tot['same hour last week']:.2f} kW. The model's worst hour of the day is {int(ebh['model'].idxmax())}:00 ({ebh['model'].max():.2f} kW).", "7. Hour by hour")
rep.result("hourly model MAE on dev fold 3 (kW)", round(float(tot["model"]), 3))

# %% [markdown]
# ## 13. What each experiment was worth
# One chart for every change tried, as the change in average miss against the tuned base model (negative = better).

# %%
ex = pd.Series(exps).sort_values()
fig, ax = plt.subplots(figsize=(9, max(3.5, .28 * len(ex)))); ax.barh(ex.index, ex.values, color=["#31a354" if v < 0 else "#e6550d" for v in ex.values]); ax.axvline(0, color="k", lw=.8); ax.invert_yaxis()
ax.set_xlabel("change in average miss vs the tuned base model (kWh; negative = better)")
rep.fig(fig, "experiment_summary", f"Of {len(ex)} changes tried, {int((ex < -0.02).sum())} improved the backtest by more than 0.02 kWh and {int((ex > 0.02).sum())} made it worse by more than 0.02 kWh. The best change is '{ex.index[0]}' ({ex.iloc[0]:+.2f} kWh) and the worst is '{ex.index[-1]}' ({ex.iloc[-1]:+.2f} kWh).", "8. Decisions")
use_abs = exps.get("loss: absolute_error", 0) < -0.02
best_win = wins.idxmin()
rep.result("final feature groups", keep_groups); rep.result("final loss", "absolute_error" if use_abs else "squared_error")
rep.result("final training window", best_win if wins.min() < base - 0.02 else "all history")
rep.result("dev MAE of the tuned base model (kWh)", round(base, 3))
print("FINAL choices:", {"depth": best_depth, "lr": best_lr, "loss": "absolute_error" if use_abs else "squared_error", "groups": keep_groups})

# %% [markdown]
# **Note 1.** Everything chosen here was chosen on the three backtest folds. Part 3 opens the sealed 180 days once and reports whatever happens.
#
# ## What I take into part 3
# 1. Final settings are saved to `reports/results.json` (tree depth, learning rate, loss, feature groups, training window).
# 2. The three interval methods and their dev coverage are the baseline for judging coverage on the exam.
# 3. The hourly model is ready for the by-hour error analysis.

# %%
print("figures so far:", rep.count())
