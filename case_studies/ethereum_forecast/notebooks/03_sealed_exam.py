# %% [markdown]
# # Ethereum forecast, part 3: the sealed final exam
#
# Part 2 fixed every setting and wrote down the finalists. This notebook opens the last 365 days **once**. Every model is fitted on the development part only (all days before the exam), makes one forecast per exam day, and is scored against the naive rule. Nothing is retuned after seeing the exam.
#
# **What is in here**
# 1. The exam scoreboard, with block-bootstrap ranges and Diebold-Mariano tests.
# 2. Where the gains or losses come from: through time, by volatility regime, by weekday, worst days.
# 3. Intervals: how wide a forecast range must be to hold the truth 90% of the time, and whether it does.
# 4. Direction (up or down) and a toy trading test with fees.
# 5. Two ways to interpret what the models use: coefficients and shuffled-input importance, plus partial dependence.
#
# **Words used here**
# * **Block bootstrap**: resample the daily errors in blocks of 10 days (to keep short-run clustering) many times, to see how much an average could move by luck.
# * **Conformal interval**: a forecast range whose width comes from the model's own past errors (on the development folds), so that about 90% of future days should fall inside.
# * **Coverage**: how often the truth really fell inside the range.
# * **Permutation importance**: shuffle one input column and see how much the error grows. A column the model relies on hurts when shuffled.
# * **Partial dependence**: the model's average forecast as one input is moved across its range, everything else left alone.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from reportkit import Report, stage
from data import OUT_DIR, load_daily, EXAM_DAYS, N_FOLDS, FOLD_DAYS, SEED, knob
from features import make_xy
from models import (split_positions, rules, NAIVE, fit_predict, fit_predict_lstm, make_model, score, abs_err, skill, dm_test, block_bootstrap_mean)
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(OUT_DIR)
fin = json.load(open(rep.dir / "finalists.json"))
d = load_daily(); X, y, c = make_xy(d)
folds, exam = split_positions(len(X))
ex_idx = X.index[exam[1]:exam[2]]; dev_idx = X.index[:exam[1]]
R = rules(d, 1).reindex(X.index); best_rule = fin["best_rule"]
ridge_kw = dict(alpha=fin["ridge"]["alpha"]); lgbm_kw = dict(leaves=fin["lgbm"]["leaves"], n=fin["lgbm"]["n"])
n_lags = rep.res["ridge lags"]; lag_cols = [f"r_lag{i}" for i in range(1, n_lags + 1)] + [c_ for c_ in X.columns if not c_.startswith("r_lag")]
assert exam[0] + 1 <= exam[1], "training rows must end before the exam starts"
print(f"exam: {ex_idx[0].date()} to {ex_idx[-1].date()} ({len(ex_idx)} days). Fitting on {exam[0]+1:,} development rows ({dev_idx[0].date()} to {X.index[exam[0]].date()}).")
rep.result("EXAM first day", str(ex_idx[0].date())); rep.result("EXAM last day", str(ex_idx[-1].date())); rep.result("EXAM days scored", len(ex_idx))

# %% [markdown]
# ## 1. One forecast per exam day

# %%
P = {"naive": pd.Series(0.0, index=ex_idx), "seasonal naive": R.loc[ex_idx, "seasonal naive: same weekday last week"], "best rule: " + best_rule: R.loc[ex_idx, best_rule],
     "AR(1)": fit_predict("ridge", X, y, exam, ["r_lag1"], alpha=1.0), "ridge": fit_predict("ridge", X, y, exam, lag_cols, **ridge_kw), "boosting": fit_predict("lgbm", X, y, exam, **lgbm_kw)}
lst = pd.concat([fit_predict_lstm(X, y, exam, T=fin["lstm"]["T"], hidden=fin["lstm"]["hidden"], seed=s).rename(s) for s in range(5)], axis=1)
P["LSTM"] = lst.mean(axis=1)
ye = y.loc[ex_idx]; ce = c.loc[ex_idx]
names = [k for k in P if k != "naive"]
err = {k: abs_err(v, y) for k, v in P.items()}
champion = rep.res["dev best model"]; print("model named best on development:", champion)
tab = pd.DataFrame({k: score(v, y, c) for k, v in P.items()}).T
tab["skill_pct"] = [(1 - err[k].mean() / err["naive"].mean()) * 100 for k in P]
print(tab.round(4))
for k in P:
    rep.result(f"EXAM MAE {k} (log)", err[k].mean()); rep.result(f"EXAM MAE {k} (USD)", tab.loc[k, "mae_usd"]); rep.result(f"EXAM skill {k} (%)", tab.loc[k, "skill_pct"])
rep.result("EXAM naive MAE (%)", err["naive"].mean() * 100); rep.result("EXAM model named best on dev", champion)
rep.result("EXAM champion skill (%)", tab.loc[champion, "skill_pct"] if champion in tab.index else np.nan)

# %%
bs = {k: block_bootstrap_mean(err[k].values, 10) for k in P}
fig, ax = plt.subplots(figsize=(10, 4)); ks_ = list(P)
m_ = [err[k].mean() * 100 for k in ks_]; lo_ = [np.percentile(bs[k], 2.5) * 100 for k in ks_]; hi_ = [np.percentile(bs[k], 97.5) * 100 for k in ks_]
ax.barh(ks_, m_, xerr=[np.array(m_) - lo_, np.array(hi_) - m_], color=["#31a354" if k == "naive" else "#9ecae1" for k in ks_], capsize=3); ax.invert_yaxis(); ax.axvline(err["naive"].mean() * 100, color="k", ls="--", lw=.8)
ax.set_xlabel("average miss per day (% of price), 95% block-bootstrap range")
rep.fig(fig, "exam_scoreboard", f"On the {len(ex_idx)} exam days the naive rule misses by {err['naive'].mean()*100:.2f}% a day (range {lo_[0]:.2f} to {hi_[0]:.2f}). Models: " + ", ".join(f"{k} {err[k].mean()*100:.2f}%" for k in names) + f". Best is {min(names, key=lambda k: err[k].mean())}.", "1. The exam")

# %%
rows = []
fig, ax = plt.subplots(figsize=(10, 4))
for i, k in enumerate(names):
    dl = (err["naive"] - err[k]).values; b_ = block_bootstrap_mean(dl, 10); lo, hi = np.percentile(b_, [2.5, 97.5]) * 100
    _, p = dm_test(err["naive"], err[k]); rows.append((k, dl.mean() * 100, lo, hi, p, (b_ > 0).mean(), (dl > 0).mean()))
    if i > 0: ax.errorbar(dl.mean() * 100, i - 1, xerr=[[dl.mean() * 100 - lo], [hi - dl.mean() * 100]], fmt="o", color="#e6550d" if lo > 0 else "#4c78a8", capsize=4)
ax.axvline(0, color="k", ls="--", lw=.8); ax.set_yticks(range(len(names) - 1)); ax.set_yticklabels(names[1:]); ax.invert_yaxis(); ax.set_xlabel("average daily gain over naive (percentage points of price), 95% range (seasonal naive not drawn)")
gt = pd.DataFrame(rows, columns=["model", "gain", "lo", "hi", "dm_p", "boot_pos", "win"]).set_index("model")
rep.fig(fig, "exam_gain_forest", f"Gain over naive on the exam: " + "; ".join(f"{k} {gt.loc[k,'gain']:+.3f} ({gt.loc[k,'lo']:+.3f} to {gt.loc[k,'hi']:+.3f}, DM p {gt.loc[k,'dm_p']:.2f})" for k in names[2:]) + f". {int((gt.lo>0).sum())} of {len(names)} ranges sit fully above zero.", "1. The exam")
for k in names: rep.result(f"EXAM DM p vs naive {k}", gt.loc[k, "dm_p"]); rep.result(f"EXAM win days vs naive {k} (%)", gt.loc[k, "win"] * 100)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
for k in ["ridge", "boosting", "LSTM", "AR(1)"]:
    ax[0].hist(block_bootstrap_mean((err["naive"] - err[k]).values, 10) * 100, bins=40, alpha=.5, label=k)
ax[0].axvline(0, color="k", ls="--"); ax[0].set_xlabel("resampled average gain over naive (percentage points)"); ax[0].set_ylabel("resamples"); ax[0].legend(fontsize=8)
ax[1].bar(names, gt["win"] * 100, color="#9ecae1"); ax[1].axhline(50, color="k", ls="--", lw=.8); ax[1].set_ylabel("days the model's miss is smaller than naive's (%)"); plt.setp(ax[1].get_xticklabels(), rotation=30, ha="right")
rep.fig(fig, "exam_resamples_wins", f"Share of the {len(ex_idx)} days on which each model's miss is smaller than naive's: " + ", ".join(f"{k} {gt.loc[k,'win']*100:.0f}%" for k in names[2:]) + ". Resampled gains straddle zero for models whose range crosses it.", "1. The exam")

# %%
usd = tab["mae_usd"]
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.barh(list(P), usd.values, color=["#31a354" if k == "naive" else "#bdbdbd" for k in P]); ax.invert_yaxis(); ax.set_xlabel("average miss per day (USD) on the exam")
rep.fig(fig, "exam_dollars", f"In dollars on the exam: naive {usd['naive']:.0f}, " + ", ".join(f"{k} {usd[k]:.0f}" for k in names) + f". The price over the exam ran from {ce.min():,.0f} to {ce.max():,.0f} dollars, so one percent of price is about {ce.mean()/100:.0f} dollars.", "1. The exam")

# %% [markdown]
# ## 2. Where does the gap come from?

# %%
cum = pd.DataFrame({k: (err["naive"] - err[k]).cumsum() * 100 for k in names[1:]})
fig, ax = plt.subplots(figsize=(11, 3.8)); cum.plot(ax=ax, lw=1.4); ax.axhline(0, color="k", lw=.7); ax.set_ylabel("running total of daily gain over naive (points)"); ax.set_xlabel("")
rep.fig(fig, "exam_cumulative_gain", f"Running total of (naive miss minus model miss). Final values: " + ", ".join(f"{k} {cum[k].iloc[-1]:+.1f}" for k in cum) + f". The line that ends highest is {cum.iloc[-1].idxmax()}; the largest single-day swing in any line is {cum.diff().abs().max().max():.1f} points.", "2. Where the gap comes from")

# %%
fcst_price = c.loc[ex_idx] * np.exp(P["ridge"]); actual_next = c.loc[ex_idx] * np.exp(ye)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].plot(ex_idx + pd.Timedelta(days=1), actual_next, color="k", lw=1, label="actual close"); ax[0].plot(ex_idx + pd.Timedelta(days=1), fcst_price, color="#e6550d", lw=.8, label="ridge forecast made the day before"); ax[0].legend(fontsize=8); ax[0].set_ylabel("USD")
z = slice(-45, None); ax[1].plot((ex_idx + pd.Timedelta(days=1))[z], actual_next.iloc[z], "k-o", ms=3, label="actual"); ax[1].plot((ex_idx + pd.Timedelta(days=1))[z], fcst_price.iloc[z], "-s", ms=3, color="#e6550d", label="ridge"); ax[1].plot((ex_idx + pd.Timedelta(days=1))[z], ce.iloc[z], "--", color="#31a354", lw=1, label="naive (yesterday's close)"); ax[1].legend(fontsize=8); ax[1].set_title("Last 45 days"); plt.setp(ax[1].get_xticklabels(), rotation=30, ha="right")
corr_f = np.corrcoef(P["ridge"], ye)[0, 1]
rep.fig(fig, "exam_price_lines", f"The ridge forecast hugs yesterday's close: its forecast return has standard deviation {P['ridge'].std()*100:.2f}% against {ye.std()*100:.2f}% for actual returns, and the correlation between forecast and actual return is {corr_f:+.3f}.", "2. Where the gap comes from")
rep.result("EXAM corr ridge forecast vs actual", corr_f)

# %%
q3 = X["std20"].loc[dev_idx].quantile([1 / 3, 2 / 3]).values
reg = pd.cut(X["std20"].loc[ex_idx], [-np.inf, q3[0], q3[1], np.inf], labels=["calm", "middle", "wild"])
share_reg = reg.value_counts(normalize=True).reindex(["calm", "middle", "wild"])
mr = pd.DataFrame({k: err[k].groupby(reg).mean() * 100 for k in ["naive"] + names[1:]})
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
mr.plot.bar(ax=ax[0], rot=0); ax[0].set_ylabel("average miss (%)"); ax[0].set_xlabel("volatility regime (20-day std, cut points from development data)"); ax[0].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False)
skr = (1 - mr.drop(columns="naive").div(mr["naive"], axis=0)) * 100; skr.plot.bar(ax=ax[1], rot=0); ax[1].axhline(0, color="k", lw=.7); ax[1].set_ylabel("skill vs naive (%)"); ax[1].set_xlabel("volatility regime"); ax[1].legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(.5, -.24), frameon=False)
rep.fig(fig, "exam_by_regime", f"Exam days by volatility regime: {share_reg['calm']*100:.0f}% calm, {share_reg['middle']*100:.0f}% middle, {share_reg['wild']*100:.0f}% wild. Naive misses {mr.loc['calm','naive']:.2f}% on calm days and {mr.loc['wild','naive']:.2f}% on wild days. Best skill in any regime is {skr.max().max():+.1f}% and worst {skr.min().min():+.1f}%. The cut points come from the development part, where markets were wilder, so most exam days count as calm.", "2. Where the gap comes from")

# %%
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]; tdow = pd.Series((ex_idx + pd.Timedelta(days=1)).dayofweek, index=ex_idx)
mw = pd.DataFrame({k: err[k].groupby(tdow).mean() * 100 for k in ["naive", "ridge", "boosting", "LSTM"]}); mw.index = DOW
fig, ax = plt.subplots(figsize=(10, 3.6)); mw.plot.bar(ax=ax, rot=0); ax.set_ylabel("average miss (%)"); ax.set_xlabel("weekday being forecast")
rep.fig(fig, "exam_by_weekday", f"Naive misses most on {mw['naive'].idxmax()} ({mw['naive'].max():.2f}%) and least on {mw['naive'].idxmin()} ({mw['naive'].min():.2f}%). Each weekday has about {len(ex_idx)//7} exam days, so differences between weekdays are small samples.", "2. Where the gap comes from")

# %%
rm = pd.DataFrame({k: err[k].rolling(30).mean() * 100 for k in ["naive", "ridge", "boosting", "LSTM"]})
fig, ax = plt.subplots(figsize=(11, 3.6)); rm.plot(ax=ax, lw=1.2); ax.set_ylabel("30-day average miss (%)"); ax.set_xlabel("")
rep.fig(fig, "exam_rolling_error", f"The 30-day average miss of naive swings from {rm['naive'].min():.2f}% to {rm['naive'].max():.2f}%. The model lines track it closely; the biggest gap between the best model and naive in any 30-day window is {(rm['naive'] - rm[['ridge','boosting','LSTM']].min(axis=1)).abs().max():.2f} points.", "2. Where the gap comes from")

# %%
worst = err["naive"].sort_values(ascending=False).head(8)
wt = pd.DataFrame({"actual return (%)": (ye.loc[worst.index] * 100).round(1), "naive miss (%)": (worst * 100).round(1), "ridge miss (%)": (err["ridge"].loc[worst.index] * 100).round(1), "boosting miss (%)": (err["boosting"].loc[worst.index] * 100).round(1), "LSTM miss (%)": (err["LSTM"].loc[worst.index] * 100).round(1)})
wt.index = [(i + pd.Timedelta(days=1)).date() for i in wt.index]
fig, ax = plt.subplots(figsize=(10, 3.2)); ax.axis("off"); tb = ax.table(cellText=wt.reset_index().values, colLabels=["day being forecast"] + list(wt.columns), loc="center"); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.4); tb.auto_set_column_width(list(range(6)))
top8 = float(worst.sum() / err["naive"].sum())
rep.fig(fig, "exam_worst_days", f"The 8 worst days for naive (out of {len(ex_idx)}) carry {top8*100:.0f}% of its total miss. The models miss those days by nearly the same amount as naive (ridge {err['ridge'].loc[worst.index].mean()*100:.1f}% against {worst.mean()*100:.1f}%), because no input warned about them.", "2. Where the gap comes from")
rep.result("EXAM share of naive miss from 8 worst days (%)", top8 * 100)

# %% [markdown]
# ## 3. Intervals: how wrong might tomorrow's forecast be?
# **Why:** a point forecast hides the size of the doubt. Using the ridge model's out-of-fold errors on the four development folds, I set a 90% half-width in two ways: one constant number, and one that scales with the recent 20-day volatility. Both are fixed before the exam.

# %%
oof = pd.concat([fit_predict("ridge", X, y, f, lag_cols, **ridge_kw) for f in folds]); res_dev = (y.loc[oof.index] - oof)
qc = res_dev.abs().quantile(.9); qs = (res_dev.abs() / X["std20"].loc[oof.index]).quantile(.9)
half_c = pd.Series(qc, index=ex_idx); half_s = qs * X["std20"].loc[ex_idx]
cov_c = ((ye - P["ridge"]).abs() <= half_c); cov_s = ((ye - P["ridge"]).abs() <= half_s)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
x_ = ex_idx + pd.Timedelta(days=1)
ax[0].fill_between(x_, (P["ridge"] - half_s) * 100, (P["ridge"] + half_s) * 100, color="#9ecae1", alpha=.6, label="90% range, scaled by volatility"); ax[0].plot(x_, ye * 100, "k.", ms=3, label="actual return"); ax[0].set_ylabel("return (%)"); ax[0].legend(fontsize=8)
rc = pd.DataFrame({"constant width": cov_c.groupby(reg).mean() * 100, "volatility-scaled": cov_s.groupby(reg).mean() * 100})
rc.plot.bar(ax=ax[1], rot=0); ax[1].axhline(90, color="k", ls="--", lw=.8); ax[1].set_ylabel("coverage on the exam (%)"); ax[1].set_xlabel("volatility regime"); ax[1].set_ylim(50, 100)
rep.fig(fig, "exam_intervals", f"A 90% range should hold 90% of days. Constant width ({qc*100:.1f}% each side) covers {cov_c.mean()*100:.0f}% overall: {rc.loc['calm','constant width']:.0f}% on calm days and {rc.loc['wild','constant width']:.0f}% on wild days. Volatility-scaled covers {cov_s.mean()*100:.0f}% overall ({rc.loc['calm','volatility-scaled']:.0f}% calm, {rc.loc['wild','volatility-scaled']:.0f}% wild).", "3. Intervals")
rep.result("EXAM interval coverage constant (%)", cov_c.mean() * 100); rep.result("EXAM interval coverage scaled (%)", cov_s.mean() * 100)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
ax[0].hist(res_dev * 100, bins=60, color="#bdbdbd", density=True, alpha=.8, label="development folds"); ax[0].hist((ye - P["ridge"]) * 100, bins=60, color="#e6550d", density=True, alpha=.5, label="exam"); ax[0].set_xlabel("ridge forecast error (%)"); ax[0].legend(fontsize=8); ax[0].set_xlim(-25, 25)
wd = half_s * 2 * 100; ax[1].plot(x_, wd, color="#31a354"); ax[1].set_ylabel("width of the 90% range (points)")
rep.fig(fig, "exam_error_shift", f"Forecast error spread on development folds (std {res_dev.std()*100:.2f}%) against the exam (std {(ye-P['ridge']).std()*100:.2f}%). The volatility-scaled range is between {wd.min():.1f} and {wd.max():.1f} points wide, so it breathes with the market.", "3. Intervals")

# %% [markdown]
# ## 4. Direction and a toy trading test
# **Why:** an investor often asks only "up or down". The honest comparison is against always saying "up" and against a coin flip. The trading test uses a simple rule: hold Ethereum for tomorrow when the model says up, otherwise hold cash. A fee of 0.1% is charged for each change of position. This is a teaching test, not advice.

# %%
dirp = {"always up": pd.Series(True, index=ex_idx), "repeat today's move": R.loc[ex_idx, "repeat today's move"] > 0, "reverse today's move": R.loc[ex_idx, "repeat today's move"] < 0,
        "AR(1)": P["AR(1)"] > 0, "ridge": P["ridge"] > 0, "boosting": P["boosting"] > 0, "LSTM": P["LSTM"] > 0,
        "logistic": pd.Series(fit_predict("logit", X, y, exam).values > .5, index=ex_idx), "boosted classifier": pd.Series(fit_predict("lgbm_clf", X, y, exam).values > .5, index=ex_idx)}
da = pd.Series({k: (v == (ye > 0)).mean() * 100 for k, v in dirp.items()}); nx = len(ex_idx); hw = 1.96 * np.sqrt(.25 / nx) * 100
fig, ax = plt.subplots(figsize=(10, 4)); ax.barh(da.index, da.values, xerr=hw, color="#9ecae1", capsize=3); ax.axvline(50, color="k", ls="--", lw=.8); ax.set_xlim(35, 65); ax.invert_yaxis(); ax.set_xlabel("days with the right direction (%), error bar = coin-flip noise")
pb = {k: stats.binomtest(int((v == (ye > 0)).sum()), nx, .5).pvalue for k, v in dirp.items()}
rep.fig(fig, "exam_direction", f"Right direction on {da.min():.1f}% to {da.max():.1f}% of {nx} exam days; always 'up' gets {da['always up']:.1f}% (up days were {(ye>0).mean()*100:.1f}% of the exam). Coin-flip noise is +-{hw:.1f} points. Best is '{da.idxmax()}' at {da.max():.1f}% (binomial p {pb[da.idxmax()]:.2f} against a coin).", "4. Direction and trading")
rep.result("EXAM direction always up (%)", da["always up"]); rep.result("EXAM direction best (%)", da.max()); rep.result("EXAM direction best model", da.idxmax()); rep.result("EXAM up days (%)", (ye > 0).mean() * 100)

# %%
fee = .001; eq = {}
def run(pos):
    pos = pos.astype(float); turn = pos.diff().abs().fillna(pos.abs()); ret = pos * (np.exp(ye) - 1) - fee * turn; return (1 + ret).cumprod()
eq["buy and hold"] = run(pd.Series(True, index=ex_idx))
for k in ["ridge", "boosting", "LSTM", "reverse today's move"]: eq[k + " signal"] = run(dirp[k])
eq = pd.DataFrame(eq); eq.loc[ex_idx[0] - pd.Timedelta(days=1)] = 1.0; eq = eq.sort_index()
fig, ax = plt.subplots(figsize=(11, 3.8)); eq.plot(ax=ax, lw=1.3); ax.axhline(1, color="k", lw=.6); ax.set_ylabel("value of 1 dollar (cash at the same time stays at 1)"); ax.set_xlabel("")
flips = {k: int(dirp[k.replace(' signal', '')].astype(int).diff().abs().sum()) for k in eq.columns if k != "buy and hold"}
rep.fig(fig, "exam_trading", f"After fees of 0.1% per change of position, 1 dollar becomes " + ", ".join(f"{k} {eq[k].iloc[-1]:.2f}" for k in eq.columns) + f". The signals changed position {min(flips.values())} to {max(flips.values())} times over the exam. This is one path over one year, so a gap of {abs(eq.drop(columns='buy and hold').iloc[-1].max()-eq['buy and hold'].iloc[-1]):.2f} dollars against buy and hold says little about luck.", "4. Direction and trading")
for k in eq.columns: rep.result(f"EXAM trading final {k}", eq[k].iloc[-1])

# %% [markdown]
# ## 5. What do the models use? Two views
# **Why:** two different methods, so one cannot mislead alone. Ridge coefficients read the model's own weights; permutation importance asks the data how much the exam error grows when an input is shuffled.

# %%
rg = make_model("ridge", **ridge_kw).fit(X.iloc[:exam[0] + 1][lag_cols], y.iloc[:exam[0] + 1])
coef = pd.Series(rg[-1].coef_, index=lag_cols); top = coef.abs().sort_values(ascending=False).head(12).index
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.barh(top, coef[top] * 100, color=["#31a354" if v > 0 else "#e6550d" for v in coef[top]]); ax.invert_yaxis(); ax.axvline(0, color="k", lw=.7); ax.set_xlabel("effect on forecast return (points) of a 1-std move in the input")
rep.fig(fig, "ridge_coefficients", f"Biggest ridge weight is '{top[0]}' ({coef[top[0]]*100:+.3f} points per standard deviation). The sum of absolute weights is {coef.abs().sum()*100:.3f} points while the average daily move is {y.abs().mean()*100:.2f} points, so the model barely moves its forecast.", "5. What the models use")
rep.result("ridge largest weight feature", top[0])

# %%
gbm = make_model("lgbm", **lgbm_kw).fit(X.iloc[:exam[0] + 1], y.iloc[:exam[0] + 1]); Xe = X.loc[ex_idx]
base = (gbm.predict(Xe) - ye.values); base_mae = np.abs(base).mean(); g_ = np.random.default_rng(SEED); reps = knob(10, 2); imp = {}
for col in X.columns:
    ds = []
    for _ in range(reps):
        Xs = Xe.copy(); Xs[col] = g_.permutation(Xs[col].values); ds.append(np.abs(gbm.predict(Xs) - ye.values).mean() - base_mae)
    imp[col] = (np.mean(ds) * 100, np.std(ds) * 100)
imp = pd.DataFrame(imp, index=["mean", "std"]).T.sort_values("mean", ascending=False); t12 = imp.head(12)
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.barh(t12.index, t12["mean"], xerr=t12["std"], color="#9ecae1", capsize=3); ax.invert_yaxis(); ax.axvline(0, color="k", lw=.7); ax.set_xlabel("rise in average miss when the input is shuffled (points), exam days")
rep.fig(fig, "boosting_permutation", f"Shuffling '{imp.index[0]}' raises the boosted model's exam miss by {imp['mean'].iloc[0]:.3f} points, the most of any input. {int((imp['mean']>0).sum())} of {len(imp)} inputs raise the miss when shuffled; {int((imp['mean']<0).sum())} lower it, which means the model was using them as noise.", "5. What the models use")
rep.result("boosting top permutation feature", imp.index[0])

# %%
fig, ax = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True); Xd = X.iloc[:exam[0] + 1].sample(min(600, exam[0] + 1), random_state=SEED)
pdv = {}
for a_, f_ in zip(ax, ["r_lag1", "std20", "range1", "dvol1"]):
    gr = np.quantile(X[f_].iloc[:exam[0] + 1], np.linspace(.02, .98, 20)); vals = []
    for v in gr:
        Xt = Xd.copy(); Xt[f_] = v; vals.append(gbm.predict(Xt).mean())
    pdv[f_] = (gr, np.array(vals)); a_.plot(gr, np.array(vals) * 100, color="#e6550d"); a_.set_xlabel(f_)
ax[0].set_ylabel("average forecast return (%)")
rngs = {k: (v[1].max() - v[1].min()) * 100 for k, v in pdv.items()}
rep.fig(fig, "boosting_partial_dependence", f"Partial dependence of the boosted forecast on four inputs. The forecast moves by at most {max(rngs.values()):.2f} points across the whole range of any of them ({', '.join(f'{k} {v:.2f}' for k, v in rngs.items())}). The typical daily move is {y.abs().mean()*100:.1f} points.", "5. What the models use")

# %% [markdown]
# ## 6. Does any edge survive trading costs? Holding for 1, 7 and 30 days
# **Why:** a forecast only matters if someone can act on it for less than it earns. Rule: at the close, hold Ethereum for the next h days if the model forecasts a rise, otherwise hold cash; trade only every h days. Every change of position pays a fee, and so does the final sale. Buy and hold pays one fee in and one out. I use fees from 0 to 1% per trade (0.1% is a typical exchange taker fee) and report the ratio of the strategy's final value to buy and hold's: above 1 means the signal added value after costs. Models are the finalists with the settings fixed in part 2; nothing is retuned for h = 7 or 30.
#
# **Reading the result:** one year (exam) or two years (four development folds) holds only 12 to 24 trades at h = 30, so these ratios have wide error bars. They show whether an edge is even visible, not whether it is proven.

# %%
from features import make_xy as _mk
fee_grid = np.arange(0, .01001, .0005); HZ = [1, 7, 30]
def final_value(pred, yh, h, fee, always=False):
    pr, yy = pred.iloc[::h], yh.reindex(pred.index).iloc[::h]
    pos = pd.Series(1.0, index=pr.index) if always else (pr > 0).astype(float)
    turn = pos.diff().abs().fillna(pos); net = pos * (np.exp(yy) - 1) - fee * turn
    return float((1 + net).prod() * (1 - fee * pos.iloc[-1]))
curves = {}; trades = {}
for h in HZ:
    Xh, yh, ch = _mk(d, h); fh, exh = split_positions(len(Xh), h)
    for nm, cols_, kw_ in (("AR(1)", ["r_lag1"], dict(alpha=1.0)), ("ridge", [f"r_lag{i}" for i in range(1, n_lags + 1)] + [c_ for c_ in Xh.columns if not c_.startswith("r_lag")], ridge_kw)):
        for span, pr in (("development folds", pd.concat([fit_predict("ridge", Xh, yh, f, cols_, **kw_) for f in fh])), ("exam", fit_predict("ridge", Xh, yh, exh, cols_, **kw_))):
            curves[(h, nm, span)] = np.array([final_value(pr, yh, h, f) / final_value(pr, yh, h, f, always=True) for f in fee_grid])
            trades[(h, nm, span)] = int((pr.iloc[::h] > 0).astype(int).diff().abs().sum())
fig, ax = plt.subplots(1, 2, figsize=(13, 4), sharey=True); cols3 = {1: "#4c78a8", 7: "#e6550d", 30: "#31a354"}
for a_, span in zip(ax, ["development folds", "exam"]):
    for (h, nm, sp), v in curves.items():
        if sp == span: a_.plot(fee_grid * 100, v, color=cols3[h], ls="-" if nm == "ridge" else "--", label=f"{h} day, {nm}")
    a_.axhline(1, color="k", lw=.8); a_.axvline(.1, color="grey", ls=":"); a_.set_title(span); a_.set_xlabel("fee per trade (%)")
ax[0].set_ylabel("final value, signal / buy and hold"); ax[0].legend(fontsize=7, ncol=2)
free = {k: v[0] for k, v in curves.items()}; at01 = {k: v[2] for k, v in curves.items()}
rep.fig(fig, "cost_curves", f"Strategy value relative to buy and hold as the fee grows (dotted line is 0.1%). With free trading the ratio runs from {min(free.values()):.2f} to {max(free.values()):.2f} across 12 cases; at a 0.1% fee it runs from {min(at01.values()):.2f} to {max(at01.values()):.2f}. {sum(v > 1.0001 for v in at01.values())} of 12 cases are above 1 at 0.1%; several of the 12 never trade, so they sit at exactly 1. One year or two years of data is a short sample.", "6. Costs")

# %%
rows = []
for (h, nm, sp), v in curves.items():
    if trades[(h, nm, sp)] == 0:
        be = "always long, same as buy and hold"
    elif v[0] < 1:
        be = "none, behind even with free trading"
    else:
        last = int(np.argmax(v < 1)) - 1 if (v < 1).any() else len(v) - 1
        be = f"{fee_grid[last]*100:.2f}"
    rows.append({"horizon (days)": h, "model": nm, "span": sp, "changes of position": trades[(h, nm, sp)], "ratio at 0% fee": round(v[0], 2), "ratio at 0.1% fee": round(v[2], 2), "highest fee with ratio at least 1 (%)": be})
ct = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(12, 4.6)); ax.axis("off"); tb = ax.table(cellText=ct.values, colLabels=list(ct.columns), loc="center", cellLoc="center"); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 1.25); tb.auto_set_column_width(list(range(7)))
flat = int((ct["changes of position"] == 0).sum()); active = ct[ct["changes of position"] > 0]; beat = active[active["ratio at 0.1% fee"] > 1]
rep.fig(fig, "cost_table", f"Break-even table. {flat} of {len(ct)} cases never leave the market (the forecast is always up, so the signal equals buy and hold). Of the {len(active)} cases that trade, {len(beat)} stay above buy and hold at a 0.1% fee: " + ("; ".join(f"{r_[0]} day {r_[1]} on {r_[2]} (ratio {r_[5]:.2f})" for r_ in beat.itertuples(index=False)) or "none") + f". Exam cases that trade: " + ", ".join(f"{r_[0]} day {r_[1]} {r_[5]:.2f}" for r_ in active[active.span == 'exam'].itertuples(index=False)) + ".", "6. Costs")
rep.result("cost cases that never trade (always long)", flat); rep.result("cost trading cases above buy and hold at 0.1% fee", len(beat)); rep.result("cost trading cases total", len(active))
for (h, nm, sp), v in curves.items(): rep.result(f"cost ratio {sp} {h}d {nm} at 0.1% fee", v[2]); rep.result(f"cost ratio {sp} {h}d {nm} at 0% fee", v[0])

# %% [markdown]
# ## 7. Did the development scoreboard predict the exam?

# %%
dv = pd.Series({k: rep.res[f"dev skill {k} (%)"] for k in ["seasonal naive", "best rule: " + best_rule, "AR(1)", "ridge", "boosting", "LSTM"]})
exv = pd.Series({k: tab.loc[k, "skill_pct"] for k in dv.index})
fig, ax = plt.subplots(figsize=(7, 4.2)); sel = [k for k in dv.index if k != "seasonal naive"]
ax.scatter(dv[sel], exv[sel], s=60, color="#4c78a8")
for k in sel: ax.annotate(k.replace("best rule: ", "rule: ")[:26], (dv[k], exv[k]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.axhline(0, color="k", lw=.6); ax.axvline(0, color="k", lw=.6); ax.set_xlabel("skill vs naive on development folds (%)"); ax.set_ylabel("skill vs naive on the exam (%)")
rho = stats.spearmanr(dv[sel], exv[sel])[0]
rep.fig(fig, "dev_vs_exam", f"Development skill and exam skill for {len(sel)} candidates (seasonal naive left out because its miss is far larger). Rank agreement (Spearman, only {len(sel)} points) is {rho:+.2f}. Exam skill ranges from {exv[sel].min():+.2f}% to {exv[sel].max():+.2f}%; the model named best on development scored {exv.get(champion, np.nan):+.2f}%.", "7. The answer")
rep.result("dev vs exam rank agreement", rho)

# %%
best_exam = names[int(np.argmax([tab.loc[k, "skill_pct"] for k in names]))]
beats = [k for k in names[1:] if gt.loc[k, "lo"] > 0]
ans = pd.DataFrame({"yardstick": ["average miss (log scale)", "average miss (USD)", "right direction", "toy trading, 1 dollar after fees"],
                    "naive or always up": [f"{err['naive'].mean()*100:.2f}%", f"{tab.loc['naive','mae_usd']:.0f}", f"{da['always up']:.1f}%", f"{eq['buy and hold'].iloc[-1]:.2f} (buy and hold)"],
                    "best model": [f"{err[best_exam].mean()*100:.2f}% ({best_exam})", f"{tab.loc[best_exam,'mae_usd']:.0f}", f"{da.drop('always up').max():.1f}% ({da.drop('always up').idxmax()})", f"{eq.drop(columns='buy and hold').iloc[-1].max():.2f} ({eq.drop(columns='buy and hold').iloc[-1].idxmax()})"]})
fig, ax = plt.subplots(figsize=(10, 2.2)); ax.axis("off"); tb = ax.table(cellText=ans.values, colLabels=list(ans.columns), loc="center", cellLoc="left"); tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.6); tb.auto_set_column_width([0, 1, 2])
rep.fig(fig, "answer_table", f"The question, on the exam: models whose gain over naive has a 95% range fully above zero: {len(beats)} ({', '.join(beats) if beats else 'none'}). Best average miss: {best_exam} at {tab.loc[best_exam,'skill_pct']:+.2f}% vs naive. Best direction: {da.drop('always up').max():.1f}% against {da['always up']:.1f}% for always 'up'.", "7. The answer")
rep.result("EXAM models clearly beating naive", len(beats)); rep.result("EXAM best average-miss model", best_exam); rep.result("EXAM best average-miss skill (%)", tab.loc[best_exam, "skill_pct"])
