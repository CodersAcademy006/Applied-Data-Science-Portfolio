# %% [markdown]
# # Household power, part 3: the sealed forecast
#
# The last 180 measured days (about six months) have been locked away since part 2. This notebook opens them **once**. Everything about the model was fixed before looking: which features, which settings, which interval widths. Whatever the numbers say, they go in the report.
#
# **What happens here**
# 1. Refit the chosen models on the development part only (everything up to 8 days before the exam starts).
# 2. Forecast each exam day one day ahead, as if every morning we only knew the days before it.
# 3. Score against the simple rules, with a **block bootstrap** (resample whole weeks of days with replacement, 200 times) to turn one number into a range.
# 4. Check the prediction intervals: did they cover as often as promised?
# 5. Look at the errors by weekday, month, holiday period and hour, and at the worst days one by one.
# 6. Explain the model with two different tools (permutation importance and SHAP) and with partial dependence.
#
# **Words used here**
# * **Block bootstrap**: redrawing the exam days in chunks of 7 consecutive days, so the draws keep the day-to-day links a plain shuffle would break.
# * **Permutation importance**: shuffle one feature and see how much the miss grows. A big rise means the model leans on it.
# * **SHAP value**: how many kWh one feature pushed one forecast up or down from the average forecast.
# * **Partial dependence**: the average forecast as one feature moves across its range with the others left as they are. **ICE** lines show the same for single days.
# * **Coverage**: the share of true values that fell inside the interval.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from scipy.stats import norm
from reportkit import Report, stage
from data import SMOKE, OUT_DIR, GAP, EXAM_DAYS, load_hourly, daily_frame, hourly_series, split_dates, period_label, season, knob
from features import daily_features, groups, rules, hw_forecasts, fit_hw, hourly_features
from models import hgb, score, conformal_halfwidth, coverage, SEED
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(OUT_DIR); res = rep.res
need = ["tuned depth", "tuned learning rate", "final loss", "final feature groups", "best simple rule on dev"]
assert all(k in res for k in need), "run notebook 02 first"
hourly = load_hourly(); d = daily_frame(hourly); hs = hourly_series(hourly).rename_axis(None)
exam_start, last_day, dev_end = split_dates(d)
X, y = daily_features(d, 1); G = groups(1)
FEATS = [c for k in G for c in G[k] if k in res["final feature groups"]]
DEPTH, LR, LOSS = int(res["tuned depth"]), float(res["tuned learning rate"]), res["final loss"]
tr = (X.index <= dev_end) & y.notna(); ex = (X.index >= exam_start) & (X.index <= last_day) & y.notna()
assert X.index[tr].max() < exam_start - pd.Timedelta(days=GAP), "training must stop before the gap"
print(f"train targets up to {dev_end.date()} ({int(tr.sum())} days); exam {exam_start.date()} to {last_day.date()} ({int(ex.sum())} measured days); {len(FEATS)} features; depth {DEPTH}, lr {LR}, loss {LOSS}")

# %% [markdown]
# ## 1. Opening the exam
# **Why a gap:** training days stop 8 days before the first exam day. A day-ahead forecast for the first exam day may use the actual values of the gap days (they have happened by then). It was not trained on them.

# %%
model = hgb(DEPTH, LR, loss=LOSS).fit(X.loc[tr, FEATS], y[tr])
pred = pd.Series(model.predict(X.loc[ex, FEATS]), index=X.index[ex]); truth = y[ex]
R = rules(d, 1); a_, g_ = fit_hw(y, dev_end); hwf = hw_forecasts(y, a_, g_, hmax=14)
preds = {"Gradient boosting": pred, "Holt-Winters": hwf[1][ex], **{k: R[k][ex] for k in ["last value (carry latest day forward)", "seasonal naive (same weekday)", "average of last 4 same weekdays", "moving average of last 7 days"]}}
preds = {k: v for k, v in preds.items() if v.notna().all()}
sc = pd.DataFrame({k: score(truth, v) for k, v in preds.items()}).T.sort_values("mae")
best_rule = res["best simple rule on dev"]
print("rule chosen on the development part:", best_rule); sc.round(2)

# %%
bt_dev = pd.read_csv(f"{OUT_DIR}/reports/dev_oof.csv", index_col=0, parse_dates=True)
LV = knob([.5, .7, .8, .9, .95], [.5, .9])
hw_c = {L: conformal_halfwidth(bt_dev.resid.abs(), L) for L in LV}; sd = bt_dev.resid.std()
q_models = {}
for L in LV:
    q_models[L] = [hgb(DEPTH, LR, quantile=q_).fit(X.loc[tr, FEATS], y[tr]) for q_ in ((1 - L) / 2, (1 + L) / 2)]
ints = {"conformal": {L: (pred - hw_c[L], pred + hw_c[L]) for L in LV},
        "normal": {L: (pred - norm.ppf(.5 + L / 2) * sd, pred + norm.ppf(.5 + L / 2) * sd) for L in LV},
        "quantile boosting": {L: tuple(pd.Series(m.predict(X.loc[ex, FEATS]), index=pred.index) for m in q_models[L]) for L in LV}}
L90 = .9
fig, ax = plt.subplots(figsize=(12, 4))
lo, hi = ints["conformal"][L90]
ax.fill_between(pred.index, lo, hi, color="#9ecae1", alpha=.5, label="90% interval (conformal)"); ax.plot(truth.index, truth, color="k", lw=1.2, label="actual"); ax.plot(pred.index, pred, color="#e6550d", lw=1, label="forecast")
out = (truth < lo) | (truth > hi); ax.scatter(truth.index[out], truth[out], color="#c0504d", s=25, zorder=4, label="outside the interval")
ax.set_ylabel("energy per day (kWh)"); ax.legend(ncol=4, fontsize=8)
mae_m = sc.loc["Gradient boosting", "mae"]
rep.fig(fig, "exam_forecast", f"Exam days {truth.index.min().date()} to {truth.index.max().date()}: the one-day-ahead forecast misses by {mae_m:.2f} kWh on average. {int(out.sum())} of {len(truth)} days ({100*out.mean():.0f}%) fall outside the 90% interval.", "1. The sealed exam")
for k, v in sc.mae.items(): rep.result(f"EXAM MAE {k} (kWh)", round(float(v), 3))
rep.result("EXAM days scored", int(len(truth)))

# %% [markdown]
# ## 2. How sure are we of the score? Block bootstrap
# **Why:** 180 days is one draw from a long future. I redraw the exam in whole-week chunks 200 times and recompute each method's average miss. The spread of those values is a fair range for the score, and the paired difference says how often the model beats the rule.

# %%
rng = np.random.default_rng(SEED); N = len(truth); B = knob(200, 20); blk = 7
err = pd.DataFrame({k: (v - truth).abs() for k, v in preds.items()}).values
nb = int(np.ceil(N / blk)); idx = np.array([np.concatenate([(s_ + np.arange(blk)) % N for s_ in rng.integers(0, N, nb)])[:N] for _ in range(B)])
boot = pd.DataFrame({k: err[idx, j].mean(axis=1) for j, k in enumerate(preds)})
fig, ax = plt.subplots(figsize=(9, 3.8))
ordr = boot.mean().sort_values().index; lo_, hi_ = boot[ordr].quantile(.025), boot[ordr].quantile(.975)
ax.barh(ordr, boot[ordr].mean(), xerr=[boot[ordr].mean() - lo_, hi_ - boot[ordr].mean()], color=["#3182bd" if k == "Gradient boosting" else "#bdbdbd" for k in ordr], capsize=3); ax.invert_yaxis(); ax.set_xlabel("average miss per day (kWh), 95% range over resampled exams")
rep.fig(fig, "exam_scoreboard", f"Gradient boosting: {boot['Gradient boosting'].mean():.2f} kWh (95% range {boot['Gradient boosting'].quantile(.025):.2f} to {boot['Gradient boosting'].quantile(.975):.2f}). Best rule from the development part, '{best_rule}': {boot[best_rule].mean():.2f} kWh ({boot[best_rule].quantile(.025):.2f} to {boot[best_rule].quantile(.975):.2f}).", "1. The sealed exam")
diff = boot["Gradient boosting"] - boot[best_rule]; win = float((diff < 0).mean())
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.hist(diff, bins=25, color="#756bb1"); ax.axvline(0, color="k"); ax.set_xlabel("model miss minus rule miss (kWh); below 0 = model better"); ax.set_ylabel("resampled exams")
rep.fig(fig, "exam_bootstrap_difference", f"The model beats '{best_rule}' in {100*win:.0f}% of {B} resampled exams. The average gap is {diff.mean():+.2f} kWh with a 95% range of {diff.quantile(.025):+.2f} to {diff.quantile(.975):+.2f} kWh.", "1. The sealed exam")
skill = 100 * (1 - sc.loc["Gradient boosting", "mae"] / sc.loc[best_rule, "mae"])
rep.result("EXAM skill vs best dev rule (%)", round(float(skill), 1)); rep.result("EXAM share of resampled exams the model wins (%)", round(100 * win, 1))
rep.result("EXAM MAE gradient boosting 95% low", round(float(boot["Gradient boosting"].quantile(.025)), 3)); rep.result("EXAM MAE gradient boosting 95% high", round(float(boot["Gradient boosting"].quantile(.975)), 3))
verdict("Check set in advance: the model beats the best simple rule on the sealed exam", skill > 0 and win > .9, f"skill {skill:.1f}%, model wins in {100*win:.0f}% of resampled exams.")

# %% [markdown]
# ## 3. Do the intervals keep their promise?

# %%
cov = pd.DataFrame({m: {L: coverage(truth, *ints[m][L]) for L in LV} for m in ints})
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for m in cov: ax[0].plot(LV, cov[m], marker="o", label=m)
ax[0].plot([.45, 1], [.45, 1], color="k", ls="--", lw=.8); ax[0].set_xlabel("promised coverage"); ax[0].set_ylabel("actual coverage on the exam"); ax[0].legend(fontsize=8)
wd = pd.DataFrame({m: {L: float((ints[m][L][1] - ints[m][L][0]).mean()) for L in LV} for m in ints}); wd.plot(marker="o", ax=ax[1]); ax[1].set_xlabel("promised coverage"); ax[1].set_ylabel("average width (kWh)")
c90 = cov.loc[.9]
rep.fig(fig, "interval_calibration_exam", f"At the promised 90%, actual coverage on {len(truth)} exam days is {', '.join(f'{k} {v:.0%}' for k, v in c90.items())}. Average widths at 90%: {', '.join(f'{k} {v:.1f} kWh' for k, v in wd.loc[.9].items())}.", "2. Intervals")
for k, v in c90.items(): rep.result(f"EXAM 90% interval coverage, {k}", round(float(v), 3))
inside = ((truth >= ints["conformal"][.9][0]) & (truth <= ints["conformal"][.9][1])).astype(float)
fig, ax = plt.subplots(figsize=(11, 3.4)); roll = inside.rolling(30, min_periods=15).mean(); ax.plot(roll.index, roll.values); ax.axhline(.9, color="k", ls="--"); ax.set_ylabel("coverage over the last 30 days"); ax.set_ylim(0, 1.05)
rep.fig(fig, "rolling_coverage", f"The 30-day rolling coverage of the 90% conformal interval ranges from {roll.min():.0%} to {roll.max():.0%}. It {'stays at or above' if roll.min() >= .9 else 'drops below'} the promised 90% line at its lowest point, so the interval's honesty changes during the exam.", "2. Intervals")

# %% [markdown]
# ## 4. Where do the errors live?
# **Why:** one average hides the days that matter. I cut the exam errors by weekday, month and holiday period.

# %%
e = pd.DataFrame({"y": truth, "pred": pred}); e["abs"] = (e.pred - e.y).abs(); e["signed"] = e.pred - e.y; e["dow"] = e.index.dayofweek; e["month"] = e.index.month; e["period"] = period_label(e.index).values; e["in90"] = inside
DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
bw = e.groupby("dow")["abs"].mean(); ax[0].bar(DOW, [bw.get(i, np.nan) for i in range(7)], color="#3182bd"); ax[0].set_ylabel("average miss (kWh)")
cw = e.groupby("dow").in90.mean(); ax[1].bar(DOW, [cw.get(i, np.nan) for i in range(7)], color="#9ecae1"); ax[1].axhline(.9, color="k", ls="--"); ax[1].set_ylabel("90% interval coverage")
rep.fig(fig, "error_by_weekday", f"The largest average miss is on {DOW[int(bw.idxmax())]} ({bw.max():.2f} kWh) and the smallest on {DOW[int(bw.idxmin())]} ({bw.min():.2f} kWh). Interval coverage by weekday runs from {cw.min():.0%} to {cw.max():.0%}.", "3. Error analysis")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
bm_ = e.groupby("month")["abs"].mean(); ax[0].bar(bm_.index.astype(str), bm_.values, color="#e6550d"); ax[0].set_xlabel("month"); ax[0].set_ylabel("average miss (kWh)")
bp = e.groupby("period").agg(m=("abs", "mean"), n=("abs", "size")); ax[1].barh(bp.index, bp.m, color="#fd8d3c"); ax[1].set_xlabel("average miss (kWh)"); ax[1].invert_yaxis()
rep.fig(fig, "error_by_month_period", f"By month the miss runs from {bm_.min():.2f} kWh (month {int(bm_.idxmin())}, {int(e.groupby('month').size()[bm_.idxmin()])} days) to {bm_.max():.2f} kWh (month {int(bm_.idxmax())}, {int(e.groupby('month').size()[bm_.idxmax()])} days). Months with few days are noisy. By period: " + ", ".join(f"{k} {r_.m:.2f} kWh ({int(r_.n)} days)" for k, r_ in bp.iterrows()) + ".", "3. Error analysis")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].scatter(e.y, e.pred, s=14, alpha=.6); lim = [float(e.y.min()) - 1, float(e.y.max()) + 1]; ax[0].plot(lim, lim, color="k", lw=.8); ax[0].set_xlabel("actual (kWh)"); ax[0].set_ylabel("forecast (kWh)")
ax[1].hist(e.signed, bins=30, color="#4c78a8"); ax[1].axvline(0, color="k"); ax[1].set_xlabel("forecast minus actual (kWh)")
rep.fig(fig, "exam_residuals", f"Forecasts track actuals with a correlation of {e.y.corr(e.pred):.2f}. The misses average {e.signed.mean():+.2f} kWh and their standard deviation is {e.signed.std():.2f} kWh. Low actual days sit {'above' if e.signed[e.y < e.y.quantile(.1)].mean() > 0 else 'below'} the diagonal: the lowest tenth of days is overforecast by {e.signed[e.y < e.y.quantile(.1)].mean():+.1f} kWh on average.", "3. Error analysis")
cum = (pd.Series((pred - truth).abs()) - pd.Series((preds[best_rule] - truth).abs())).cumsum()
fig, ax = plt.subplots(figsize=(11, 3.4)); ax.plot(cum.index, cum.values); ax.axhline(0, color="k", lw=.8); ax.set_ylabel("running total of (model miss minus rule miss), kWh")
rep.fig(fig, "cumulative_advantage", f"A falling line means the model is ahead of '{best_rule}'. After {len(cum)} days the running total is {cum.iloc[-1]:+.0f} kWh; its lowest point was {cum.min():+.0f} kWh on {cum.idxmin().date()} and its highest {cum.max():+.0f} kWh on {cum.idxmax().date()}.", "3. Error analysis")

# %% [markdown]
# ## 5. By hour of the day
# **Why:** the same question, forecast at midnight for each hour of the next day. Training hours stop with the development part. Two rules compete: the same hour yesterday and the same hour a week ago.

# %%
XH = hourly_features(hs, d.kwh); yh = hs
trh = (XH.index < dev_end + pd.Timedelta(days=1)) & yh.notna(); exh = (XH.index >= exam_start) & (XH.index < last_day + pd.Timedelta(days=1)) & yh.notna()
hm = hgb(DEPTH, LR, iters=knob(200, 60)).fit(XH[trh], yh[trh]); ph = pd.Series(hm.predict(XH[exh]), index=XH.index[exh])
rows = pd.DataFrame({"y": yh[exh], "model": ph, "same hour yesterday": XH.lag24[exh], "same hour last week": XH.lag168[exh]}).dropna()
eh = rows.drop(columns="y").sub(rows.y, axis=0).abs()
byh = eh.groupby(rows.index.hour).mean()
fig, ax = plt.subplots(figsize=(10, 3.8)); byh.plot(ax=ax, marker="o", ms=3); ax.set_xlabel("hour of the day"); ax.set_ylabel("average miss (kW)"); ax.set_xticks(range(0, 24, 2))
rep.fig(fig, "error_by_hour", f"Across {len(rows):,} exam hours the hourly model misses by {eh['model'].mean():.2f} kW, the same hour yesterday by {eh['same hour yesterday'].mean():.2f} kW and last week by {eh['same hour last week'].mean():.2f} kW. The model's worst hour is {int(byh['model'].idxmax())}:00 ({byh['model'].max():.2f} kW) and its best is {int(byh['model'].idxmin())}:00 ({byh['model'].min():.2f} kW).", "4. Hour by hour")
rep.result("EXAM hourly MAE model (kW)", round(float(eh["model"].mean()), 3)); rep.result("EXAM hourly MAE same hour yesterday (kW)", round(float(eh["same hour yesterday"].mean()), 3))
Hh = eh["model"].groupby([rows.index.dayofweek, rows.index.hour]).mean().unstack(1)
fig, ax = plt.subplots(figsize=(11, 3.6)); sns.heatmap(Hh, cmap="YlOrRd", ax=ax, yticklabels=DOW, cbar_kws={"label": "average miss (kW)"}); ax.set_xlabel("hour of the day"); ax.set_ylabel("")
pk = Hh.stack().idxmax()
rep.fig(fig, "hour_weekday_error", f"The hardest slot is {DOW[pk[0]]} at {pk[1]}:00 (miss {Hh.stack().max():.2f} kW); the easiest is {DOW[Hh.stack().idxmin()[0]]} at {Hh.stack().idxmin()[1]}:00 ({Hh.stack().min():.2f} kW).", "4. Hour by hour")

# %% [markdown]
# ## 6. How far ahead? The horizon curve on the exam
# Each horizon has its own model, trained on the development part only.

# %%
HS = knob([1, 2, 3, 5, 7, 10, 14], [1, 3, 7]); hz = {k: [] for k in ["Gradient boosting", "Holt-Winters", "seasonal naive (same weekday)", "moving average of last 7 days"]}
for h_ in HS:
    Xh, _ = daily_features(d, h_); Rh = rules(d, h_); Gh = [c for k, g in groups(h_).items() if k in res["final feature groups"] for c in g]
    trh_, exh_ = (Xh.index <= dev_end) & y.notna(), (Xh.index >= exam_start) & (Xh.index <= last_day) & y.notna() & Rh["seasonal naive (same weekday)"].notna() & Rh["moving average of last 7 days"].notna()
    mh = hgb(DEPTH, LR, loss=LOSS).fit(Xh.loc[trh_, Gh], y[trh_]); ps = mh.predict(Xh.loc[exh_, Gh]); t_ = y[exh_]
    hz["Gradient boosting"].append(score(t_, ps)["mae"]); hz["Holt-Winters"].append(score(t_, hwf[h_][exh_])["mae"])
    for k in ("seasonal naive (same weekday)", "moving average of last 7 days"): hz[k].append(score(t_, Rh[k][exh_])["mae"])
fig, ax = plt.subplots(figsize=(9, 4))
for k, v in hz.items(): ax.plot(HS, v, marker="o", label=k)
ax.set_xlabel("days ahead (horizon)"); ax.set_ylabel("average miss on the exam (kWh)"); ax.legend(fontsize=8)
rep.fig(fig, "horizon_curve_exam", f"On the exam, gradient boosting misses by {hz['Gradient boosting'][0]:.2f} kWh at {HS[0]} day ahead and {hz['Gradient boosting'][-1]:.2f} kWh at {HS[-1]} days ahead. Seasonal naive: {hz['seasonal naive (same weekday)'][0]:.2f} and {hz['seasonal naive (same weekday)'][-1]:.2f} kWh. Holt-Winters: {hz['Holt-Winters'][0]:.2f} and {hz['Holt-Winters'][-1]:.2f} kWh.", "5. Forecast horizon")

# %% [markdown]
# ## 7. The worst days, one by one
# **Why:** an average hides what went wrong. I list the eight biggest misses and check each against what I know: was the day odd in part 1, a holiday, next to an unknown day, or far below the usual level (an empty home)?

# %%
odd = pd.read_csv(f"{OUT_DIR}/reports/odd_days.csv", index_col=0, parse_dates=True)
w = e.sort_values("abs", ascending=False).head(8).copy()
w["odd day (part 1)"] = w.index.isin(odd.index); w["holiday/break"] = w.period != "ordinary day"
w["next to unknown day"] = [bool(d.kwh.isna().reindex([i - pd.Timedelta(days=k) for k in (1, 7)]).any()) for i in w.index]
w["usual level"] = [float(y[:i - pd.Timedelta(days=1)].tail(28).mean()) for i in w.index]
w["weekday"] = [DOW[i] for i in w.dow]
w["what happened"] = np.where(w.y < .6 * w["usual level"], "much lower than usual (empty home?)", np.where(w.y > 1.4 * w["usual level"], "much higher than usual", "within the usual range"))
w[["weekday", "y", "pred", "signed", "usual level", "odd day (part 1)", "holiday/break", "next to unknown day", "what happened"]].round(1)

# %%
fig, ax = plt.subplots(figsize=(11, 3.8)); xs = np.arange(len(w)); ax.bar(xs - .2, w.y, .4, label="actual"); ax.bar(xs + .2, w.pred, .4, label="forecast"); ax.plot(xs, w["usual level"], "k_", ms=18, label="last 28 days average")
ax.set_xticks(xs); ax.set_xticklabels([f"{i.date()}\n{wd}" for i, wd in zip(w.index, w.weekday)], fontsize=8); ax.set_ylabel("energy per day (kWh)"); ax.legend(fontsize=8)
nlow, nodd = int((w["what happened"].str.startswith("much lower")).sum()), int(w["odd day (part 1)"].sum())
rep.fig(fig, "worst_days", f"The eight biggest misses range from {w['abs'].min():.1f} to {w['abs'].max():.1f} kWh. {nlow} of them are days far below the usual level, {nodd} were already flagged as odd days in part 1, and {int(w['holiday/break'].sum())} fall in a holiday or break period.", "6. Mistakes")
rep.result("EXAM worst-8 days: share flagged odd in part 1 (%)", round(100 * nodd / len(w), 0))
od = e.index.isin(odd.index)
if od.any():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].bar(["odd days", "other days"], [e["abs"][od].mean(), e["abs"][~od].mean()], color=["#c0504d", "#3182bd"]); ax[0].set_ylabel("average miss (kWh)")
    ax[1].bar(["odd days", "other days"], [e.in90[od].mean(), e.in90[~od].mean()], color=["#c0504d", "#3182bd"]); ax[1].axhline(.9, color="k", ls="--"); ax[1].set_ylabel("90% interval coverage")
    txt = f"Inside the exam, {int(od.sum())} days were flagged odd in part 1. Their average miss is {e['abs'][od].mean():.2f} kWh against {e['abs'][~od].mean():.2f} kWh on other days, and their interval coverage is {e.in90[od].mean():.0%} against {e.in90[~od].mean():.0%}."
else:
    fig, ax = plt.subplots(figsize=(10, 3.2)); ax.plot(odd.index, odd.kwh, "o", color="#c0504d", label=f"odd days from part 1 ({len(odd)})")
    ax.axvspan(e.index.min(), e.index.max(), color="#9ecae1", alpha=.4, label="exam window"); ax.set_ylabel("energy per day (kWh)"); ax.legend(fontsize=8); ax.set_title("Where the odd days fall against the exam window")
    txt = f"None of the {len(odd)} days flagged odd in part 1 falls inside the exam window ({e.index.min():%d %b %Y} to {e.index.max():%d %b %Y}), so the exam cannot show how the forecast copes with them."
rep.fig(fig, "odd_days_exam", txt, "6. Mistakes")

# %% [markdown]
# ## 8. What does the model use? Two methods and partial dependence
# **Why two methods:** permutation importance measures damage when a feature is scrambled. SHAP measures how much each feature moved each forecast. If both rank the same features first, the story is solid.

# %%
Xe = X.loc[ex, FEATS]; base_mae = float((pred - truth).abs().mean()); rr = np.random.default_rng(SEED); NREP = knob(20, 3); pi = {}
for c in FEATS:
    v = []
    for _ in range(NREP):
        Xs = Xe.copy(); Xs[c] = rr.permutation(Xs[c].values); v.append(float(np.abs(model.predict(Xs) - truth.values).mean()) - base_mae)
    pi[c] = (np.mean(v), np.std(v))
pi = pd.DataFrame(pi, index=["mean", "std"]).T.sort_values("mean", ascending=False)
top = pi.head(12)
fig, ax = plt.subplots(figsize=(8, 4.4)); ax.barh(top.index, top["mean"], xerr=top["std"], color="#756bb1", capsize=2); ax.invert_yaxis(); ax.set_xlabel("increase in average miss when shuffled (kWh)")
rep.fig(fig, "permutation_importance", f"Shuffling '{pi.index[0]}' raises the miss by {pi['mean'].iloc[0]:.2f} kWh, the most of any feature, followed by '{pi.index[1]}' ({pi['mean'].iloc[1]:.2f}) and '{pi.index[2]}' ({pi['mean'].iloc[2]:.2f}). {int((pi['mean'] > 0.02).sum())} of {len(pi)} features matter by more than 0.02 kWh.", "7. Interpretation")

# %%
import shap
nrow = int(min(knob(2000, 40), len(Xe))); bg = X.loc[tr, FEATS].sample(min(100, int(tr.sum())), random_state=SEED)
with stage("shap", 600):
    expl = shap.Explainer(model.predict, bg, algorithm="permutation", seed=SEED)(Xe.iloc[:nrow], max_evals=2 * len(FEATS) + 1)
sv = pd.DataFrame(expl.values, columns=FEATS); mabs = sv.abs().mean().sort_values(ascending=False)
plt.figure(figsize=(8, 5)); shap.plots.beeswarm(expl, max_display=12, show=False); figs = plt.gcf()
rep.fig(figs, "shap_summary", f"On {nrow} exam days the features that move forecasts most are '{mabs.index[0]}' (average push {mabs.iloc[0]:.2f} kWh), '{mabs.index[1]}' ({mabs.iloc[1]:.2f}) and '{mabs.index[2]}' ({mabs.iloc[2]:.2f}). Each dot is one day; colour shows whether the feature value was high or low.", "7. Interpretation")
top_f = mabs.index[0]
fig, ax = plt.subplots(figsize=(6.5, 4)); ax.scatter(Xe.iloc[:nrow][top_f], sv[top_f], s=10, alpha=.6); ax.axhline(0, color="k", lw=.8); ax.set_xlabel(top_f); ax.set_ylabel("SHAP value (kWh)")
rep.fig(fig, "shap_dependence", f"How '{top_f}' moves the forecast: its SHAP values run from {sv[top_f].min():+.1f} to {sv[top_f].max():+.1f} kWh across the exam. The rank correlation between the feature and its push is {stats.spearmanr(Xe.iloc[:nrow][top_f].fillna(Xe[top_f].median()), sv[top_f])[0]:+.2f}.", "7. Interpretation")

# %%
cmp = pd.DataFrame({"permutation": pi["mean"], "shap": mabs}).dropna()
rho = stats.spearmanr(cmp.permutation, cmp.shap)[0]
fig, ax = plt.subplots(figsize=(5.8, 5)); ax.scatter(cmp.permutation, cmp.shap, s=22)
for n, r_ in cmp.sort_values("shap", ascending=False).head(6).iterrows(): ax.annotate(n, (r_.permutation, r_.shap), fontsize=7)
ax.set_xlabel("permutation importance (kWh)"); ax.set_ylabel("average |SHAP| (kWh)")
t5p, t5s = set(cmp.permutation.nlargest(5).index), set(cmp.shap.nlargest(5).index)
rep.fig(fig, "importance_agreement", f"The two methods rank the {len(cmp)} features with a Spearman correlation of {rho:.2f}. {len(t5p & t5s)} of the top 5 features appear in both lists.", "7. Interpretation")
rep.result("EXAM permutation vs SHAP rank correlation", round(float(rho), 3)); rep.result("EXAM top feature (SHAP)", top_f)

# %%
from sklearn.inspection import PartialDependenceDisplay
pf = [f for f in list(mabs.index[:4]) if Xe[f].nunique() > 3][:4]
Xp = X.loc[tr, FEATS].fillna(X.loc[tr, FEATS].median()).sample(min(400, int(tr.sum())), random_state=SEED)
fig, ax = plt.subplots(1, len(pf), figsize=(3.6 * len(pf), 3.6), sharey=True)
PartialDependenceDisplay.from_estimator(model, Xp, pf, kind="both", subsample=40, ax=np.atleast_1d(ax), random_state=SEED, ice_lines_kw={"alpha": .15, "color": "grey"}, pd_line_kw={"color": "#e6550d", "lw": 2})
rng_ = {f: (Xp[f].quantile(.05), Xp[f].quantile(.95)) for f in pf}
curv = []
for f in pf:
    g_ = np.linspace(*rng_[f], 8); Xt = Xp.copy(); out_ = []
    for v in g_: Xt[f] = v; out_.append(model.predict(Xt).mean())
    curv.append(out_[-1] - out_[0])
rep.fig(fig, "partial_dependence", "Average forecast as each top feature moves from its 5th to its 95th percentile (training rows): " + ", ".join(f"'{f}' changes it by {c:+.1f} kWh" for f, c in zip(pf, curv)) + ". Grey lines are single days; the orange line is their average.", "7. Interpretation")

# %% [markdown]
# ## Limits, in plain words
# 1. One household. Nothing here says how any other home behaves.
# 2. The exam is six months from one stretch of time. The block bootstrap widens the range for that, but it cannot invent a different year.
# 3. Weather is not in the data. Cold snaps and heat waves move energy use and the model has no way to know them in advance.
# 4. A family leaving for a week lowers use for days; no model with these inputs foresees that. The worst days above show how large those misses are.
# 5. Holidays are French public holidays and a rough guess of school breaks (no official school calendar was used).

# %%
print("figures:", rep.count())
