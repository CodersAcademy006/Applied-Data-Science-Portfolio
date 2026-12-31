# %% [markdown]
# # 2015 US flights, part 3: the final exam (November and December), opened once
#
# Everything is settled before this notebook: the features, the settings, the baseline rule, the range calibration. Here I train the classifier on January to October with those settings and score November and December exactly once. The exam months hold Thanksgiving and the December holidays, so this is a harder test than a random slice of the year.
#
# **What this notebook covers**
# 1. **Late 15+ minutes:** score against the best simple rule, with ranges that come from resampling whole days. Calibration, how many late flights the model finds when it flags the riskiest share, how the score moves through the exam months and across what was known about the aircraft.
# 2. **Minutes late with an 80% range:** pinball loss, coverage before and after calibration, coverage by hour, airline and airport.
# 3. **Airport-level error table.** For the busiest airports: actual and predicted late rate, bias, ranking quality, error in minutes, coverage.
# 4. **Cancellations:** the rare-event question, forward in time.
# 5. **Interpretation with two methods:** permutation importance and SHAP, then partial dependence.
# 6. **Limits.**
#
# **Words I use**
# * **Bootstrap by day:** redraw the exam days with replacement 200 times and recompute the score each time. The spread is the uncertainty. I redraw whole days because flights on one day share weather and congestion, so redrawing single flights would make the result look more certain than it is.
# * **Calibration:** among flights given a 40% chance of being late, are about 40% really late?
# * **Permutation importance:** shuffle one column in the exam rows and see how much the score drops. A big drop means the model relied on that column.
# * **SHAP:** a way to split one prediction into pushes from each feature. The average size of the push (ignoring sign) ranks features.
# * **Partial dependence:** set one feature to each value in a grid for every row, and average the predictions. It shows the model's average response to that feature.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from scipy import stats
from IPython.display import display, Markdown
from sklearn.metrics import roc_curve, precision_recall_curve, brier_score_loss
from reportkit import Report, stage
from data import SMOKE, SAMPLE, MODELS, HUBS, AIRPORTS_F, AIRLINES_F
from features import prepare, FEATS, SCHEDULE, AIRPORT, CASCADE, GROUPS, CATS, rule_fit, rule_apply, rule_quantiles, rule_quantiles_apply, rule_scores
from models import clf, quant, take, wauc, score, pinball, interval_stats, recall_at_top, day_bootstrap, FINAL_CAP, SEED
pd.set_option("display.width", 170, "display.max_columns", 40)
sns.set_palette("deep")
rep = Report("/tmp/flights_smoke" if SMOKE else PROJ)
BLUE, RED, ORANGE, GREY, GREEN = "#4c78a8", "#c0504d", "#f58518", "#b0b0b0", "#59a14f"
B = 20 if SMOKE else 200
CFG = json.loads((MODELS / "config.json").read_text()); BEST = CFG["best_params"]; FITW = "w" if CFG["fit_weighted"] else None
with stage("load", 900): df = prepare(pd.read_parquet(SAMPLE)); airlines = pd.read_parquet(AIRLINES_F)
AL = dict(zip(airlines.IATA_CODE, airlines.AIRLINE))
dev_all, ex_all = df[df.split != "exam"], df[df.split == "exam"]
dv, ev = dev_all[dev_all.valid], ex_all[ex_all.valid]
marker = MODELS / "exam_opened.txt"
if marker.exists(): print("NOTE: a previous run already opened the exam. Nothing below is tuned on it, so the numbers are the same.")
marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S")); print(f"development rows {len(dev_all):,}; exam rows {len(ex_all):,} ({len(ev):,} landed flights); settings frozen: {BEST}, weighted fit {CFG['fit_weighted']}")

# %% [markdown]
# ## 1. Fit on January to October, predict November and December
# The classifier gets the October data too (more recent months), with the settings I chose in part 2. The baseline rule is refit on the same months.

# %%
with stage("final fit", 1800):
    dtr = take(dv, FINAL_CAP)
    model = clf(**BEST).fit(dtr[FEATS], dtr.y15, sample_weight=None if FITW is None else dtr[FITW])
    p = model.predict_proba(ev[FEATS])[:, 1]
rules = rule_scores(dv, ev); rule_name = CFG["best_rule"] if CFG["best_rule"] in rules else "R4 airline and hour"; pr_ = rules[rule_name]; p0 = rules["R0 overall rate"]
m_model, m_rule, m_base = score(ev.y15, p, ev.w), score(ev.y15, pr_, ev.w), score(ev.y15, p0, ev.w)
print(f"exam late rate (weighted): {100*m_model['base']:.1f}% | model AUC {m_model['auc']:.4f} | best rule ({rule_name}) {m_rule['auc']:.4f}")

# %%
y_, w_ = ev.y15.to_numpy(), ev.w.to_numpy(); pm_, rr_ = np.asarray(p), np.asarray(pr_)
def fn(i):
    yi, wi = y_[i], w_[i]
    return [wauc(yi, pm_[i], wi), wauc(yi, rr_[i], wi), brier_score_loss(yi, pm_[i], sample_weight=wi), brier_score_loss(yi, rr_[i], sample_weight=wi)]
with stage("bootstrap", 1800): bs = day_bootstrap(ev.reset_index(drop=True), fn, B=B)
lo, hi = np.percentile(bs, [2.5, 97.5], axis=0); diff = bs[:, 0] - bs[:, 1]; dlo, dhi = np.percentile(diff, [2.5, 97.5])
fig, ax = plt.subplots(1, 2, figsize=(11.5, 3.9), constrained_layout=True)      # constrained layout keeps the axis labels inside the picture
ax[0].errorbar([0, 1], [m_model["auc"], m_rule["auc"]], yerr=[[m_model["auc"] - lo[0], m_rule["auc"] - lo[1]], [hi[0] - m_model["auc"], hi[1] - m_rule["auc"]]], fmt="o", color="k", capsize=6, ms=8)
ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["boosting model", "best simple rule"]); ax[0].set_xlim(-.5, 1.5); ax[0].set_ylabel("exam AUC (95% day-bootstrap range)"); ax[0].set_title("Exam AUC")
ax[1].hist(diff, bins=30, color=BLUE); ax[1].axvline(0, color=RED, ls="--"); ax[1].axvline(diff.mean(), color="k"); ax[1].set_xlabel(f"model AUC minus rule AUC, {B} redraws of exam days"); ax[1].set_title("Is the gain real?")
wins = float((diff > 0).mean())
rep.fig(fig, "exam_auc", f"Exam AUC is {m_model['auc']:.3f} (95% range {lo[0]:.3f} to {hi[0]:.3f}) for the model and {m_rule['auc']:.3f} ({lo[1]:.3f} to {hi[1]:.3f}) for '{rule_name}'. The gain is {m_model['auc']-m_rule['auc']:+.3f} with a 95% range of {dlo:+.3f} to {dhi:+.3f}; the model came out ahead in {100*wins:.0f}% of the {B} redraws. {'Zero is outside the range, so the gain is real by this test' if dlo > 0 else 'Zero is inside the range, so this test cannot separate the two'}.", "19. Exam: late 15+")
for k, v in {"EXAM AUC model": m_model["auc"], "EXAM AUC best rule": m_rule["auc"], "EXAM AUC gain": m_model["auc"] - m_rule["auc"], "EXAM AUC gain low": dlo, "EXAM AUC gain high": dhi, "EXAM late rate %": 100 * m_model["base"], "EXAM brier model": m_model["brier"], "EXAM brier rule": m_rule["brier"], "EXAM AP model": m_model["ap"]}.items(): rep.result(k, round(float(v), 4))
rep.result("exam best rule name", rule_name)

# %%
fm, tm, _ = roc_curve(y_, pm_, sample_weight=w_); fr, tr_, _ = roc_curve(y_, rr_, sample_weight=w_)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2)); ax[0].plot(fm, tm, color=BLUE, label=f"model (AUC {m_model['auc']:.3f})"); ax[0].plot(fr, tr_, color=GREY, label=f"best rule ({m_rule['auc']:.3f})"); ax[0].plot([0, 1], [0, 1], "k:", lw=.8)
ax[0].set_xlabel("share of on-time flights wrongly flagged"); ax[0].set_ylabel("share of late flights found"); ax[0].legend(); ax[0].set_title("ROC curve, exam months")
order = np.argsort(-pm_); cw = np.cumsum(w_[order] * y_[order]) / (w_ * y_).sum(); xs = np.cumsum(w_[order]) / w_.sum()
order_r = np.argsort(-rr_); cwr = np.cumsum(w_[order_r] * y_[order_r]) / (w_ * y_).sum(); xr = np.cumsum(w_[order_r]) / w_.sum()
ax[1].plot(100 * xs, 100 * cw, color=BLUE, label="model"); ax[1].plot(100 * xr, 100 * cwr, color=GREY, label="best rule"); ax[1].plot([0, 100], [0, 100], "k:", lw=.8)
ax[1].set_xlabel("% of flights flagged (riskiest first)"); ax[1].set_ylabel("% of late flights among them"); ax[1].legend(); ax[1].set_title("Gain curve")
f20 = lambda xs_, cw_: float(np.interp(0.2, xs_, cw_))
rep.fig(fig, "roc_gain", f"Flagging the riskiest 20% of flights finds {100*f20(xs, cw):.0f}% of the late ones with the model and {100*f20(xr, cwr):.0f}% with the best rule (random flagging would find 20%). Riskiest 40%: {100*float(np.interp(.4, xs, cw)):.0f}% against {100*float(np.interp(.4, xr, cwr)):.0f}%.", "19. Exam: late 15+")
rep.result("EXAM share of late flights found in riskiest 20% (model) %", round(100 * f20(xs, cw), 1)); rep.result("EXAM share of late flights found in riskiest 20% (rule) %", round(100 * f20(xr, cwr), 1))

# %%
dec = pd.qcut(pd.Series(pm_).rank(method="first"), 10, labels=False)
cal = pd.DataFrame({"d": dec, "p": pm_, "y": y_, "w": w_}).groupby("d").apply(lambda g: pd.Series({"pred": np.average(g.p, weights=g.w), "actual": np.average(g.y, weights=g.w)}))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9)); ax[0].plot(100 * cal.pred, 100 * cal.actual, "o-", color=BLUE); ax[0].plot([0, 100], [0, 100], "k:", lw=.8); ax[0].set_xlabel("predicted % late (average in the decile)"); ax[0].set_ylabel("actual % late"); ax[0].set_title("Calibration by decile")
ax[1].hist(pm_, bins=40, weights=w_ / 1e3, color=BLUE); ax[1].set_xlabel("predicted chance of being late"); ax[1].set_ylabel("thousand flights"); ax[1].set_title("What the model says")
gap = float((cal.pred - cal.actual).abs().mean())
rep.fig(fig, "exam_calibration", f"Averaged over deciles the predicted and actual late rates differ by {100*gap:.1f} points; overall predicted {100*np.average(pm_, weights=w_):.1f}% against actual {100*m_model['base']:.1f}% ({'the model is too optimistic' if np.average(pm_, weights=w_) < m_model['base'] else 'the model is too pessimistic'} on average). Safest decile: predicted {100*cal.pred.iloc[0]:.0f}%, actual {100*cal.actual.iloc[0]:.0f}%. Riskiest: predicted {100*cal.pred.iloc[-1]:.0f}%, actual {100*cal.actual.iloc[-1]:.0f}%.", "19. Exam: late 15+")
rep.result("EXAM calibration gap (average points)", round(100 * gap, 2)); rep.result("EXAM predicted late rate %", round(100 * float(np.average(pm_, weights=w_)), 2))

# %%
dly = ev.assign(p=pm_, pr=rr_).groupby("doy").apply(lambda g: pd.Series({"actual": np.average(g.y15, weights=g.w), "model": np.average(g.p, weights=g.w), "rule": np.average(g.pr, weights=g.w)}))
dates = pd.Timestamp("2015-01-01") + pd.to_timedelta(dly.index, unit="D")
fig, ax = plt.subplots(figsize=(12, 3.9)); ax.plot(dates, 100 * dly.actual, color="k", label="actual"); ax.plot(dates, 100 * dly.model, color=BLUE, label="model"); ax.plot(dates, 100 * dly.rule, color=GREY, label="best rule")
for d0, d1, lab in [("2015-11-25", "2015-11-30", "Thanksgiving"), ("2015-12-23", "2015-12-27", "Christmas")]: ax.axvspan(pd.Timestamp(d0), pd.Timestamp(d1), color=ORANGE, alpha=.15); ax.text(pd.Timestamp(d0), ax.get_ylim()[1] * .97, lab, fontsize=8, va="top")
ax.set_ylabel("% of flights late 15+ (daily)"); ax.legend(ncol=3); ax.set_title("Day by day in the exam months")
cd_m = float(np.corrcoef(dly.actual, dly.model)[0, 1]); cd_r = float(np.corrcoef(dly.actual, dly.rule)[0, 1]); mae_m, mae_r = float((dly.actual - dly.model).abs().mean()), float((dly.actual - dly.rule).abs().mean())
worst = (dly.actual - dly.model).abs().idxmax()
rep.fig(fig, "exam_daily", f"Across the {len(dly)} exam days the correlation of daily predicted and actual late rate is {cd_m:.2f} for the model and {cd_r:.2f} for the best rule; the average daily miss is {100*mae_m:.1f} points for the model and {100*mae_r:.1f} for the rule. The day the model misses most is {pd.Timestamp('2015-01-01') + pd.Timedelta(days=int(worst)):%d %b} (actual {100*dly.actual[worst]:.0f}%, predicted {100*dly.model[worst]:.0f}%).", "19. Exam: late 15+")
rep.result("EXAM daily-rate correlation model", round(cd_m, 3)); rep.result("EXAM daily-rate correlation rule", round(cd_r, 3))

# %%
def slice_auc(mask_fn):
    return wauc(y_[mask_fn], pm_[mask_fn], w_[mask_fn]), wauc(y_[mask_fn], rr_[mask_fn], w_[mask_fn]), int(mask_fn.sum())
rows = []
for mth in (11, 12): msk = (ev.MONTH == mth).to_numpy(); rows.append((f"month {mth}", *slice_auc(msk)))
sl_ = np.where(ev.prev_arr_delay.notna(), "previous leg landed", np.where(ev.prev_dep_delay.notna(), "previous leg airborne", np.where(ev.slack.notna(), "previous leg not yet flown", "no previous leg known")))
for s in pd.unique(sl_): rows.append((s, *slice_auc(sl_ == s)))
for hb, lab in [((ev.hour < 9), "before 9:00"), ((ev.hour >= 9) & (ev.hour < 15), "9:00 to 14:59"), ((ev.hour >= 15), "15:00 or later")]: rows.append((lab, *slice_auc(hb.to_numpy())))
sdf = pd.DataFrame(rows, columns=["slice", "model", "rule", "n"]); sdf = sdf[sdf.n > (30 if not SMOKE else 5)]
fig, ax = plt.subplots(figsize=(10.5, 3.9)); x = np.arange(len(sdf)); ax.bar(x - .2, sdf.rule, .4, color=GREY, label="best rule"); ax.bar(x + .2, sdf.model, .4, color=BLUE, label="model")
ax.set_xticks(x); ax.set_xticklabels([f"{s}\n({n:,})" for s, n in zip(sdf.slice, sdf.n)], fontsize=7, rotation=15); ax.set_ylim(.5, max(sdf.model.max(), sdf.rule.max()) + .04); ax.set_ylabel("exam AUC"); ax.legend(); ax.set_title("Exam AUC inside slices")
sdf["gain"] = sdf.model - sdf.rule
rep.fig(fig, "exam_slices", f"Inside slices the model's gain over the rule ranges from {sdf.gain.min():+.3f} ('{sdf.loc[sdf.gain.idxmin(),'slice']}') to {sdf.gain.max():+.3f} ('{sdf.loc[sdf.gain.idxmax(),'slice']}'). Month 11 AUC {sdf.set_index('slice').loc['month 11','model']:.3f}, month 12 {sdf.set_index('slice').loc['month 12','model']:.3f}.", "19. Exam: late 15+")

# %% [markdown]
# ## 2. Minutes late with an 80% range
# The three percentile models were fitted on January to September (part 2). The range is widened by the amount found on 16-31 October. The exam shows whether it still holds in November and December.

# %%
qm = joblib.load(MODELS / "quantile_models.joblib"); QS = (0.1, 0.5, 0.9); off = CFG["cqr_offset"]
qp = np.sort(np.column_stack([qm[q].predict(ev[FEATS]) for q in QS]), axis=1); lo_c, hi_c = qp[:, 0] - off, qp[:, 2] + off
rt = rule_quantiles(dv, ["airline", "hour"]); q_rule = rule_quantiles_apply(ev, rt, ["airline", "hour"])
yq = ev.late_min.to_numpy()
pin = pd.DataFrame({"rule table": [pinball(yq, q_rule[:, i], q, w_) for i, q in enumerate(QS)], "boosting": [pinball(yq, qp[:, i], q, w_) for i, q in enumerate(QS)]}, index=[f"q{int(q*100)}" for q in QS])
cv_ = {"rule table": interval_stats(yq, q_rule[:, 0], q_rule[:, 2], w_), "boosting, raw": interval_stats(yq, qp[:, 0], qp[:, 2], w_), "boosting, calibrated": interval_stats(yq, lo_c, hi_c, w_)}
def fnq(i): return [interval_stats(yq[i], lo_c[i], hi_c[i], w_[i])["coverage"], interval_stats(yq[i], qp[i, 0], qp[i, 2], w_[i])["coverage"]]
with stage("bootstrap q", 1800): bq = day_bootstrap(ev.reset_index(drop=True), fnq, B=B)
cl, ch = np.percentile(bq, [2.5, 97.5], axis=0)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); pin.plot.bar(ax=ax[0], rot=0, color=[GREY, BLUE]); ax[0].set_ylabel("pinball loss, exam (lower is better)"); ax[0].set_title("Percentile errors")
names = list(cv_); ax[1].bar(names, [100 * cv_[n]["coverage"] for n in names], color=[GREY, ORANGE, BLUE]); ax[1].axhline(80, color=RED, ls="--"); ax[1].set_ylim(0, 105); ax[1].set_ylabel("% inside the 10th-90th range"); ax[1].set_title("Coverage on the exam (target 80%)")
for i, n in enumerate(names): ax[1].text(i, 100 * cv_[n]["coverage"] - 4, f"{100*cv_[n]['coverage']:.1f}%\nwidth {cv_[n]['width']:.0f} min", ha="center", va="top", fontsize=8, color="white", fontweight="bold")
ax[1].tick_params(axis="x", labelsize=8)
rep.fig(fig, "exam_quantiles", f"Exam pinball loss at the median: {pin.loc['q50','boosting']:.2f} for boosting and {pin.loc['q50','rule table']:.2f} for the rule table. The calibrated 10th-90th range covers {100*cv_['boosting, calibrated']['coverage']:.1f}% of exam flights (95% range from day bootstrap {100*cl[0]:.1f}% to {100*ch[0]:.1f}%) at an average width of {cv_['boosting, calibrated']['width']:.0f} minutes; the uncalibrated range covers {100*cv_['boosting, raw']['coverage']:.1f}%, the rule table {100*cv_['rule table']['coverage']:.1f}%. The target is 80%.", "20. Exam: minutes late")
rep.result("EXAM coverage of 10-90 range, calibrated %", round(100 * cv_["boosting, calibrated"]["coverage"], 2)); rep.result("EXAM coverage of 10-90 range, uncalibrated %", round(100 * cv_["boosting, raw"]["coverage"], 2))
rep.result("EXAM width of calibrated range (min)", round(cv_["boosting, calibrated"]["width"], 1)); rep.result("EXAM median pinball boosting", round(float(pin.loc["q50", "boosting"]), 3)); rep.result("EXAM median pinball rule table", round(float(pin.loc["q50", "rule table"]), 3))

# %%
ev = ev.assign(lo=lo_c, hi=hi_c, med=qp[:, 1], inside=((yq >= lo_c) & (yq <= hi_c)).astype(float), wid=hi_c - lo_c, q10=(yq < qp[:, 0]).astype(float), q50=(yq < qp[:, 1]).astype(float), q90=(yq < qp[:, 2]).astype(float))
cb = ev.groupby("hour").apply(lambda g: pd.Series({"cov": np.average(g.inside, weights=g.w), "n": len(g)})); cb = cb[(cb.n >= (10 if not SMOKE else 3)) & (cb.index >= 5)]
ca = ev.groupby("AIRLINE", observed=True).apply(lambda g: pd.Series({"cov": np.average(g.inside, weights=g.w), "n": len(g)})); ca = ca[ca.n >= (10 if not SMOKE else 3)].sort_values("cov")
fig, ax = plt.subplots(1, 3, figsize=(16, 4.2), layout="constrained"); ax[0].plot(cb.index, 100 * cb["cov"], "o-", color=BLUE); ax[0].axhline(80, color=RED, ls="--"); ax[0].set_xlabel("scheduled hour"); ax[0].set_ylabel("exam coverage %"); ax[0].set_title("Coverage by hour")
ax[1].barh([AL.get(a, a) for a in ca.index], 100 * ca["cov"], color=BLUE); ax[1].axvline(80, color=RED, ls="--"); ax[1].set_xlabel("exam coverage %"); ax[1].set_title("Coverage by airline")
tails = [100 * ev.q10.mul(ev.w).sum() / ev.w.sum(), 100 * ev.q50.mul(ev.w).sum() / ev.w.sum(), 100 * ev.q90.mul(ev.w).sum() / ev.w.sum()]
ax[2].plot([10, 50, 90], tails, "o-", color=BLUE); ax[2].plot([0, 100], [0, 100], "k:", lw=.8); ax[2].set_xlabel("promised % of flights below the predicted percentile"); ax[2].set_ylabel("actual %"); ax[2].set_title("Are the percentiles honest?")
rep.fig(fig, "exam_coverage_groups", f"By hour, exam coverage runs from {100*cb['cov'].min():.0f}% to {100*cb['cov'].max():.0f}%; by airline from {100*ca['cov'].min():.0f}% ({AL.get(ca.index[0], ca.index[0])}) to {100*ca['cov'].max():.0f}% ({AL.get(ca.index[-1], ca.index[-1])}). The predicted 10th, 50th and 90th percentiles have {tails[0]:.1f}%, {tails[1]:.1f}% and {tails[2]:.1f}% of exam flights below them (promised: 10, 50, 90).", "20. Exam: minutes late")
rep.result("EXAM share below predicted p10 %", round(tails[0], 2)); rep.result("EXAM share below predicted p50 %", round(tails[1], 2)); rep.result("EXAM share below predicted p90 %", round(tails[2], 2))

# %% [markdown]
# ## 3. Airport-level error table
# **Why:** an average over the country can hide a model that is badly wrong at one airport. For the 25 busiest departure airports I report: the actual and predicted late rate and their gap (**bias**), the AUC inside the airport, the average miss of the median minutes prediction (**MAE**: mean absolute error, in minutes), and the coverage of the 80% range. The three hubs are shown with their full data; other airports rest on sample rows weighted by 20, so their numbers carry more noise (shown in the `n rows` column).

# %%
ev["pm"] = pm_; ev["pr"] = rr_
def airport_row(g):
    return pd.Series({"n rows": len(g), "flights": g.w.sum(), "actual late %": 100 * np.average(g.y15, weights=g.w), "model %": 100 * np.average(g.pm, weights=g.w), "rule %": 100 * np.average(g.pr, weights=g.w),
                      "AUC model": wauc(g.y15, g.pm, g.w) if g.y15.nunique() > 1 else np.nan, "AUC rule": wauc(g.y15, g.pr, g.w) if g.y15.nunique() > 1 else np.nan,
                      "MAE median (min)": np.average((g.late_min - g.med).abs(), weights=g.w), "coverage %": 100 * np.average(g.inside, weights=g.w)})
topA = ev.assign(o=ev.origin.astype(str)).groupby("o").w.sum().sort_values(ascending=False).head(25).index
at = ev.assign(o=ev.origin.astype(str))[ev.origin.astype(str).isin(topA)].groupby("o").apply(airport_row).loc[topA]
at["bias model (pts)"] = at["model %"] - at["actual late %"]; at["bias rule (pts)"] = at["rule %"] - at["actual late %"]; at["hub"] = [i in HUBS for i in at.index]
at.round(2).to_csv(rep.dir / "airport_error_table.csv"); at.round(2)

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 5.4)); a_ = at.sort_values("bias model (pts)")
ax[0].barh(a_.index, a_["bias model (pts)"], color=[RED if h else BLUE for h in a_.hub]); ax[0].axvline(0, color="k", lw=.8); ax[0].set_xlabel("predicted minus actual late rate (points); red = hub"); ax[0].set_title("Model bias by airport")
ax[1].scatter(at["AUC rule"], at["AUC model"], s=np.sqrt(at.flights) / 3, c=[RED if h else BLUE for h in at.hub], alpha=.8); lim = [np.nanmin(at[["AUC rule", "AUC model"]].values) - .02, np.nanmax(at[["AUC rule", "AUC model"]].values) + .02]
ax[1].plot(lim, lim, "k:", lw=.8)
placed = []; span = lim[1] - lim[0]
for i, r in at.sort_values("AUC model", ascending=False).iterrows():
    if i in HUBS or abs(r["AUC model"] - r["AUC rule"]) > at.eval("`AUC model` - `AUC rule`").abs().quantile(.85):
        near = sum(abs(r["AUC rule"] - a) < .08 * span and abs(r["AUC model"] - b) < .03 * span for a, b in placed); placed.append((r["AUC rule"], r["AUC model"]))
        ax[1].annotate(i, (r["AUC rule"], r["AUC model"]), fontsize=7, xytext=(3, 3 - 10 * near), textcoords="offset points")
ax[1].set_xlabel("AUC of the best rule inside the airport"); ax[1].set_ylabel("AUC of the model inside the airport"); ax[1].set_title("Ranking quality inside each airport")
wins = int((at["AUC model"] > at["AUC rule"]).sum()); worst_b = at["bias model (pts)"].abs().idxmax()
rep.fig(fig, "airport_error", f"The model's average bias across the 25 busiest airports is {at['bias model (pts)'].mean():+.1f} points; the largest miss is {worst_b} at {at.loc[worst_b,'bias model (pts)']:+.1f} points. Inside the airport the model ranks flights better than the rule at {wins} of {len(at)} airports. Hubs average an AUC of {at[at.hub]['AUC model'].mean():.3f} against {at[~at.hub]['AUC model'].mean():.3f} for the others.", "21. Airport error table")
rep.result("EXAM airports where model AUC beats rule AUC", f"{wins} of {len(at)}"); rep.result("EXAM average model bias across top-25 airports (points)", round(float(at["bias model (pts)"].mean()), 2))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); a2 = at.sort_values("coverage %")
ax[0].barh(a2.index, a2["coverage %"], color=[RED if h else BLUE for h in a2.hub]); ax[0].axvline(80, color=RED, ls="--"); ax[0].set_xlabel("coverage of the 80% range (%)"); ax[0].set_title("Range coverage by airport")
ax[1].scatter(at["MAE median (min)"], at["actual late %"], c=[RED if h else BLUE for h in at.hub], s=30); ax[1].set_xlabel("average miss of the median prediction (minutes)"); ax[1].set_ylabel("actual late rate at the airport (%)"); ax[1].set_title("Miss of the median against how late the airport runs")
rho = stats.spearmanr(at["MAE median (min)"], at["actual late %"])[0]
rep.fig(fig, "airport_coverage_mae", f"Range coverage across the 25 airports runs from {a2['coverage %'].min():.0f}% ({a2.index[0]}) to {a2['coverage %'].max():.0f}% ({a2.index[-1]}). The airport's average miss of the median runs from {at['MAE median (min)'].min():.1f} to {at['MAE median (min)'].max():.1f} minutes; rank correlation between that miss and the airport's late rate is {rho:+.2f}.", "21. Airport error table")

# %% [markdown]
# ## 4. The simple rule table, shown and tested by airline
# The baseline to beat is the lookup of average late rate by airline and hour. Here is how it did on the exam, airline by airline, against the model.

# %%
ar = ev.groupby("AIRLINE", observed=True).apply(lambda g: pd.Series({"n": len(g), "actual": 100 * np.average(g.y15, weights=g.w), "model": wauc(g.y15, g.pm, g.w) if g.y15.nunique() > 1 else np.nan, "rule": wauc(g.y15, g.pr, g.w) if g.y15.nunique() > 1 else np.nan}))
ar = ar[ar.n > (30 if not SMOKE else 5)].sort_values("actual")
rt_tab, g0 = rule_fit(dv.assign(hour=dv.hour), ["airline", "hour"]); rule_matrix = pd.Series(rt_tab.values, index=pd.MultiIndex.from_tuples(rt_tab.index, names=['airline', 'hour'])).unstack()
rule_matrix.round(3).to_csv(rep.dir / "rule_table_airline_hour.csv")
fig, ax = plt.subplots(figsize=(11, 4.8)); x = np.arange(len(ar)); ax.bar(x - .2, ar.rule, .4, color=GREY, label="rule table"); ax.bar(x + .2, ar.model, .4, color=BLUE, label="model"); ax.set_xticks(x); ax.set_xticklabels([AL.get(a, a) for a in ar.index], rotation=35, ha="right", fontsize=8)
ax.set_ylim(.5, max(ar.model.max(), ar.rule.max()) + .04); ax.set_ylabel("exam AUC inside the airline"); ax.legend(); ax.set_title("Model against rule table, airline by airline (left = least late)")
rep.fig(fig, "airline_exam", f"The model beats the rule table inside {int((ar.model > ar.rule).sum())} of {len(ar)} airlines; the largest gain is {(ar.model-ar.rule).max():+.3f} ({AL.get((ar.model-ar.rule).idxmax(), (ar.model-ar.rule).idxmax())}) and the smallest {(ar.model-ar.rule).min():+.3f} ({AL.get((ar.model-ar.rule).idxmin(), (ar.model-ar.rule).idxmin())}). The full airline-by-hour table is saved as reports/rule_table_airline_hour.csv.", "22. Rule table")

# %% [markdown]
# ## 5. Cancellations on the exam
# Same rare-event scoreboard as part 2, now forward in time: fit on January to October, score November and December. **The exam months hold few storms**, so there are few cancellations to find; the question is whether the model still ranks them well.

# %%
dc_tr = take(dev_all, FINAL_CAP); mc = clf(**BEST).fit(dc_tr[FEATS], dc_tr.canc)
pc_ = mc.predict_proba(ex_all[FEATS])[:, 1]; yc_, wc_ = ex_all.canc.to_numpy(), ex_all.w.to_numpy()
o_t, g0c = rule_fit(dev_all, ["origin"], target="canc")
cr = {"boosting model": pc_, "cancelled share of today's earlier flights": ex_all.origin_cancel_today.fillna(0).to_numpy() + 1e-6 * rule_apply(ex_all, o_t, g0c, ["origin"]),
      "departure airport rate": rule_apply(ex_all, o_t, g0c, ["origin"]), "overall rate": np.full(len(ex_all), g0c)}
cs_ = pd.DataFrame({n: {"AUC": wauc(yc_, p_, wc_), "PR-AUC": score(yc_, p_, wc_)["ap"], "caught in riskiest 1% (%)": 100 * recall_at_top(yc_, p_, .01), "caught in riskiest 5% (%)": 100 * recall_at_top(yc_, p_, .05)} for n, p_ in cr.items()}).T
base_c = float(np.average(yc_, weights=wc_)); tsr = cs_.loc["cancelled share of today's earlier flights"]; cs_.round(4)

# %%
ex_r = ex_all.reset_index(drop=True)
def fc(i): return [recall_at_top(yc_[i], pc_[i], .01), recall_at_top(yc_[i], cr["cancelled share of today's earlier flights"][i], .01)]
with stage("bootstrap c", 1800): bc = day_bootstrap(ex_r, fc, B=B)
cl_, ch_ = np.percentile(bc, [2.5, 97.5], axis=0)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); cs2 = cs_.sort_values("PR-AUC"); ax[0].barh(cs2.index, cs2["PR-AUC"], color=[BLUE if "boosting" in i else GREY for i in cs2.index]); ax[0].axvline(base_c, color=RED, ls="--"); ax[0].set_xlabel("PR-AUC on exam (dashed: cancellation rate)"); ax[0].set_title("Ranking cancellations")
ax[1].errorbar([0, 1], [cs_.loc["boosting model", "caught in riskiest 1% (%)"], cs_.loc["cancelled share of today's earlier flights", "caught in riskiest 1% (%)"]], yerr=[[cs_.loc["boosting model", "caught in riskiest 1% (%)"] - 100 * cl_[0], cs_.loc["cancelled share of today's earlier flights", "caught in riskiest 1% (%)"] - 100 * cl_[1]], [100 * ch_[0] - cs_.loc["boosting model", "caught in riskiest 1% (%)"], 100 * ch_[1] - cs_.loc["cancelled share of today's earlier flights", "caught in riskiest 1% (%)"]]], fmt="o", color="k", capsize=6)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(["boosting", "today's-share rule"]); ax[1].set_xlim(-.5, 1.5); ax[1].set_ylabel("% of cancellations in the riskiest 1% of flights"); ax[1].set_title("What the team catches (95% range, day bootstrap)")
rep.fig(fig, "exam_cancel", f"On the exam {100*base_c:.2f}% of flights were cancelled. The boosting model has PR-AUC {cs_.loc['boosting model','PR-AUC']:.3f} (airport rate {cs_.loc['departure airport rate','PR-AUC']:.3f}, today's-share rule {tsr['PR-AUC']:.3f}). Watching its riskiest 1% of flights catches {cs_.loc['boosting model','caught in riskiest 1% (%)']:.0f}% of cancellations (95% range {100*cl_[0]:.0f}% to {100*ch_[0]:.0f}%); the today's-share rule catches {tsr['caught in riskiest 1% (%)']:.0f}% ({100*cl_[1]:.0f}% to {100*ch_[1]:.0f}%).", "23. Exam: cancellations")
rep.result("EXAM cancellation rate %", round(100 * base_c, 3)); rep.result("EXAM cancellation PR-AUC model", round(float(cs_.loc["boosting model", "PR-AUC"]), 4)); rep.result("EXAM cancellations caught in riskiest 1% (model) %", round(float(cs_.loc["boosting model", "caught in riskiest 1% (%)"]), 1))

# %%
cd_ = ex_all.assign(p=pc_).groupby("doy").apply(lambda g: pd.Series({"actual": 100 * np.average(g.canc, weights=g.w), "model": 100 * np.average(g.p, weights=g.w)}))
dts = pd.Timestamp("2015-01-01") + pd.to_timedelta(cd_.index, unit="D")
fig, ax = plt.subplots(figsize=(12, 3.7)); ax.bar(dts, cd_.actual, color=GREY, label="actual", width=1); ax.plot(dts, cd_.model, color=BLUE, label="model's average predicted risk"); ax.set_ylabel("% of flights cancelled"); ax.legend(); ax.set_title("Cancellations per day in November and December")
rc = float(np.corrcoef(cd_.actual, cd_.model)[0, 1]); topd = cd_.actual.idxmax()
rep.fig(fig, "exam_cancel_daily", f"The worst exam day is {pd.Timestamp('2015-01-01') + pd.Timedelta(days=int(topd)):%d %b} with {cd_.actual.max():.1f}% cancelled; the model's average predicted risk that day is {cd_.model[topd]:.2f}%. The correlation of daily actual and predicted cancellation rates is {rc:.2f}.", "23. Exam: cancellations")

# %% [markdown]
# ## 6. Interpretation with two methods
# I ask the classifier what it relies on in two independent ways and see whether they agree. (1) **Permutation importance** on exam rows. (2) **SHAP** on 2,000 exam rows (LightGBM computes exact tree SHAP values itself).

# %%
rng = np.random.default_rng(SEED); samp = ev.sample(min(len(ev), 4000 if SMOKE else 30000), random_state=SEED); Xs = samp[FEATS].copy(); ys, ws = samp.y15.to_numpy(), samp.w.to_numpy()
base_auc = wauc(ys, model.predict_proba(Xs)[:, 1], ws)
perm = {}
for f in FEATS:
    d = []
    for r in range(2 if SMOKE else 3):
        Z = Xs.copy(); Z[f] = Xs[f].sample(frac=1, random_state=SEED + r).to_numpy() if f not in CATS else Xs[f].sample(frac=1, random_state=SEED + r).values
        d.append(base_auc - wauc(ys, model.predict_proba(Z)[:, 1], ws))
    perm[f] = np.mean(d)
perm = pd.Series(perm).sort_values()
gperm = {}
for g, fs in GROUPS.items():
    Z = Xs.copy(); idx_ = rng.permutation(len(Z)); Z[fs] = Xs[fs].iloc[idx_].set_axis(Z.index)
    gperm[g] = base_auc - wauc(ys, model.predict_proba(Z)[:, 1], ws)
gcol = {f: c for c, fs in zip([BLUE, ORANGE, RED], GROUPS.values()) for f in fs}
fig, ax = plt.subplots(1, 2, figsize=(13, 5.6), gridspec_kw={"width_ratios": [2, 1]}); ax[0].barh(perm.index, perm.values, color=[gcol[f] for f in perm.index]); ax[0].set_xlabel("AUC lost when the column is shuffled (blue schedule, orange airport state, red chain)"); ax[0].set_title("Permutation importance by column")
gp = pd.Series(gperm).sort_values(); ax[1].barh(gp.index, gp.values, color=BLUE); ax[1].set_xlabel("AUC lost when the whole group is shuffled together"); ax[1].set_title("By group")
rep.fig(fig, "perm_importance", f"Shuffling {perm.index[-1]} costs the most AUC ({perm.iloc[-1]:.4f}), then {perm.index[-2]} ({perm.iloc[-2]:.4f}) and {perm.index[-3]} ({perm.iloc[-3]:.4f}). By group: " + ", ".join(f"{k} {v:.4f}" for k, v in gperm.items()) + f". The unshuffled exam-sample AUC is {base_auc:.4f}.", "24. Interpretation")
rep.result("top permutation feature", perm.index[-1])

# %%
import shap
Xk = Xs.sample(min(len(Xs), 2000), random_state=SEED)
contrib = model.booster_.predict(Xk, pred_contrib=True); sv = contrib[:, :-1]
Xn = Xk.copy()
for c in CATS: Xn[c] = Xn[c].cat.codes
plt.figure(figsize=(9, 6)); shap.summary_plot(sv, Xn, show=False, max_display=15); fig = plt.gcf(); fig.suptitle("SHAP summary: each dot is a flight (red = high feature value)", y=1.0, fontsize=10)
msh = pd.Series(np.abs(sv).mean(axis=0), index=FEATS).sort_values(ascending=False)
rep.fig(fig, "shap_summary", f"Mean absolute SHAP push (in log-odds): {', '.join(f'{k} {v:.3f}' for k, v in msh.head(4).items())}. Features with the widest horizontal spread move predictions most; dots to the right raise the predicted chance of being late.", "24. Interpretation")

# %%
mp_ = msh.sort_values()
common = perm.index.intersection(msh.index); rho_ps = stats.spearmanr(perm[common], msh[common])[0]
fig, ax = plt.subplots(1, 2, figsize=(15, 7.5), layout="constrained", width_ratios=[1, 1.4]); ax[0].barh(mp_.index, mp_.values, color=[gcol[f] for f in mp_.index]); ax[0].set_xlabel("mean |SHAP| (log-odds)"); ax[0].set_title("SHAP importance")
rk = pd.DataFrame({"permutation": perm.rank(ascending=False), "SHAP": msh.rank(ascending=False)}).loc[common]; ax[1].scatter(rk.permutation, rk.SHAP, c=[gcol[f] for f in rk.index], s=35); ax[1].plot([1, len(rk)], [1, len(rk)], "k:", lw=.8)
for (px, sy), grp in rk.groupby(["permutation", "SHAP"]):      # features that tie on both ranks share one label so the names do not print over each other
    ax[1].annotate(", ".join(grp.index), (px, sy), fontsize=6.5, xytext=(3, 3), textcoords="offset points")      # every dot carries its name
ax[1].set_xlabel("rank by permutation importance (1 = most important)"); ax[1].set_ylabel("rank by SHAP importance"); ax[1].set_title("Do the two methods agree?")
top5 = set(perm.index[-5:]) & set(msh.index[:5])
month_note = (f" Month is the clearest example: rank {int(rk.loc['month','SHAP'])} by SHAP and {int(rk.loc['month','permutation'])} by shuffling. The model trained on January to October, so every exam row (November or December) lands on the same side of every month split and shuffling one against the other changes nothing.") if ('month' in rk.index and rk.loc['month','permutation'] - rk.loc['month','SHAP'] >= 8) else ""
rep.fig(fig, "perm_vs_shap", f"The two rankings have rank correlation {rho_ps:.2f}. {len(top5)} of the top 5 features agree between the methods ({', '.join(sorted(top5)) if top5 else 'none'}). {'The methods broadly agree.' if rho_ps > 0.7 else 'The methods disagree on part of the ranking, which usually happens when features overlap: shuffling one leaves a close cousin to take over, while SHAP shares the credit.'}{month_note}", "24. Interpretation")
rep.result("rank correlation permutation vs SHAP", round(float(rho_ps), 3)); rep.result("top-5 overlap permutation vs SHAP", len(top5))

# %%
top4 = [f for f in msh.index if f not in CATS and f != 'month'][:4]      # month only takes the values 11 and 12 on the exam, so its dependence plot is two columns
fig, ax = plt.subplots(1, 4, figsize=(16, 3.7))
for a, f in zip(ax, top4):
    xv = Xn[f]; a.scatter(xv, sv[:, FEATS.index(f)], s=5, alpha=.35, color=BLUE); a.axhline(0, color="k", lw=.6); a.set_xlabel(f); a.set_ylabel("SHAP (log-odds)")
rep.fig(fig, "shap_dependence", f"SHAP dependence for the four strongest numeric features ({', '.join(top4)}): each dot is one flight, height above zero means the feature pushes the chance of lateness up. The vertical spread at one x value shows other features modifying the effect.", "24. Interpretation")

# %%
def ice(f, grid, rows):
    out = np.zeros((len(rows), len(grid)))
    for j, g in enumerate(grid):
        Z = rows.copy(); Z[f] = g; out[:, j] = model.predict_proba(Z)[:, 1]
    return out
prow = Xs.sample(min(len(Xs), 600 if SMOKE else 1500), random_state=SEED)
specs = {"sched_hour": np.linspace(5, 23, 19), "prev_dep_delay": np.array([-10, 0, 10, 20, 30, 45, 60, 90, 120]), "slack": np.array([30, 45, 60, 90, 120, 180, 300]), "origin_delay_2h": np.array([-5, 0, 5, 10, 20, 30, 45, 60]), "distance": np.array([200, 400, 700, 1000, 1500, 2000, 2600]), "days_to_holiday": np.array([0, 1, 2, 3, 5, 7, 14, 30])}
fig, axs = plt.subplots(2, 3, figsize=(14, 6.8), constrained_layout=True); pdps = {}
for a, (f, grid) in zip(axs.ravel(), specs.items()):
    ic = ice(f, grid, prow); pdps[f] = ic.mean(axis=0)
    for line in ic[:40]: a.plot(grid, 100 * line, color=GREY, lw=.5, alpha=.5)
    a.plot(grid, 100 * ic.mean(axis=0), color=BLUE, lw=2.5); a.set_xlabel(f); a.set_ylabel("predicted % late"); a.set_title(f, fontsize=10)
fig.suptitle("Blue line: average over flights. Grey lines: 40 single flights.", fontsize=10)
rng_ = {f: 100 * (v.max() - v.min()) for f, v in pdps.items()}
rep.fig(fig, "pdp_ice", "Average response of the predicted late chance to each feature (blue), with 40 individual flights (grey). Total swing of the average line: " + ", ".join(f"{f} {r:.1f} points" for f, r in rng_.items()) + f". The hour curve peaks at {specs['sched_hour'][pdps['sched_hour'].argmax()]:.0f}:00.", "24. Interpretation")

# %%
hg = np.array([6, 9, 12, 15, 18, 21]); dg = np.array([0, 10, 20, 40, 80]); Z0 = prow.sample(min(len(prow), 500), random_state=1)
hm = np.zeros((len(dg), len(hg)))
for i, d in enumerate(dg):
    for j, h in enumerate(hg):
        Z = Z0.copy(); Z["origin_delay_2h"] = d; Z["sched_hour"] = h; hm[i, j] = model.predict_proba(Z)[:, 1].mean()
fig, ax = plt.subplots(figsize=(7.5, 3.8)); sns.heatmap(100 * hm, annot=True, fmt=".0f", cmap="rocket_r", xticklabels=hg, yticklabels=dg, ax=ax, cbar_kws={"label": "predicted % late"}); ax.set_xlabel("scheduled hour"); ax.set_ylabel("average departure delay seen at the airport\nin the last two hours (minutes)"); ax.set_title("Two-way partial dependence")
rep.fig(fig, "pdp_2d", f"At 06:00 with a calm airport (0 minutes) the predicted late chance is {100*hm[0,0]:.0f}%; at 21:00 with 80 minutes of delay at the airport it is {100*hm[-1,-1]:.0f}%. Raising the airport delay from 0 to 80 minutes changes the predicted chance by {100*(hm[-1]-hm[0]).mean():+.1f} points on average across the hours shown. The row average is highest at {dg[hm.mean(axis=1).argmax()]} minutes ({100*hm.mean(axis=1).max():.1f}%) and {100*hm[0].mean():.1f}% at 0 minutes, so the effect is {'a bump that rises and then falls' if hm.mean(axis=1).argmax() not in (0, len(dg)-1) else 'steady in one direction'}.", "24. Interpretation")

# %% [markdown]
# ## 7. What this means, and what it does not
# * **Does it beat the baseline?** See the exam AUC figure for the gain and its 95% range. Whether the gain is worth an operations team's effort depends on the share of late flights found when a given share is flagged (gain curve figure).
# * **What it relies on:** the permutation and SHAP figures name the same leading features if the rank correlation is high; the feature-group ladder in part 2 shows what each group added.
# * **Limits**
#   1. **One lead time.** Everything is built for 2 hours before departure. At 4 hours fewer aircraft chains are visible; at 1 hour more are. I did not measure that.
#   2. **One year.** 2015 only. The exam holds Thanksgiving and Christmas, and one set of storms in the training months.
#   3. **Weather is only seen through its footprint** (delays and cancellations already at the airport). No forecast data were used, so a storm that has not yet disrupted anything is a surprise.
#   4. **Sampling noise at small airports.** Non-hub rows carry weight 20, so their per-airport numbers rest on few sample rows.
#   5. **Cancellation timing is an assumption.** Cancellations of flights scheduled before T-2h are treated as known at T-2h.
#   6. **Calibration drifts** between training and exam months (calibration figure).
#
# All numbers in this notebook come from the full Kaggle run and are in `reports/results.json`.

# %%
rep.result("exam rows", int(len(ex_all))); print("figures:", rep.count())
