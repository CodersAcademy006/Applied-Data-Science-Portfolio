# %% [markdown]
# # Jena weather, part 6: saying how sure the forecast is, rain, and what the model uses
#
# Notebook 05 scored point forecasts. A forecast that also says "I am not sure today" is more useful, so this notebook (still on the sealed year, same frozen settings) adds three things:
# 1. **Prediction intervals**: a low and a high number around the forecast that should hold the truth 80% of the time. I get them from trees trained to predict the 10th and 90th percentile of the gap to the damped rule ("quantile" trees). The rival is a fixed-width interval built from the gaps seen in training years, separately for each season.
# 2. **An "I do not know" option**: drop the forecasts with the widest intervals and see whether the remaining ones are really more accurate.
# 3. **Rain**: a yes or no forecast for "at least 0.1 mm of rain in some hour of the next 6 hours", scored with the Brier score (the average squared gap between the predicted chance and what happened, 0 or 1; smaller is better).
# Then two ways of looking inside the temperature model: shuffling groups of features, and SHAP (each feature's push on each forecast, estimated from the trees).
#
# ## Guesses, written before running
# * **Y1** The quantile trees' 10% to 90% interval for temperature at 24 hours covers between 75% and 85% of exam hours.
# * **Y2** The trees' intervals are narrower on average than the seasonal fixed-width rival interval.
# * **Y3** Keeping only the 80% of forecasts with the narrowest interval cuts the 24-hour temperature miss by at least 10% compared with keeping all.
# * **Y4** The rain-in-6-hours trees have a Brier skill of at least 0.15 over the calendar frequency (the chance of rain for that month and hour).
# * **Y5** Rain probabilities are well calibrated: in every probability bin holding at least 100 hours the gap between predicted and observed is under 8 points.
# * **Y6** Shuffling groups and SHAP agree on the most important feature group for temperature at 24 hours.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report, stage
import jw
from notes import verdict
sns.set_palette("deep")
plt.rcParams["figure.constrained_layout.use"] = True          # keeps titles and axis labels of neighbouring panels apart
rep = Report(jw.OUT_DIR)
H = jw.load(); B = jw.base_features(H)
END = H.index[-1] + pd.Timedelta(hours=1)
S = jw.Setup(H, B, jw.SEALED_START, END); SMOKE = jw.SMOKE
NTR = 12000 if SMOKE else 20000

# %% [markdown]
# ## 1. Intervals and the "I do not know" option

# %%
def quant_cell(var, h, qs=(.1, .9)):
    c = S.cell(var, h); rng = np.random.default_rng(0); tr = np.flatnonzero(c["train"])
    if len(tr) > NTR: tr = np.sort(rng.choice(tr, NTR, replace=False))
    te = np.flatnonzero(c["test"]); resid = c["y"] - c["rules"]["damped"]; X = c["X"]
    out = pd.DataFrame({"y": c["y"][te], "damped": c["rules"]["damped"][te]}, index=S.H.index[te]); out["season"] = [jw.SEASON_OF[m] for m in out.index.month]
    pt, _ = jw.fit_predict("lgbm", X.iloc[tr], resid[tr], X.iloc[te]); out["point"] = out["damped"] + pt
    for q in qs:
        pq, _ = jw.fit_predict("lgbm", X.iloc[tr], resid[tr], X.iloc[te], params=dict(objective="quantile", alpha=q)); out[f"q{int(q*100)}"] = out["damped"] + pq
    # fixed-width rival: seasonal quantiles of the training gaps
    seas = np.array([jw.SEASON_OF[m] for m in S.H.index.month]); lo_, hi_ = {}, {}
    for s in jw.SEASONS:
        r = resid[tr][seas[tr] == s]; lo_[s], hi_[s] = np.quantile(r, qs[0]), np.quantile(r, qs[1])
    out["r10"] = out["damped"] + out["season"].map(lo_); out["r90"] = out["damped"] + out["season"].map(hi_)
    out["q10"], out["q90"] = np.minimum(out["q10"], out["q90"]), np.maximum(out["q10"], out["q90"])      # fix rare crossings
    return out
with stage("quantile fits", 120):
    QT = quant_cell("T", 24); QW = quant_cell("wv", 6)
def cover(d, a, b): return ((d.y >= d[a]) & (d.y <= d[b]))
cov_t = cover(QT, "q10", "q90"); cov_r = cover(QT, "r10", "r90")
wt, wr = float((QT.q90 - QT.q10).mean()), float((QT.r90 - QT.r10).mean())
fig, ax = plt.subplots(figsize=(8, 3.9)); cs = pd.DataFrame({"quantile trees": cov_t.groupby(QT.season).mean(), "fixed-width rival": cov_r.groupby(QT.season).mean()}).loc[jw.SEASONS] * 100
cs.plot.bar(ax=ax, color=["#54a24b", "#9d9d9d"]); ax.axhline(80, color="k", ls="--", lw=1); ax.set_ylabel("exam hours inside the interval (%)"); ax.tick_params(axis="x", rotation=0); ax.set_title("Does the 80% interval hold 80%?"); ax.set_ylim(0, 100)
rep.fig(fig, "interval_coverage", f"Temperature at 24 hours, exam year: the trees' interval holds {100*cov_t.mean():.1f}% of hours (target 80%) with an average width of {wt:.1f} C; the fixed-width rival holds {100*cov_r.mean():.1f}% with width {wr:.1f} C. By season the trees hold " + ", ".join(f"{s} {cs.loc[s,'quantile trees']:.0f}%" for s in jw.SEASONS) + ".", "1. Intervals")
rep.result("EXAM interval coverage T 24 h, trees (%)", round(100 * float(cov_t.mean()), 2)); rep.result("EXAM interval width T 24 h, trees (C)", round(wt, 2)); rep.result("EXAM interval width T 24 h, rival (C)", round(wr, 2))

# %%
worst = (QT.y - QT.point).abs().groupby(QT.index.normalize()).mean().idxmax(); w = QT.loc[worst - pd.Timedelta(days=4): worst + pd.Timedelta(days=5)]
fig, ax = plt.subplots(figsize=(11, 3.8)); ax.fill_between(w.index, w.q10, w.q90, color="#54a24b", alpha=.25, label="80% interval"); ax.plot(w.index, w.point, color="#54a24b", label="forecast made 24 h before"); ax.plot(w.index, w.y, color="k", lw=1.2, label="what happened")
ax.legend(fontsize=8); ax.set_ylabel("temperature (C)"); ax.set_title(f"Ten days around the worst day ({worst:%d %b %Y})"); ax.tick_params(axis="x", rotation=30)
inside = float(((w.y >= w.q10) & (w.y <= w.q90)).mean() * 100)
rep.fig(fig, "interval_example", f"In this 10-day window the interval holds {inside:.0f}% of hours; its width goes from {(w.q90-w.q10).min():.1f} C to {(w.q90-w.q10).max():.1f} C. The worst day of the year for the point forecast is {worst:%d %b %Y}.", "1. Intervals")

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.9)); gains = {}
for ax, (nm, Q, u) in zip(axs, [("temperature, 24 h", QT, "C"), ("wind speed, 6 h", QW, "m/s")]):
    wd = (Q.q90 - Q.q10).values; order = np.argsort(wd); err = np.abs(Q.y - Q.point).values[order]; fr = np.arange(1, len(err) + 1) / len(err); cm = np.cumsum(err) / np.arange(1, len(err) + 1)
    ax.plot(fr * 100, cm, color="#54a24b", label="drop widest intervals first"); ax.axhline(err.mean(), color="grey", ls="--", label="keep everything"); ax.set_xlabel("share of forecasts kept (%)"); ax.set_ylabel(f"average miss ({u})"); ax.set_title(nm); ax.legend(fontsize=8)
    gains[nm] = 100 * (1 - cm[int(.8 * len(cm)) - 1] / err.mean())
rep.fig(fig, "abstain_curve", f"Keeping only the 80% of forecasts with the narrowest intervals cuts the average miss by {gains['temperature, 24 h']:.1f}% for temperature at 24 hours and {gains['wind speed, 6 h']:.1f}% for wind speed at 6 hours. If the interval width carried no information the curve would be flat.", "1. Intervals")
rep.result("EXAM abstain 20% widest, T 24 h miss cut (%)", round(float(gains["temperature, 24 h"]), 2))

# %% [markdown]
# ## 2. Rain in the next 6 hours
# Target: at least one hour in the next 6 with 0.1 mm or more on the gauge. Inputs are the usual features plus rain in the last 3 and 24 hours. Rivals: the calendar frequency for that month and hour of day, and "it rains now" (the chance of more rain in 6 hours when the last hour was wet, from training years).

# %%
rn = (H["rain"] >= 0.1).astype(float).where(H["rain"].notna())
fut = pd.concat([rn.shift(-k) for k in range(1, 7)], axis=1); yr = fut.max(axis=1).where(fut.notna().all(axis=1))
X = S.B.copy(); X["rain_3h"] = H["rain"].rolling(3, min_periods=3).sum(); X["rain_24h"] = H["rain"].rolling(24, min_periods=20).sum()
for v in jw.VARS: X["a_" + v] = H[v].values - S.CL[v].values
ok = X.notna().all(axis=1).values & yr.notna().values
tr = np.flatnonzero(ok & S.train_ok); te = np.flatnonzero(ok & S.test_ok); rng = np.random.default_rng(0)
if len(tr) > 2 * NTR: tr = np.sort(rng.choice(tr, 2 * NTR, replace=False))
import lightgbm as lgb
clf = lgb.LGBMClassifier(**dict(jw.LGB, n_estimators=150)).fit(X.iloc[tr], yr.values[tr])
p_t = clf.predict_proba(X.iloc[te])[:, 1]; y_t = yr.values[te]
tr_all = np.flatnonzero(ok & S.train_ok); idx = H.index
cal = pd.DataFrame({"m": idx.month[tr_all], "h": idx.hour[tr_all], "y": yr.values[tr_all]}).groupby(["m", "h"]).y.mean()
p_cal = np.array([cal.get((m, h), yr.values[tr_all].mean()) for m, h in zip(idx.month[te], idx.hour[te])])
wet_now = (rn.values > 0); pw = {True: float(yr.values[tr_all][wet_now[tr_all]].mean()), False: float(yr.values[tr_all][~wet_now[tr_all]].mean())}
p_per = np.array([pw[bool(x)] for x in wet_now[te]])
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
br = lambda p: float(np.mean((p - y_t) ** 2)); bs = {"trees": br(p_t), "calendar frequency": br(p_cal), "it rains now": br(p_per)}
bss = {k: 1 - v / bs["calendar frequency"] for k, v in bs.items()}
auc, ap = float(roc_auc_score(y_t, p_t)), float(average_precision_score(y_t, p_t))
rep.result("EXAM rain base rate (%)", round(100 * float(y_t.mean()), 2)); rep.result("EXAM rain Brier skill over calendar", round(float(bss["trees"]), 3)); rep.result("EXAM rain AUC", round(auc, 3)); rep.result("EXAM rain average precision", round(ap, 3))
bins = np.linspace(0, 1, 11); b = np.clip(np.digitize(p_t, bins) - 1, 0, 9)
rel = pd.DataFrame({"pred": [p_t[b == i].mean() if (b == i).any() else np.nan for i in range(10)], "obs": [y_t[b == i].mean() if (b == i).any() else np.nan for i in range(10)], "n": [(b == i).sum() for i in range(10)]})
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4), gridspec_kw={"width_ratios": [1.3, 1]}); axs[0].plot([0, 1], [0, 1], "k--", lw=1); axs[0].plot(rel.pred, rel.obs, marker="o", color="#4c78a8"); axs[0].set_xlabel("predicted chance of rain in the next 6 h"); axs[0].set_ylabel("share of those hours that were followed by rain"); axs[0].set_title("Reliability")
axs[1].bar(range(10), rel.n, color="#9ecae1"); axs[1].set_xticks(range(10)); axs[1].set_xticklabels([f"{i/10:.1f}" for i in range(10)], fontsize=7); axs[1].set_xlabel("predicted chance (bin start)"); axs[1].set_ylabel("hours"); axs[1].set_yscale("log")
big = rel[rel.n >= 100]; gapmax = float((big.pred - big.obs).abs().max())
rep.fig(fig, "rain_reliability", f"Rain follows within 6 hours in {100*y_t.mean():.1f}% of exam hours. Trees: Brier {bs['trees']:.3f}, AUC {auc:.3f}, average precision {ap:.3f}. In bins with at least 100 hours the largest gap between predicted and observed is {100*gapmax:.1f} points.", "2. Rain")

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for nm, p, col in [("trees", p_t, "#54a24b"), ("calendar frequency", p_cal, "#f58518"), ("it rains now", p_per, "#9d9d9d")]:
    pr, rc, _ = precision_recall_curve(y_t, p); ax.plot(rc, pr, label=f"{nm} (AP {average_precision_score(y_t, p):.2f})", color=col)
ax.axhline(y_t.mean(), color="k", ls=":", lw=1); ax.set_xlabel("recall (share of rainy periods caught)"); ax.set_ylabel("precision (share of alarms that were right)"); ax.legend(fontsize=8); ax.set_title("Rain alarm, exam year")
thr = np.quantile(p_t, 1 - y_t.mean()); hit = float(((p_t >= thr) & (y_t == 1)).sum() / (y_t == 1).sum()); prec = float(((p_t >= thr) & (y_t == 1)).sum() / (p_t >= thr).sum())
rep.fig(fig, "rain_precision_recall", f"If the alarm fires on as many hours as it actually rains ({100*y_t.mean():.1f}%), the trees catch {100*hit:.0f}% of the rainy periods with {100*prec:.0f}% of alarms right; a random alarm would be right {100*y_t.mean():.0f}% of the time.", "2. Rain")
rep.result("EXAM rain alarm precision at matched rate (%)", round(100 * prec, 1)); rep.result("EXAM rain alarm recall at matched rate (%)", round(100 * hit, 1))

# %%
seas = np.array([jw.SEASON_OF[m] for m in idx.month[te]])
bsea = pd.DataFrame({s: {"trees": float(np.mean((p_t[seas == s] - y_t[seas == s]) ** 2)), "calendar frequency": float(np.mean((p_cal[seas == s] - y_t[seas == s]) ** 2)), "it rains now": float(np.mean((p_per[seas == s] - y_t[seas == s]) ** 2))} for s in jw.SEASONS}).T
fig, ax = plt.subplots(figsize=(7.4, 3.8)); bsea.plot.bar(ax=ax, color=["#54a24b", "#f58518", "#9d9d9d"]); ax.set_ylabel("Brier score (smaller is better)"); ax.tick_params(axis="x", rotation=0); ax.set_title("Rain forecast quality by season")
sk_s = 1 - bsea["trees"] / bsea["calendar frequency"]
rep.fig(fig, "rain_by_season", f"Brier skill of the trees over the calendar frequency by season: " + ", ".join(f"{s} {sk_s[s]:.2f}" for s in jw.SEASONS) + f". Whole-year Brier score {bs['trees']:.3f} (trees), {bs['calendar frequency']:.3f} (calendar), {bs['it rains now']:.3f} (it rains now).", "2. Rain")

# %% [markdown]
# ## 3. What the temperature model uses (two methods)

# %%
import shap
o, models, c, tr_idx, te_idx = jw.run_cell(S, "T", 24, kinds=("lgbm",), keep_models=True, n_train=NTR)
m = models["lgbm"]; Xte = c["X"].iloc[te_idx]; y = c["y"][te_idx]; base = c["rules"]["damped"][te_idx]
sub = np.sort(np.random.default_rng(0).choice(len(Xte), 2000, replace=False)); Xs = Xte.iloc[sub]
sv = shap.TreeExplainer(m).shap_values(Xs)
with plt.rc_context({"figure.constrained_layout.use": False}):          # shap calls tight_layout itself
    plt.figure(figsize=(8, 5.5)); shap.summary_plot(sv, Xs, max_display=12, show=False, plot_size=None); fig = plt.gcf(); plt.xlabel("push on the forecast gap to the damped rule (C)")
imp = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False)
rep.fig(fig, "shap_summary", f"Biggest average push on the 24-hour temperature forecast (2,000 exam hours): {imp.index[0]} ({imp.iloc[0]:.2f} C), {imp.index[1]} ({imp.iloc[1]:.2f}) and {imp.index[2]} ({imp.iloc[2]:.2f}). Each dot is one hour; colour is the feature value, position is the push.", "3. Inside the model")

# %%
def groups(v, cols):
    own = [x for x in cols if x == v or x.startswith(v + "_d") or x in (f"a_{v}", "clim_target")]
    cal = [x for x in cols if x in ("hod_s", "hod_c", "doy_s", "doy_c")]; wind = [x for x in cols if x in ("u", "v", "rain1h", "gust")]
    return {"own history": own, "other five variables": [x for x in cols if x not in own + cal + wind], "calendar": cal, "wind and rain": wind}
g = groups("T", list(Xte.columns)); rng = np.random.default_rng(1)
sk = lambda Xp: 1 - np.mean(np.abs(y - (base + m.predict(Xp)))) / np.mean(np.abs(y - base)); s0 = sk(Xte)
pm = {}
for nm, cols in g.items():
    L = []
    for r in range(3):
        Xp = Xte.copy(); Xp[cols] = Xte[cols].values[rng.permutation(len(Xp))]; L.append(s0 - sk(Xp))
    pm[nm] = float(np.mean(L))
shp = {nm: float(imp[[x for x in cols if x in imp.index]].sum()) for nm, cols in g.items()}
P = pd.DataFrame({"shuffling": pd.Series(pm) / sum(pm.values()), "SHAP": pd.Series(shp) / sum(shp.values())}) * 100
fig, ax = plt.subplots(figsize=(8, 3.8)); P.plot.bar(ax=ax, color=["#4c78a8", "#e45756"]); ax.set_ylabel("share of total importance (%)"); ax.tick_params(axis="x", rotation=0); ax.set_title("Two methods, same question")
rep.fig(fig, "importance_two_methods", f"Shuffling puts {P['shuffling'].idxmax()} first ({P['shuffling'].max():.0f}% of the total) and SHAP puts {P['SHAP'].idxmax()} first ({P['SHAP'].max():.0f}%). Total skill lost when everything is shuffled in turn: {100*sum(pm.values()):.1f} points of the {100*s0:.1f}% gain.", "3. Inside the model")
rep.result("EXAM T 24 h top group by shuffling", P["shuffling"].idxmax()); rep.result("EXAM T 24 h top group by SHAP", P["SHAP"].idxmax())

# %%
from sklearn.inspection import PartialDependenceDisplay
feats = [imp.index[0], imp.index[1]]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6)); PartialDependenceDisplay.from_estimator(m, Xs, feats, ax=ax, grid_resolution=30, line_kw={"color": "#4c78a8"})
ax[0].set_ylabel("effect on the forecast gap (C)")
pdv = {f: float(np.ptp(d["average"][0])) for f, d in zip(feats, PartialDependenceDisplay.from_estimator(m, Xs, feats, grid_resolution=30, kind="average").pd_results)}
plt.close()
rep.fig(fig, "partial_dependence", f"Partial dependence (the average forecast gap as one feature slides and the rest stay as they are): the effect of {feats[0]} spans {pdv[feats[0]]:.2f} C and of {feats[1]} spans {pdv[feats[1]]:.2f} C across their ranges.", "3. Inside the model")

# %%
S0 = jw.Setup(H, B, jw.SEALED_START, END, refresh=False)       # the plain calendar average, without the refresh
mon = pd.DataFrame({"T": (H["T"] - S0.CL["T"]), "p": (H["p"] - S0.CL["p"])}).loc[jw.SEALED_START:]; mm = mon.groupby(mon.index.to_period("M")).mean()
fig, axs = plt.subplots(1, 2, figsize=(11, 3.4)); axs[0].bar([str(i) for i in mm.index], mm["T"], color=["#e45756" if x > 0 else "#4c78a8" for x in mm["T"]]); axs[0].set_title("Temperature: month average against the calendar (C)"); axs[1].bar([str(i) for i in mm.index], mm["p"], color="#9ecae1"); axs[1].set_title("Pressure: month average against the calendar (mbar)")
for a in axs: a.tick_params(axis="x", rotation=60, labelsize=7)
rep.fig(fig, "exam_year_weather", f"The sealed year averages {mm['T'].mean():+.2f} C against the plain calendar average fitted on the years before it ({int((mm['T']>0).sum())} of {len(mm)} months warmer than that average, largest {mm['T'].max():+.1f} C). This is the warming drift from notebook 01 showing up again. The study's rules use the refreshed average, which is shifted by {S.offset['T']:+.2f} C (the last training year's average anomaly), so the damped rule starts closer to the truth.", "3. Inside the model")
rep.result("EXAM year mean T anomaly vs calendar (C)", round(float(mm["T"].mean()), 3))

# %% [markdown]
# ## 4. Verdicts

# %%
y1 = float(cov_t.mean()); verdict("Y1", .75 <= y1 <= .85, f"coverage is {100*y1:.1f}% (needed 75% to 85%).")
verdict("Y2", wt < wr, f"trees' average width {wt:.2f} C against {wr:.2f} C for the fixed-width rival.")
verdict("Y3", gains["temperature, 24 h"] >= 10, f"dropping the widest 20% cuts the miss by {gains['temperature, 24 h']:.1f}% (needed 10%).")
verdict("Y4", bss["trees"] >= .15, f"Brier skill over the calendar frequency is {bss['trees']:.3f} (needed 0.15).")
verdict("Y5", gapmax < .08, f"largest predicted-minus-observed gap in a bin with 100 or more hours is {100*gapmax:.1f} points (needed under 8).")
verdict("Y6", P["shuffling"].idxmax() == P["SHAP"].idxmax(), f"shuffling says {P['shuffling'].idxmax()}, SHAP says {P['SHAP'].idxmax()}.")
oky = {"Y1": .75 <= y1 <= .85, "Y2": wt < wr, "Y3": gains["temperature, 24 h"] >= 10, "Y4": bss["trees"] >= .15, "Y5": gapmax < .08, "Y6": P["shuffling"].idxmax() == P["SHAP"].idxmax()}
rep.result("notebook 06 guesses confirmed", f"{sum(oky.values())} of 6 ({', '.join(k for k, v in oky.items() if not v) or 'none'} rejected)")
print(oky)
