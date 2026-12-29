# %% [markdown]
# # Hospital bills, part 3: the sealed exam, and what it all means
#
# **Rules of the exam.** The exam hospitals (a random 20% of all hospitals, chosen before any plot was drawn) have played no part in any choice so far (model, settings or plots). In this notebook everything is fitted once on the development hospitals with the settings picked in notebook 2, and then scored once on the exam hospitals. If a number here looks worse than in notebook 2, I report it as it is.
#
# **Same scoring as before.** For every exam hospital a fixed 30% of its DRG cells are hidden and scored. A model may be shown **k** other DRG prices of that hospital. "k = 0" means the model only knows where the hospital is (and, for some rungs, what Medicare pays it). Skill is the gain over the DRG-average rule on the same hidden cells; ranges come from resampling whole hospitals 500 times.
#
# **Reading guide.** Sections 1 to 4: is the model any good on new hospitals, and where does it fail. Section 5: two different ways to look inside. Section 6: what the habit gap means in money terms. Section 7: the scorecard of my nine guesses from notebook 1.

# %%
import sys, pathlib, warnings, datetime
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, lightgbm as lgb
from scipy import stats
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict
from data import load_raw, prepare, split
from models import *
from pipeline import setup, fit_habit, area_keys, hospital_features, lgb_matrix, folds_of, LGB
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = rep.res
BLUE, RED, GREY, GREEN, GOLD, PURPLE = "#3b6e8f", "#c0504d", "#8c8c8c", "#5b8c5a", "#c9a227", "#7a5c99"
RANK, LAM, M_BEST = int(R.get("chosen rank", 1)), float(R.get("chosen lam", 2.0)), float(R.get("best m (3 levels)", 4))
d, dev, ex, drgs = setup()
(OUT / "reports").mkdir(exist_ok=True); (OUT / "reports" / "EXAM_OPENED.txt").write_text(f"Exam opened on {datetime.date.today()} by notebook 03 with rank {RANK}, lam {LAM}, m {M_BEST}, chosen in notebook 02.\n")
print("settings from notebook 02:", dict(rank=RANK, lam=LAM, m=M_BEST), "| dev hospitals", dev.pid.nunique(), "| exam hospitals", ex.pid.nunique(), "| exam rows", len(ex))
rep.result("exam hospitals (opened)", int(ex.pid.nunique())); rep.result("exam rows", len(ex))
fam_of = dev.drop_duplicates("drg_code").set_index("drg_code").family.reindex(drgs).values
hd = fit_habit(dev, drgs, "log_chg", RANK, LAM); mu = hd["mu"]
xp = np.sort(ex.pid.unique()); Hx = hospital_table(ex).loc[xp]
Rx = to_matrix(ex, "log_chg", drgs, xp) - mu; cells = make_cells(Rx, seed=1); T = test_frame(Rx, cells)
ncell = len(T); rep.result("hidden cells scored", int(ncell))

# %% [markdown]
# ## 1. Do the exam hospitals look like the development hospitals?
# **Why:** a random split should give similar hospitals, but I check size, DRG count and state mix before trusting any comparison.

# %%
hdev = hospital_table(dev); hx = Hx
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
axs[0].hist(np.log10(hdev.discharges), bins=30, alpha=.6, density=True, label="development", color=BLUE); axs[0].hist(np.log10(hx.discharges), bins=30, alpha=.6, density=True, label="exam", color=RED); axs[0].set_xlabel("log10 total discharges"); axs[0].legend(fontsize=7)
axs[1].hist(hdev.n_drgs, bins=25, alpha=.6, density=True, color=BLUE); axs[1].hist(hx.n_drgs, bins=25, alpha=.6, density=True, color=RED); axs[1].set_xlabel("DRGs reported")
sd_ = hdev.state.value_counts(normalize=True); sx_ = hx.state.value_counts(normalize=True).reindex(sd_.index).fillna(0)
axs[2].scatter(sd_, sx_, s=14, color=GREEN); axs[2].plot([0, sd_.max()], [0, sd_.max()], color=GREY); axs[2].set_xlabel("state share, development"); axs[2].set_ylabel("state share, exam")
ks1 = stats.ks_2samp(hdev.discharges, hx.discharges); ks2 = stats.ks_2samp(hdev.n_drgs, hx.n_drgs); rep.result("KS p-value size dev vs exam", float(ks1.pvalue)); rep.result("KS p-value DRG count dev vs exam", float(ks2.pvalue))
rep.fig(fig, "exam_vs_dev", f"Exam hospitals look like development hospitals: Kolmogorov-Smirnov p-values are {ks1.pvalue:.2f} for size and {ks2.pvalue:.2f} for DRG count (a small value would mean the two groups differ). The state shares line up on the diagonal.", "4. Exam")

# %% [markdown]
# ## 2. The ladder on the exam hospitals (k = 0)

# %%
out = {}
out["global average"] = T.assign(pred=dev.log_chg.mean() - mu[T.j.values]); out["DRG average"] = T.assign(pred=0.0)
tr = dev.assign(e=dev.log_chg - dev.drg_code.map(dict(zip(drgs, mu)))); sm = tr.groupby("state").e.mean(); rm = tr.assign(hs=tr.state + "|" + tr.hrr).groupby("hs").e.mean()
st = Hx.state.values; hs = (Hx.state + "|" + Hx.hrr).values
out["DRG + state"] = T.assign(pred=sm.reindex(st).fillna(0).values[T.h.values])
preg = pd.Series(hs).map(rm).fillna(pd.Series(st).map(sm)).fillna(0).values; out["DRG + region"] = T.assign(pred=preg[T.h.values])
Ud = hd["U"]; pri = geo_prior(Ud, area_keys(hd["H"]), area_keys(Hx), Ud.mean(0), M_BEST)
out["DRG + neighbour habit"] = reveal_eval(Rx, hd["V"], pri, LAM, 0, cells)
# hospital-level boosted trees prior
mu_p = drg_means(dev, "log_pay").reindex(drgs).values; mu_m = drg_means(dev, "log_mcare").reindex(drgs).values
f_tr = hospital_features(dev, hd["pids"], mu_p, mu_m, drgs); f_ex = hospital_features(ex, xp, mu_p, mu_m, drgs)
loo = geo_prior(Ud, area_keys(hd["H"]), area_keys(hd["H"]), Ud.mean(0), M_BEST, exclude_self=np.arange(len(hd["pids"]))); f_tr["geo"] = loo[:, 0]; f_ex["geo"] = pri[:, 0]
sc = sorted(d.state.unique()); f_tr["state_code"] = pd.Categorical(hd["H"].state.values, categories=sc).codes; f_ex["state_code"] = pd.Categorical(Hx.state.values, categories=sc).codes
gb = lgb.LGBMRegressor(n_estimators=120, learning_rate=.05, num_leaves=8, min_child_samples=20, subsample=.8, subsample_freq=1, n_jobs=1, verbose=-1, random_state=0).fit(f_tr, Ud[:, 0])
out["+ payment facts and size"] = reveal_eval(Rx, hd["V"], gb.predict(f_ex)[:, None], LAM, 0, cells)
geo_feats = ["drg_code", "state", "zip", "hrr_code"]; pay_feats = geo_feats + ["n", "log_pay", "log_mcare"]
models_ = {}
for nm, ft in [("row trees (geography)", geo_feats), ("row trees (+ what is paid)", pay_feats)]:
    P, m_ = lgb_matrix(dev, ex, drgs, xp, ft, None, mu=mu); out[nm] = T.assign(pred=P[T.h.values, T.j.values]); models_[nm] = (m_, ft)
base = score(out["DRG average"], xp); rungs = list(out)
tab = {r_: boot_skill(score(out[r_], xp), base, n=500) for r_ in rungs}; rm_ = {r_: boot_rmse(score(out[r_], xp), 500) for r_ in rungs}
for r_ in rungs: rep.result(f"EXAM skill k=0: {r_} %", 100 * tab[r_][0]); rep.result(f"EXAM skill low k=0: {r_} %", 100 * tab[r_][1]); rep.result(f"EXAM skill high k=0: {r_} %", 100 * tab[r_][2]); rep.result(f"EXAM RMSE k=0: {r_}", rm_[r_][0])
order = ["global average", "DRG average", "DRG + state", "DRG + region", "DRG + neighbour habit", "+ payment facts and size", "row trees (geography)", "row trees (+ what is paid)"]
y = np.arange(len(order)); cols = [GREY, GREY, BLUE, BLUE, GREEN, GREEN, GOLD, GOLD]
fig, ax = plt.subplots(figsize=(9, 4.6)); ax.barh(y, [100 * tab[r_][0] for r_ in order], xerr=[[100 * (tab[r_][0] - tab[r_][1]) for r_ in order], [100 * (tab[r_][2] - tab[r_][0]) for r_ in order]], color=cols, ecolor="black", capsize=2)
ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8); ax.invert_yaxis(); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("skill vs the DRG average rule on exam hospitals, % (95% range)")
bx = max(order, key=lambda r_: tab[r_][0])
rep.result("EXAM best rung at k=0", bx)
rep.fig(fig, "exam_ladder_skill", f"On {len(xp)} unseen hospitals and {ncell:,} hidden cells, the best rung with no price shown is '{bx}' at {100*tab[bx][0]:.1f}% skill (range {100*tab[bx][1]:.1f} to {100*tab[bx][2]:.1f}). DRG + state gives {100*tab['DRG + state'][0]:.1f}% and the neighbour-habit model {100*tab['DRG + neighbour habit'][0]:.1f}%.", "4. Exam")
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.barh(y, [rm_[r_][0] for r_ in order], xerr=[[rm_[r_][0] - rm_[r_][1] for r_ in order], [rm_[r_][2] - rm_[r_][0] for r_ in order]], color=cols, ecolor="black", capsize=2)
ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("RMSE of the log bill, exam (smaller is better)")
rep.fig(fig, "exam_ladder_rmse", f"As a typical miss on exam hospitals: DRG average {np.exp(rm_['DRG average'][0]):.2f}x, DRG + state {np.exp(rm_['DRG + state'][0]):.2f}x, best rung '{bx}' {np.exp(rm_[bx][0]):.2f}x.", "4. Exam")
cv_sk = {r_: R.get(f"CV skill: {r_} %") for r_ in order}
fig, ax = plt.subplots(figsize=(8, 4.6)); w = .38
ax.barh(y - w / 2, [cv_sk[r_] if cv_sk[r_] is not None else np.nan for r_ in order], w, color=GREY, label="development cross-check (notebook 2)"); ax.barh(y + w / 2, [100 * tab[r_][0] for r_ in order], w, color=RED, label="exam")
ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8); ax.invert_yaxis(); ax.legend(fontsize=7); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("skill, %")
gap = np.nanmax([abs(cv_sk[r_] - 100 * tab[r_][0]) for r_ in order if cv_sk[r_] is not None]); rep.result("largest gap dev CV vs exam skill (points)", float(gap))
rho_cv = stats.spearmanr([cv_sk[r_] for r_ in order], [100 * tab[r_][0] for r_ in order])[0]; best_cv = max(order, key=lambda r_: cv_sk[r_]); rep.result("rank agreement of rungs, dev CV vs exam", float(rho_cv))
rep.fig(fig, "exam_vs_cv", f"Development cross-check against exam, rung by rung: the largest gap is {gap:.1f} skill points and the order of the eight rungs agrees with a rank correlation of {rho_cv:.2f}. Best rung on development: '{best_cv}'; best on exam: '{bx}'.", "4. Exam")

# %% [markdown]
# ## 3. How many DRGs of a new hospital must we see? (the central curve, on the exam)

# %%
KS = [0, 1, 2, 3, 5, 8, 12, 20, 30]
def exam_curve(V, Ut, Hd_keys, lam, pr=None):
    pr = geo_prior(Ut, Hd_keys, area_keys(Hx), Ut.mean(0), M_BEST) if pr is None else pr; return {k: reveal_eval(Rx, V, pr, lam, k, cells) for k in KS}
Vfix = np.ones((len(drgs), 1)); Ufix = np.where(np.isnan(np.nanmean(hd["R"], axis=1, keepdims=True)), 0, np.nanmean(hd["R"], axis=1, keepdims=True))
CE = {"fixed habit": exam_curve(Vfix, Ufix, area_keys(hd["H"]), 2.0), f"rank {RANK}": exam_curve(hd["V"], hd["U"], area_keys(hd["H"]), LAM), f"rank {RANK} + payment start": exam_curve(hd["V"], hd["U"], area_keys(hd["H"]), LAM, gb.predict(f_ex)[:, None])}
bs = {m_: {k: boot_skill(score(CE[m_][k], xp), base, 500) for k in KS} for m_ in CE}; kk = f"rank {RANK}"
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for m_, c in zip(CE, [GREY, RED, GOLD]):
    ax.plot(KS, [100 * bs[m_][k][0] for k in KS], "o-", color=c, label=m_); ax.fill_between(KS, [100 * bs[m_][k][1] for k in KS], [100 * bs[m_][k][2] for k in KS], color=c, alpha=.15)
ax.set_xlabel("k: DRG prices of the new hospital shown"); ax.set_ylabel("skill vs DRG average rule, %"); ax.legend()
for k in KS: rep.result(f"EXAM skill at k={k} {kk} %", 100 * bs[kk][k][0]); rep.result(f"EXAM skill low k={k} %", 100 * bs[kk][k][1]); rep.result(f"EXAM skill high k={k} %", 100 * bs[kk][k][2])
rmk = {k: boot_rmse(score(CE[kk][k], xp), 300) for k in KS}
for k in KS: rep.result(f"EXAM RMSE at k={k}", rmk[k][0]); rep.result(f"EXAM miss factor at k={k}", float(np.exp(rmk[k][0])))
kp = kk + " + payment start"; rep.result("EXAM skill at k=0 payment start %", 100 * bs[kp][0][0]); rep.result("EXAM skill at k=5 payment start %", 100 * bs[kp][5][0]); rep.result("EXAM skill at k=12 payment start %", 100 * bs[kp][12][0])
rep.fig(fig, "exam_learning_curve", f"With the payment-aware start the model has {100*bs[kp][0][0]:.0f}% skill at k = 0. On exam hospitals the {kk} model (neighbour start) reaches {100*bs[kk][0][0]:.0f}% skill at k = 0, {100*bs[kk][3][0]:.0f}% at k = 3, {100*bs[kk][12][0]:.0f}% at k = 12 and {100*bs[kk][30][0]:.0f}% at k = 30 (range at k = 12: {100*bs[kk][12][1]:.0f} to {100*bs[kk][12][2]:.0f}).", "4. Exam")
fig, ax = plt.subplots(figsize=(8.5, 4.2)); ax.errorbar(KS, [np.exp(rmk[k][0]) for k in KS], yerr=[[np.exp(rmk[k][0]) - np.exp(rmk[k][1]) for k in KS], [np.exp(rmk[k][2]) - np.exp(rmk[k][0]) for k in KS]], fmt="o-", color=RED, capsize=2)
ax.set_xlabel("k: DRG prices shown"); ax.set_ylabel("typical miss factor, exp(RMSE)"); ax.axhline(np.exp(rm_["DRG average"][0]), color=GREY, ls="--", label="DRG average rule"); ax.legend(); ax.set_ylim(bottom=1)
rep.fig(fig, "exam_miss_factor", f"A new hospital's bill for a hidden DRG is guessed within a factor of {np.exp(rmk[0][0]):.2f} with no price shown and within {np.exp(rmk[12][0]):.2f} with 12 shown. The dashed line is the DRG average rule ({np.exp(rm_['DRG average'][0]):.2f}).", "4. Exam")
# ranking: can a few shown prices tell us which hospitals are the high billers?
def rank_curve(df_by_k):
    out_ = {}
    for k, df in df_by_k.items():
        g = df.groupby("h").agg(t=("truth", "mean"), p=("pred", "mean"), c=("truth", "size")); g = g[g.c >= 3]
        rho = stats.spearmanr(g.t, g.p)[0]; top = g.t >= g.t.quantile(.8); prec = (g.p[top.values] >= g.p.quantile(.8)).mean(); out_[k] = (rho, prec, len(g))
    return out_
rc = rank_curve(CE[kk])
fig, axs = plt.subplots(1, 2, figsize=(10, 4)); axs[0].plot(KS, [rc[k][0] for k in KS], "o-", color=BLUE); axs[0].set_xlabel("k"); axs[0].set_ylabel("rank correlation: predicted vs true hospital habit")
axs[1].plot(KS, [100 * rc[k][1] for k in KS], "o-", color=GREEN); axs[1].axhline(20, color=GREY, ls="--", label="guessing"); axs[1].set_xlabel("k"); axs[1].set_ylabel("of the true top 20% billers, % flagged in the predicted top 20%"); axs[1].legend()
rep.result("rank correlation at k=0", float(rc[0][0])); rep.result("rank correlation at k=5", float(rc[5][0])); rep.result("top-fifth hit rate k=0 %", float(100 * rc[0][1])); rep.result("top-fifth hit rate k=5 %", float(100 * rc[5][1]))
rep.fig(fig, "exam_ranking_curve", f"Finding the high billers: with no price shown the model puts {100*rc[0][1]:.0f}% of the true top-fifth billers in its predicted top fifth (guessing gives 20%); with 5 prices shown {100*rc[5][1]:.0f}%, with 12 shown {100*rc[12][1]:.0f}%. Rank correlation goes from {rc[0][0]:.2f} to {rc[5][0]:.2f} to {rc[12][0]:.2f}.", "4. Exam")

# %% [markdown]
# ## 4. Calibration and where the model fails
# **Calibration** asks: when the model says a hospital bills 40% above usual on a DRG, does it? I sort hidden cells into ten equal groups by predicted value and compare the average prediction with the average truth. Points on the diagonal mean the model's numbers can be taken at face value.

# %%
def calib_fig(df, name, lab, k):
    q = pd.qcut(df.pred, 10, duplicates="drop"); g = df.groupby(q, observed=True).agg(p=("pred", "mean"), t=("truth", "mean"), s=("truth", "std"), n=("truth", "size")); g["se"] = g.s / np.sqrt(g.n)
    fig, ax = plt.subplots(figsize=(5.8, 5.4)); ax.errorbar(g.p, g.t, yerr=1.96 * g.se, fmt="o", color=BLUE); lim = [min(g.p.min(), g.t.min()) - .05, max(g.p.max(), g.t.max()) + .05]; ax.plot(lim, lim, color=RED)
    ax.set_xlabel("average predicted bill vs the DRG average (log)"); ax.set_ylabel("average true bill vs the DRG average (log)")
    sl = np.polyfit(df.pred, df.truth, 1)[0]; rep.result(f"calibration slope {lab}", float(sl))
    rep.fig(fig, name, f"{lab}: the slope of truth on prediction is {sl:.2f} (1.00 is perfect). The most extreme tenth is predicted at {g.p.iloc[-1]:+.2f} and comes in at {g.t.iloc[-1]:+.2f}; the lowest tenth is predicted at {g.p.iloc[0]:+.2f} and comes in at {g.t.iloc[0]:+.2f}.", "4. Exam")
calib_fig(CE[kk][0], "calibration_k0", "No price shown (k = 0)", 0); calib_fig(CE[kk][5], "calibration_k5", "Five prices shown (k = 5)", 5)

# %%
e0, e5 = CE[kk][0].copy(), CE[kk][5].copy()
for e_ in (e0, e5):
    e_["se"] = (e_.truth - e_.pred) ** 2; e_["pid"] = xp[e_.h.values]; e_["state"] = Hx.state.values[e_.h.values]; e_["fam"] = fam_of[e_.j.values]
    e_["sev"] = pd.Series(dev.drop_duplicates("drg_code").set_index("drg_code").severity.reindex(drgs).values)[e_.j.values].values
    e_["base"] = e_.truth ** 2
sn = e0.groupby("state").agg(r0=("se", "mean"), b=("base", "mean"), h=("pid", "nunique")).assign(r0=lambda x: np.sqrt(x.r0), b=lambda x: np.sqrt(x.b)); sn = sn[sn.h >= 8].sort_values("r0")
fig, ax = plt.subplots(figsize=(7.5, 7)); ax.barh(sn.index, sn.r0, color=BLUE, label="model, no price shown"); ax.scatter(sn.b, sn.index, color=RED, s=14, label="DRG average rule", zorder=3); ax.set_xlabel("RMSE of the log bill, exam"); ax.legend(fontsize=7); ax.tick_params(axis="y", labelsize=7)
rep.result("worst state RMSE k=0", float(sn.r0.max())); rep.result("best state RMSE k=0", float(sn.r0.min()))
rep.fig(fig, "exam_error_by_state", f"State by state (those with at least 8 exam hospitals): the model's miss ranges from {sn.r0.min():.2f} in {sn.r0.idxmin()} to {sn.r0.max():.2f} in {sn.r0.idxmax()}. The red dots are the DRG-average rule; the model beats it in {int((sn.r0 < sn.b).sum())} of {len(sn)} states.", "4. Exam")
fa = pd.DataFrame({"k=0": e0.groupby("fam").se.mean() ** .5, "k=5": e5.groupby("fam").se.mean() ** .5, "DRG average rule": e0.groupby("fam").base.mean() ** .5}).sort_values("k=0")
fig, ax = plt.subplots(figsize=(8, 4.2)); fa.plot.barh(ax=ax, color=[BLUE, GREEN, GREY]); ax.set_xlabel("RMSE of the log bill, exam")
rep.fig(fig, "exam_error_by_family", f"By kind of care: with no price shown the miss is largest for '{fa['k=0'].idxmax()}' ({fa['k=0'].max():.2f}) and smallest for '{fa['k=0'].idxmin()}' ({fa['k=0'].min():.2f}); five shown prices bring the worst family down to {fa['k=5'].max():.2f}.", "4. Exam")
hq = pd.qcut(Hx.discharges, 5, labels=["smallest", "2nd", "3rd", "4th", "largest"]); e0["size"] = hq.values[e0.h.values]; e5["size"] = hq.values[e5.h.values]
sz = pd.DataFrame({"k=0": e0.groupby("size", observed=True).se.mean() ** .5, "k=5": e5.groupby("size", observed=True).se.mean() ** .5, "DRG average rule": e0.groupby("size", observed=True).base.mean() ** .5})
fig, ax = plt.subplots(figsize=(7.5, 4)); sz.plot.bar(ax=ax, color=[BLUE, GREEN, GREY], rot=0); ax.set_ylabel("RMSE of the log bill, exam"); ax.set_xlabel("hospital size (total discharges), fifths")
rep.fig(fig, "exam_error_by_size", f"By hospital size: with no price shown the miss is {sz['k=0'].iloc[0]:.2f} for the smallest fifth and {sz['k=0'].iloc[-1]:.2f} for the largest fifth. Small hospitals have fewer DRGs and noisier averages.", "4. Exam")
sv = pd.DataFrame({"k=0": e0.groupby("sev").se.mean() ** .5, "k=5": e5.groupby("sev").se.mean() ** .5}).reindex(["none", "minor", "major"])
fig, ax = plt.subplots(figsize=(6.5, 3.8)); sv.plot.bar(ax=ax, color=[BLUE, GREEN], rot=0); ax.set_ylabel("RMSE of the log bill, exam"); ax.set_xlabel("complication level in the DRG name (none, with complication, with major complication)")
rep.fig(fig, "exam_error_by_severity", f"By complication level: error at k = 0 is {sv.loc['none','k=0']:.2f} for plain DRGs, {sv.loc['minor','k=0']:.2f} with a complication and {sv.loc['major','k=0']:.2f} with a major complication.", "4. Exam")
# who is hard: hospitals with extreme habit
hab_true = pd.Series(np.nanmean(Rx, axis=1), index=xp); e0["hab_dec"] = pd.qcut(hab_true, 10, labels=False).values[e0.h.values]
gd = e0.groupby("hab_dec").se.mean() ** .5; bd = e0.groupby("hab_dec").base.mean() ** .5
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(range(10), gd.values, "o-", color=BLUE, label="model, no price shown"); ax.plot(range(10), bd.values, "o--", color=GREY, label="DRG average rule"); ax.set_xlabel("true habit of the hospital, from lowest tenth (0) to highest tenth (9)"); ax.set_ylabel("RMSE of the log bill"); ax.legend()
rep.fig(fig, "exam_error_by_true_habit", f"The model is weakest on the extremes: the miss is {gd.iloc[0]:.2f} for the lowest-habit tenth and {gd.iloc[-1]:.2f} for the highest tenth, against {gd.iloc[4:6].mean():.2f} in the middle. Without a price shown, an unusual hospital looks like its neighbours. The DRG average rule is the better guess in {int((gd > bd).sum())} of the 10 tenths ({', '.join(str(i) for i in gd.index[gd > bd])}), the ones in the middle whose habit is close to average.", "4. Exam")

# %% [markdown]
# ## 5. Two ways to look inside
# **Method A: permutation importance.** Shuffle one input column across the exam rows and see how much the error of the boosted-tree model grows. A big increase means the model leans on that column. **Method B: SHAP.** Splits each single prediction into a contribution per input (computed on 2,000 exam rows). They answer the same question in different ways, so agreement between them is a sign the ranking is real.

# %%
m_, ft = models_["row trees (+ what is paid)"]
def Xp(x):
    z = x[ft].copy()
    for c in ["drg_code", "state"]: z[c] = pd.Categorical(z[c], categories=sorted(dev[c].unique()))
    return z
Xe = Xp(ex); ye = ex.log_chg.values; base_rmse = np.sqrt(((ye - m_.predict(Xe)) ** 2).mean()); rs = np.random.RandomState(0); pim = {}
for c in ft:
    inc = []
    for _ in range(3):
        Xs = Xe.copy(); Xs[c] = Xs[c].sample(frac=1, random_state=rs.randint(1e6)).values; inc.append(np.sqrt(((ye - m_.predict(Xs)) ** 2).mean()) - base_rmse)
    pim[c] = np.mean(inc)
pim = pd.Series(pim).sort_values(); rep.result("row trees RMSE on exam rows (all cells)", float(base_rmse))
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.barh(pim.index, pim.values, color=BLUE); ax.set_xlabel("increase in RMSE when the column is shuffled")
rep.fig(fig, "permutation_importance", f"Shuffling '{pim.index[-1]}' raises the error by {pim.iloc[-1]:.3f}, the most of any column; '{pim.index[-2]}' comes next at {pim.iloc[-2]:.3f}. Full model error on exam rows is {base_rmse:.3f}.", "5. Interpretation")
import shap
samp = Xe.sample(min(2000, len(Xe)), random_state=0); sv_ = shap.TreeExplainer(m_).shap_values(samp); ma = pd.Series(np.abs(sv_).mean(0), index=ft).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.barh(ma.index, ma.values, color=GREEN); ax.set_xlabel("mean |SHAP value| (log bill units)")
rho_ = stats.spearmanr(pim.reindex(ft), ma.reindex(ft))[0]; rep.result("rank agreement permutation vs SHAP", float(rho_))
rep.fig(fig, "shap_importance", f"SHAP also puts '{ma.index[-1]}' first ({ma.iloc[-1]:.3f}) and '{ma.index[-2]}' second ({ma.iloc[-2]:.3f}). Rank agreement with the permutation ranking: {rho_:.2f}.", "5. Interpretation")
j = ft.index("log_pay"); fig, ax = plt.subplots(figsize=(6.5, 4.4)); ax.scatter(samp.log_pay, sv_[:, j], s=5, alpha=.4, color=PURPLE); ax.set_xlabel("log of average total paid"); ax.set_ylabel("SHAP contribution to the log bill")
rep.fig(fig, "shap_dependence_pay", f"How the model uses what is paid: the contribution of 'log_pay' ranges from {sv_[:, j].min():+.2f} to {sv_[:, j].max():+.2f}. Most of this is the DRG level (pricier DRGs are paid more) mixed with how much the hospital is paid for that DRG.", "5. Interpretation")
# the variance split, repeated on the exam hospitals only
with stage("exam variance", 300):
    VCx = {t: variance_components(ex, t) for t in ["log_chg", "log_pay"]}
labels = ["procedure (DRG)", "state", "region inside state", "hospital", "row noise"]
fig, ax = plt.subplots(figsize=(8, 4)); w = .38; xs = np.arange(len(labels))
shd = [R.get(f"mixed model share of billed variance: {l} %", np.nan) for l in labels]; shx = [100 * VCx["log_chg"][0][l] / sum(VCx["log_chg"][0].values()) for l in labels]
ax.bar(xs - w / 2, shd, w, color=BLUE, label="development hospitals"); ax.bar(xs + w / 2, shx, w, color=RED, label="exam hospitals"); ax.set_xticks(xs); ax.set_xticklabels(labels, fontsize=8); ax.set_ylabel("% of the variance of the log bill"); ax.legend()
for l, v in zip(labels, shx): rep.result(f"EXAM mixed model share of billed variance: {l} %", float(v))
rep.fig(fig, "variance_dev_vs_exam", f"The variance split holds up on hospitals that were never used: hospital {shx[3]:.0f}% (development {shd[3]:.0f}%), state {shx[1]:.0f}% ({shd[1]:.0f}%), procedure {shx[0]:.0f}% ({shd[0]:.0f}%).", "5. Interpretation")

# %% [markdown]
# ## 6. What the habit gap means in money
# **Careful with the words.** A billed amount is a list price. Nobody has to pay it in full, and Medicare pays by its own formula. So the numbers below are about **list prices**, and I also show how much Medicare actually pays.
#
# **Counterfactual:** if every exam hospital had billed like the median exam hospital (same DRGs, same discharges, but its habit set to the median), how much lower would the total billed be? I take each hospital's habit as the average DRG-adjusted bill over all its rows.

# %%
ex2 = ex.assign(b=ex.pid.map(hab_true), e=ex.log_chg - ex.drg_code.map(dict(zip(drgs, mu))))
bmed = float(hab_true.median()); ex2["bill"] = ex2.chg * ex2.n; ex2["cf"] = ex2.bill * np.exp(-(ex2.b - bmed)); ex2["excess"] = np.where(ex2.b > bmed, ex2.bill - ex2.cf, 0.0)
tot = ex2.bill.sum(); exc = ex2.excess.sum(); gap_all = ex2.bill.sum() - ex2.cf.sum()
rep.result("share of total billed above a median-habit hospital %", float(100 * exc / tot)); rep.result("net change if all billed at the median habit %", float(-100 * gap_all / tot))
by = ex2.groupby("state").agg(ex=("excess", "sum"), bill=("bill", "sum"), h=("pid", "nunique")); by = by[by.h >= 8]; by["sh"] = 100 * by.ex / by.bill; by = by.sort_values("sh")
fig, ax = plt.subplots(figsize=(7.5, 7)); ax.barh(by.index, by.sh, color=RED); ax.tick_params(axis="y", labelsize=7); ax.set_xlabel("% of the state's billed total that sits above a median-habit hospital")
rep.fig(fig, "excess_by_state", f"Across exam hospitals {100*exc/tot:.0f}% of all billed dollars (list prices) sit above what a median-habit hospital would bill for the same DRGs and patients. By state it runs from {by.sh.min():.0f}% in {by.sh.idxmin()} to {by.sh.max():.0f}% in {by.sh.idxmax()} (states with at least 8 exam hospitals).", "6. What it means")
dec = pd.qcut(hab_true, 10, labels=False); ex2["dec"] = ex2.pid.map(pd.Series(dec.values, index=xp))
ex2["em"] = ex2.log_mcare - ex2.drg_code.map(dict(zip(drgs, mu_m))); ex2["ep"] = ex2.log_pay - ex2.drg_code.map(dict(zip(drgs, mu_p)))
gm = ex2.groupby("dec").agg(m=("em", "mean"), p=("ep", "mean"), c=("e", "mean"))
fig, ax = plt.subplots(figsize=(8.5, 4.2)); ax.plot(range(10), 100 * (np.exp(gm.c) - 1), "o-", color=RED, label="billed"); ax.plot(range(10), 100 * (np.exp(gm.p) - 1), "o-", color=BLUE, label="total paid"); ax.plot(range(10), 100 * (np.exp(gm.m) - 1), "o-", color=GREEN, label="Medicare paid")
ax.axhline(0, color=GREY, lw=.8); ax.set_xlabel("hospital habit, lowest tenth (0) to highest tenth (9), exam hospitals"); ax.set_ylabel("% above or below the DRG average"); ax.legend()
rep.result("billed gap top vs bottom tenth (ratio)", float(np.exp(gm.c.iloc[-1] - gm.c.iloc[0]))); rep.result("paid gap top vs bottom tenth (ratio)", float(np.exp(gm.p.iloc[-1] - gm.p.iloc[0]))); rep.result("Medicare paid gap top vs bottom tenth (ratio)", float(np.exp(gm.m.iloc[-1] - gm.m.iloc[0])))
rep.fig(fig, "billed_vs_paid_by_habit_tenth", f"From the lowest to the highest habit tenth, billed prices rise by a factor of {np.exp(gm.c.iloc[-1]-gm.c.iloc[0]):.1f}, total paid by {np.exp(gm.p.iloc[-1]-gm.p.iloc[0]):.2f} and Medicare paid by {np.exp(gm.m.iloc[-1]-gm.m.iloc[0]):.2f}. The list price gap is far bigger than the gap in money paid.", "6. What it means")
mk_h = ex2.groupby("pid").apply(lambda g: np.average(g.chg / g.pay, weights=g.n)); fig, ax = plt.subplots(figsize=(7, 4)); ax.hist(mk_h.clip(upper=mk_h.quantile(.99)), bins=50, color=GOLD); ax.axvline(mk_h.median(), color=RED, ls="--"); ax.set_xlabel("hospital's average markup (billed / paid, weighted by discharges)"); ax.set_ylabel("exam hospitals")
rep.result("exam hospital markup p10", float(mk_h.quantile(.1))); rep.result("exam hospital markup p90", float(mk_h.quantile(.9)))
rep.fig(fig, "hospital_markup_distribution", f"Weighted by patients, the middle exam hospital bills {mk_h.median():.1f} times what is paid; the 10th percentile hospital {mk_h.quantile(.1):.1f} times and the 90th {mk_h.quantile(.9):.1f} times.", "6. What it means")

# %% [markdown]
# ## 7. Scorecard of the nine guesses from notebook 1

# %%
rows = [(f"H{i}", R.get(f"H{i} verdict", "?"), R.get(f"H{i} why", "")) for i in range(1, 10)]
fig, ax = plt.subplots(figsize=(11, 3.8)); ax.axis("off")
t = ax.table(cellText=[[a, b, c[:95]] for a, b, c in rows], colLabels=["guess", "verdict", "evidence"], loc="center", cellLoc="left", colWidths=[.06, .1, .8]); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.5)
nr = sum(1 for _, v, _ in rows if v == "RIGHT"); rep.result("guesses right", nr); rep.result("guesses wrong", sum(1 for _, v, _ in rows if v == "WRONG"))
rep.fig(fig, "scorecard", f"Of my nine guesses, {nr} were right and {sum(1 for _, v, _ in rows if v == 'WRONG')} were wrong. Each verdict was computed from the development hospitals in notebook 1.", "7. Scorecard")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items() if k.startswith("EXAM")})
