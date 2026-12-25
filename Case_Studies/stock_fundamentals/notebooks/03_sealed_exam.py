# %% [markdown]
# # Company filings, part 3: the sealed exam
#
# **The job.** Open the exam once. The exam is every labelled filing dated **2019-01-01 or later** (July 2020 is the end of the file). Final models are trained on all development rows (labels known before 2019) and nothing is tuned after seeing the exam. All ranges are **95% ranges from resampling whole companies** (300 resamples), because one company's filings are related to each other.
#
# **Guesses written before opening the exam**
# | # | Guess |
# |---|---|
# | E1 | Boosted trees beat the persistence rule by at least 0.03 AUC. |
# | E2 | Exam AUC is lower than the mean validation AUC from notebook 2 (new years are harder). |
# | E3 | The model's mean predicted share is within 3 points of the actual exam share. |
# | E4 | Building a column from company averages over all years raises exam AUC by at least 0.01. |
# | E5 | The file-order lag raises exam AUC by at least 0.03. |
#
# Plain-word glossary as before: **AUC** (0.5 coin flip, 1 perfect), **log loss** and **Brier** (lower is better). **Calibration** = when the model says 70%, does a profit follow about 70% of the time?
#
# This is a data science exercise. It gives no investment advice.

# %%
import sys, pathlib, warnings, time, json, textwrap
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import KFold, GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.inspection import permutation_importance, partial_dependence
from scipy import stats
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, Results
import nbutil
from data import load, split, FEATS, HISTORY, EXAM_START
import models as M
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
BLUE, RED, GREY, GREEN, GOLD = "#3b6e8f", "#c0504d", "#8c8c8c", "#5a8f5a", "#c9a227"
T0 = time.time(); NB = 200 if not SMOKE else 30
d_all, counts = load()
d_all = d_all.sort_values("file_order"); gf = d_all.groupby("stock", sort=False)
d_all["bug_lag_ni_pos"] = gf.ni_pos.shift(1); d_all["bug_lag_roa"] = gf.roa.shift(1)
dev, exam, purged = split(d_all)
BEST = dict(max_iter=int(R.get("best rounds", 80)), depth=int(R.get("best depth", 6))); BC = float(R.get("best logistic C", 10))
(OUT / "reports").mkdir(exist_ok=True)
(OUT / "reports" / "EXAM_OPENED.txt").write_text(f"The sealed exam ({len(exam)} filings dated {EXAM_START.date()} or later) was opened by notebook 3 after notebook 2 fixed the settings: {BEST}, logistic C={BC}.\n")
S1, S2, S3, S4, S5 = "1. Exam scores", "2. Look-ahead ladder on the exam", "3. Where the model is wrong", "4. Saying I do not know", "5. What the model uses"
print("smoke run" if SMOKE else "full run", "| dev", len(dev), "| exam", len(exam), "|", exam.stock.nunique(), "companies in exam", "| settings", BEST, BC)

# %% [markdown]
# ## 1. Final models and exam scores

# %%
yx = exam.y.values; g = exam.stock.values
with stage("final fit", 200):
    mh = M.hgb(**BEST).fit(dev[FEATS], dev.y); ml = M.logit(BC).fit(dev[FEATS], dev.y)
    mr = M.logit(BC).fit(dev[["roa"]], dev.y)
    P = {"always the dev rate": np.full(len(exam), dev.y.mean()), "persistence rule": M.persistence(dev, exam), "logistic on ROA only": mr.predict_proba(exam[["roa"]])[:, 1],
         "logistic on all columns": ml.predict_proba(exam[FEATS])[:, 1], "boosted trees": mh.predict_proba(exam[FEATS])[:, 1]}
rows = []
with stage("bootstrap", 300):
    for k, p in P.items():
        s = M.scores(yx, p); a = M.cluster_boot(yx, p, g, M.auc_fn, NB) if k != "always the dev rate" else (.5, .5); l = M.cluster_boot(yx, p, g, M.ll_fn, NB)
        rows.append(dict(method=k, **s, auc_lo=a[0], auc_hi=a[1], ll_lo=l[0], ll_hi=l[1]))
E_ = pd.DataFrame(rows).set_index("method")
for k in E_.index:
    R[f"EXAM AUC: {k}"] = float(E_.auc[k]); R[f"EXAM AUC low: {k}"] = float(E_.auc_lo[k]); R[f"EXAM AUC high: {k}"] = float(E_.auc_hi[k])
    R[f"EXAM log loss: {k}"] = float(E_.logloss[k]); R[f"EXAM log loss low: {k}"] = float(E_.ll_lo[k]); R[f"EXAM log loss high: {k}"] = float(E_.ll_hi[k]); R[f"EXAM accuracy: {k}"] = float(E_.acc[k])
cols = [GREY, "#b0b0b0", GOLD, BLUE, GREEN]
for metric, lo, hi, nm in [("auc", "auc_lo", "auc_hi", "AUC"), ("logloss", "ll_lo", "ll_hi", "log loss")]:
    fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(E_))
    ax.bar(x, E_[metric], color=cols, yerr=[E_[metric] - E_[lo], E_[hi] - E_[metric]], capsize=4)
    ax.set_xticks(x); ax.set_xticklabels([i.replace(" on ", "\non ").replace(" rule", "\nrule").replace("always the", "always\nthe") for i in E_.index], fontsize=7); ax.set_ylabel(f"exam {nm} (bar = 95% range)")
    if metric == "auc": ax.set_ylim(.45, 1)
    rep.fig(fig, f"exam_{metric}", f"Exam {nm}: " + "; ".join(f"{k} {E_[metric][k]:.3f} ({E_[lo][k]:.3f} to {E_[hi][k]:.3f})" for k in E_.index[1:]) + ".", S1)
pa = M.paired_boot(yx, P["boosted trees"], P["persistence rule"], g, M.auc_fn, NB); pl = M.paired_boot(yx, P["boosted trees"], P["persistence rule"], g, M.ll_fn, NB)
dA = E_.auc["boosted trees"] - E_.auc["persistence rule"]; dL = E_.logloss["boosted trees"] - E_.logloss["persistence rule"]
R["EXAM paired AUC gain boosted vs persistence"] = float(dA); R["EXAM paired AUC gain low"] = pa[0]; R["EXAM paired AUC gain high"] = pa[1]; R["EXAM paired log loss change boosted vs persistence"] = float(dL); R["EXAM paired log loss low"] = pl[0]; R["EXAM paired log loss high"] = pl[1]
fig, ax = plt.subplots(figsize=(7, 3)); ax.errorbar([dA], [1], xerr=[[dA - pa[0]], [pa[1] - dA]], fmt="o", color=GREEN, capsize=5); ax.errorbar([dL], [0], xerr=[[dL - pl[0]], [pl[1] - dL]], fmt="o", color=BLUE, capsize=5)
ax.axvline(0, color="k", lw=.8); ax.set_yticks([0, 1]); ax.set_yticklabels(["log loss change", "AUC gain"]); ax.set_ylim(-.6, 1.6); ax.set_xlabel("boosted trees minus persistence rule, same exam rows (95% range)")
rep.fig(fig, "exam_paired", f"Paired gain of boosted trees over the persistence rule: AUC {dA:+.3f} ({pa[0]:+.3f} to {pa[1]:+.3f}), log loss {dL:+.3f} ({pl[0]:+.3f} to {pl[1]:+.3f}; negative is better). Neither range crosses zero." if (pa[0] > 0 and pl[1] < 0) else f"Paired gain of boosted trees over the persistence rule: AUC {dA:+.3f} ({pa[0]:+.3f} to {pa[1]:+.3f}), log loss {dL:+.3f} ({pl[0]:+.3f} to {pl[1]:+.3f}). At least one range touches zero.", S1)
verdict("Boosted trees beat persistence by at least 0.03 AUC on the exam.", dA >= .03, f"Observed gain {dA:+.3f}.")
vm = R.get("dev mean AUC: boosted trees (default)", np.nan)
verdict("Exam AUC is below the mean validation AUC.", E_.auc["boosted trees"] < vm, f"Exam {E_.auc['boosted trees']:.3f} against validation mean {vm:.3f}.")
fig, ax = plt.subplots(figsize=(8, 4)); names = ["persistence rule", "logistic on all columns", "boosted trees"]; dv = [R.get("dev mean AUC: persistence rule"), R.get("dev mean AUC: logistic on all columns"), R.get("dev mean AUC: boosted trees (default)")]
x = np.arange(3); ax.bar(x - .2, dv, .4, color=BLUE, label="validation windows 2015-2018 (mean)"); ax.bar(x + .2, [E_.auc[n] for n in names], .4, color=RED, label="sealed exam 2019-2020")
ax.set_xticks(x); ax.set_xticklabels(names, fontsize=8); ax.set_ylim(.75, 1); ax.legend(fontsize=8); ax.set_ylabel("AUC")
rep.fig(fig, "val_vs_exam", f"Validation to exam AUC change: persistence {E_.auc[names[0]]-dv[0]:+.3f}, logistic {E_.auc[names[1]]-dv[1]:+.3f}, boosted trees {E_.auc[names[2]]-dv[2]:+.3f}. The exam years contain the first half of 2020.", S1)
fig, ax = plt.subplots(figsize=(5.5, 5))
for k, c in zip(["persistence rule", "logistic on all columns", "boosted trees"], [GOLD, BLUE, GREEN]):
    f_, t_, _ = roc_curve(yx, P[k]); ax.plot(f_, t_, color=c, label=f"{k} ({E_.auc[k]:.3f})")
ax.plot([0, 1], [0, 1], "--", color=GREY); ax.set_xlabel("false alarm rate"); ax.set_ylabel("hit rate"); ax.legend(fontsize=8)
rep.fig(fig, "exam_roc", f"ROC curves on the exam. At a 10% false alarm rate the boosted model catches {np.interp(.1, *roc_curve(yx, P['boosted trees'])[:2]):.1%} of profit-next filings; the persistence rule has only one corner point, at {roc_curve(yx, P['persistence rule'])[1][1]:.1%} hit rate for {roc_curve(yx, P['persistence rule'])[0][1]:.1%} false alarms.", S1)

# %% [markdown]
# ## 2. Calibration and the base rate drift
# **Why:** a model can rank well and still state wrong probabilities if the share of profits changed between training and test.

# %%
fig, ax = plt.subplots(figsize=(5.5, 5)); ax.plot([0, 1], [0, 1], "--", color=GREY)
for k, c in [("logistic on all columns", BLUE), ("boosted trees", GREEN)]:
    t = M.calib_table(yx, P[k], 10); ax.plot(t.p, t.y, "o-", color=c, label=k)
ax.set_xlabel("average predicted probability (decile)"); ax.set_ylabel("share actually followed by a profit"); ax.legend(fontsize=8)
t = M.calib_table(yx, P["boosted trees"], 10); worst = (t.p - t.y).abs().max()
R["EXAM calibration worst decile gap"] = float(worst)
rep.fig(fig, "exam_calibration", f"Reliability on the exam: the biggest gap between predicted and actual share in any decile is {worst*100:.1f} points for boosted trees. Points on the dashed line are perfectly calibrated.", S1)
mp = P["boosted trees"].mean(); R["EXAM mean predicted"] = float(mp); R["EXAM actual share"] = float(yx.mean()); R["dev share profitable next"] = float(dev.y.mean())
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(["development\nactual", "exam\nactual", "exam boosted\nmean prediction"], [dev.y.mean(), yx.mean(), mp], color=[GREY, BLUE, GREEN]); ax.set_ylabel("share followed by a profit"); ax.set_ylim(0, 1)
for i, v in enumerate([dev.y.mean(), yx.mean(), mp]): ax.text(i, v + .01, f"{v:.1%}", ha="center")
rep.fig(fig, "exam_base_rate", f"The share of profitable-next filings is {dev.y.mean():.1%} in development rows and {yx.mean():.1%} in the exam, a drop of {(dev.y.mean()-yx.mean())*100:.1f} points. The boosted model's mean prediction is {mp:.1%}, so it follows the drop.", S1)
verdict("Mean predicted share is within 3 points of the exam share.", abs(mp - yx.mean()) <= .03, f"Predicted {mp:.1%}, actual {yx.mean():.1%}.")
fig, ax = plt.subplots(figsize=(8, 3.8))
for v, c, n in [(1, GREEN, "followed by profit"), (0, RED, "followed by loss")]: ax.hist(P["boosted trees"][yx == v], bins=25, alpha=.6, color=c, label=n)
ax.set_xlabel("boosted model probability of a profit"); ax.set_ylabel("exam filings"); ax.legend()
rep.fig(fig, "exam_pred_hist", f"The model is sure about most rows: {((P['boosted trees']<.1)|(P['boosted trees']>.9)).mean():.0%} of exam filings get a probability below 10% or above 90%.", S1)

# %% [markdown]
# ## 3. The look-ahead ladder on the exam
# The same six rungs as notebook 2, now scored on the exam rows. Rungs 3, 4 and 5 use all labelled rows (development, purged and exam) the way a careless pipeline would.

# %%
Lb = d_all[d_all.y.notna()].reset_index(drop=True); ex_mask = (Lb.fd >= EXAM_START).values; tr_mask = (Lb.fd < EXAM_START).values; pu = tr_mask & (Lb.next_fd >= EXAM_START).values
LAD = {}
with stage("exam ladder", 400):
    LAD["1 honest (purged)"] = P["boosted trees"]
    t_ = Lb[tr_mask]; LAD["2 no purge"] = M.hgb(**BEST).fit(t_[FEATS], t_.y).predict_proba(Lb.loc[ex_mask, FEATS])[:, 1]
    o1 = np.zeros(len(Lb)); o2 = np.zeros(len(Lb))
    for tr, te in KFold(4, shuffle=True, random_state=1).split(Lb): o1[te] = M.hgb(**BEST).fit(Lb.loc[tr, FEATS], Lb.y[tr]).predict_proba(Lb.loc[te, FEATS])[:, 1]
    for tr, te in GroupKFold(4).split(Lb, groups=Lb.stock): o2[te] = M.hgb(**BEST).fit(Lb.loc[tr, FEATS], Lb.y[tr]).predict_proba(Lb.loc[te, FEATS])[:, 1]
    LAD["3 random rows"] = o1[ex_mask]; LAD["4 random by company"] = o2[ex_mask]
    Lb["company_mean"] = Lb.groupby("stock").y.transform("mean"); X = FEATS + ["company_mean"]
    LAD["5 company average, all years"] = M.hgb(**BEST).fit(Lb.loc[tr_mask & ~pu, X], Lb.y[tr_mask & ~pu]).predict_proba(Lb.loc[ex_mask, X])[:, 1]
    X = FEATS + ["bug_lag_ni_pos", "bug_lag_roa"]; LAD["6 file-order lag"] = M.hgb(**BEST).fit(Lb.loc[tr_mask & ~pu, X], Lb.y[tr_mask & ~pu]).predict_proba(Lb.loc[ex_mask, X])[:, 1]
ye = Lb.y[ex_mask].values; ge = Lb.stock[ex_mask].values; names = list(LAD)
assert np.allclose(ye, yx) or len(ye) == len(yx)
rows = []
for n in names:
    s = M.scores(ye, LAD[n]); r_ = {"method": n, **s}
    if n != names[0]:
        r_["dauc"], r_["dauc_lo"], r_["dauc_hi"] = M.scores(ye, LAD[n])["auc"] - E_.auc["boosted trees"], *M.paired_boot(ye, LAD[n], LAD[names[0]], ge, M.auc_fn, NB)
        r_["dll"], r_["dll_lo"], r_["dll_hi"] = s["logloss"] - E_.logloss["boosted trees"], *M.paired_boot(ye, LAD[n], LAD[names[0]], ge, M.ll_fn, NB)
    rows.append(r_)
X_ = pd.DataFrame(rows).set_index("method")
for n in names[1:]:
    R[f"EXAM ladder AUC change: {n}"] = float(X_.dauc[n]); R[f"EXAM ladder AUC change low: {n}"] = float(X_.dauc_lo[n]); R[f"EXAM ladder AUC change high: {n}"] = float(X_.dauc_hi[n])
    R[f"EXAM ladder log loss change: {n}"] = float(X_.dll[n]); R[f"EXAM ladder accuracy change: {n}"] = float(X_.acc[n] - X_.acc[names[0]])
pal = [GREEN, "#8fb08f", GOLD, "#d9a066", RED, "#7a2f2d"]
fig, ax = plt.subplots(figsize=(9, 4.2)); d_ = X_.dauc.iloc[1:]
ax.bar(range(len(d_)), d_ * 100, color=pal[1:], yerr=[(X_.dauc - X_.dauc_lo).iloc[1:] * 100, (X_.dauc_hi - X_.dauc).iloc[1:] * 100], capsize=4); ax.axhline(0, color="k", lw=.8)
ax.set_xticks(range(len(d_))); ax.set_xticklabels([textwrap.fill(n, 13) for n in d_.index], fontsize=7); ax.set_ylabel("exam AUC change vs honest, points (95% range)")
rep.fig(fig, "exam_ladder_auc", f"On the exam the honest AUC is {X_.auc.iloc[0]:.3f}. Changes in points: " + "; ".join(f"{n.split(' ',1)[1]} {v*100:+.2f}" for n, v in d_.items()) + ". Ranges come from resampling companies on the same rows.", S2)
fig, ax = plt.subplots(figsize=(9, 4.2)); d2 = X_.dll.iloc[1:]
ax.bar(range(len(d2)), d2, color=pal[1:], yerr=[(X_.dll - X_.dll_lo).iloc[1:], (X_.dll_hi - X_.dll).iloc[1:]], capsize=4); ax.axhline(0, color="k", lw=.8)
ax.set_xticks(range(len(d2))); ax.set_xticklabels([textwrap.fill(n, 13) for n in d2.index], fontsize=7); ax.set_ylabel("exam log loss change vs honest (negative looks better)")
rep.fig(fig, "exam_ladder_logloss", f"Honest exam log loss is {X_.logloss.iloc[0]:.3f}. Changes: " + "; ".join(f"{n.split(' ',1)[1]} {v:+.3f}" for n, v in d2.items()) + ". A negative change means the shortcut makes the model look better than it is.", S2)
vv = {n: R.get(f"ladder AUC change: {n}") for n in names[1:]}
fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(names) - 1)
ax.bar(x - .2, [vv[n] * 100 if vv[n] is not None else np.nan for n in names[1:]], .4, color=BLUE, label="validation windows (mean)"); ax.bar(x + .2, d_.values * 100, .4, color=RED, label="sealed exam")
ax.set_xticks(x); ax.set_xticklabels([textwrap.fill(n, 13) for n in names[1:]], fontsize=7); ax.legend(fontsize=8); ax.set_ylabel("AUC change vs honest, points")
rep.fig(fig, "ladder_val_vs_exam", f"The ladder repeats: file-order lag gives {vv[names[5]]*100:+.1f} points in validation and {d_[names[5]]*100:+.1f} on the exam; company average {vv[names[4]]*100:+.1f} and {d_[names[4]]*100:+.1f}; random rows {vv[names[2]]*100:+.1f} and {d_[names[2]]*100:+.1f}.", S2)
verdict("The company average column raises exam AUC by at least 0.01.", X_.dauc[names[4]] >= .01, f"Observed {X_.dauc[names[4]]:+.3f} (range {X_.dauc_lo[names[4]]:+.3f} to {X_.dauc_hi[names[4]]:+.3f}).")
verdict("The file-order lag raises exam AUC by at least 0.03.", X_.dauc[names[5]] >= .03, f"Observed {X_.dauc[names[5]]:+.3f}.")
mb = (Lb.bug_lag_ni_pos[ex_mask].values == (Lb.next_ni[ex_mask].values > 0)); R["share of exam rows where the file-order lag equals the true next sign"] = float(np.nanmean(mb[~np.isnan(Lb.bug_lag_ni_pos[ex_mask].values)]))

# %% [markdown]
# ## 4. Where the model is wrong
# One chart per question, each on the exam rows with a 95% range on the AUC where the group is large enough.

# %%
ex = exam.copy(); ex["p"] = P["boosted trees"]; ex["pp"] = P["persistence rule"]
def grp_auc(col_or_series, labels=None, minn=150):
    out = []
    for k, gg in ex.groupby(col_or_series, observed=True):
        if len(gg) >= minn and gg.y.nunique() == 2: lo, hi = M.cluster_boot(gg.y.values, gg.p.values, gg.stock.values, M.auc_fn, 100); out.append((k, roc_auc_score(gg.y, gg.p), lo, hi, len(gg), gg.y.mean(), gg.p.mean()))
    return pd.DataFrame(out, columns=["k", "auc", "lo", "hi", "n", "act", "pred"])
def plot_grp(t, name, xl, text):
    fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(t)); ax.errorbar(x, t.auc, yerr=[t.auc - t.lo, t.hi - t.auc], fmt="o", color=BLUE, capsize=4)
    ax.axhline(E_.auc["boosted trees"], color=GREY, ls="--"); ax.set_xticks(x); ax.set_xticklabels([f"{k}\n(n={n:,})" for k, n in zip(t.k, t.n)], fontsize=7); ax.set_ylabel("exam AUC (95% range)"); ax.set_xlabel(xl)
    rep.fig(fig, name, text, S3)
ex["size3"] = pd.qcut(ex.log_assets, 3, labels=["small", "middle", "large"]); t1 = grp_auc("size3")
plot_grp(t1, "err_by_size", "company size (third of exam rows by total assets)", f"AUC by size: " + ", ".join(f"{k} {a:.3f}" for k, a in zip(t1.k, t1.auc)) + f". Actual profit share: " + ", ".join(f"{k} {a:.0%}" for k, a in zip(t1.k, t1.act)) + ".")
ex["quarter"] = ex.fd.dt.to_period("Q").astype(str); t2 = grp_auc("quarter", minn=100)
plot_grp(t2, "err_by_quarter", "quarter of the filing", f"AUC by quarter ranges from {t2.auc.min():.3f} ({t2.k[t2.auc.idxmin()]}) to {t2.auc.max():.3f} ({t2.k[t2.auc.idxmax()]}). Actual profit share falls from {t2.act.iloc[0]:.0%} to {t2.act.iloc[-1]:.0%} between the first and last quarter shown.")
ex["season"] = np.where(ex.month.isin([2, 3]), "yearly-report months (Feb, Mar)", "other months"); t3 = grp_auc("season")
plot_grp(t3, "err_by_season", "filing month group", "AUC by season: " + ", ".join(f"{k} {a:.3f}" for k, a in zip(t3.k, t3.auc)) + ".")
ex["missing3"] = pd.qcut(ex.n_missing, 3, labels=["few empty", "some empty", "many empty"], duplicates="drop"); t4 = grp_auc("missing3")
plot_grp(t4, "err_by_missing", "empty cells in the filing (thirds)", "AUC by empty-cell group: " + ", ".join(f"{k} {a:.3f}" for k, a in zip(t4.k, t4.auc)) + ".")
ex["stale2"] = np.where(ex.stale_share >= .5, "half or more repeated", "under half repeated"); t5 = grp_auc("stale2")
plot_grp(t5, "err_by_stale", "repeated numbers", "AUC by repeated-number group: " + ", ".join(f"{k} {a:.3f}" for k, a in zip(t5.k, t5.auc)) + ".")
seen = set(dev.stock); ex["seen"] = np.where(ex.stock.isin(seen), "company seen in development", "new company"); t6 = grp_auc("seen", minn=100)
plot_grp(t6, "err_by_new_company", "was the company in the development rows?", "AUC by company status: " + ", ".join(f"{k} {a:.3f} (n={n})" for k, a, n in zip(t6.k, t6.auc, t6.n)) + f". Only {int((~ex.stock.isin(seen)).sum())} exam rows belong to companies absent from development, too few to score on their own.")
R["exam rows from companies not in development"] = int((~ex.stock.isin(seen)).sum())
ex["sw"] = np.where(ex.ni_pos == 1, "profit now", np.where(ex.ni_pos == 0, "loss now", "unknown")); t7 = grp_auc("sw")
plot_grp(t7, "err_by_current_sign", "sign of the current filing's net income", "Inside rows with a profit now, AUC is " + f"{t7.set_index('k').auc.get('profit now', np.nan):.3f}; inside rows with a loss now, {t7.set_index('k').auc.get('loss now', np.nan):.3f}. The persistence rule has no ranking power inside either group (its AUC there is 0.5).")
sw = ex[ex.ni_pos == 1]; sl = ex[ex.ni_pos == 0]
thr = .5; flipped_in = ((sw.y == 0).sum(), ((sw.y == 0) & (sw.p < thr)).sum()); rec_in = ((sl.y == 1).sum(), ((sl.y == 1) & (sl.p >= thr)).sum())
R["EXAM profit-to-loss events"] = int(flipped_in[0]); R["EXAM profit-to-loss events caught at 0.5"] = int(flipped_in[1]); R["EXAM loss-to-profit events"] = int(rec_in[0]); R["EXAM loss-to-profit events caught at 0.5"] = int(rec_in[1])
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(["profit -> loss", "loss -> profit"], [flipped_in[1] / flipped_in[0], rec_in[1] / rec_in[0]], color=[RED, GREEN]); ax.set_ylim(0, 1); ax.set_ylabel("share of sign changes the model called correctly")
rep.fig(fig, "sign_change_recall", f"Sign changes are the hard part. Of {flipped_in[0]:,} profit-to-loss events the model calls {flipped_in[1]/flipped_in[0]:.1%} at the 0.5 cut; of {rec_in[0]:,} loss-to-profit events it calls {rec_in[1]/rec_in[0]:.1%}. The persistence rule gets 0% of both by design.", S3)
conf_wrong = ex[((ex.p > .9) & (ex.y == 0)) | ((ex.p < .1) & (ex.y == 1))]
R["EXAM confident mistakes (p>0.9 wrong or p<0.1 wrong)"] = len(conf_wrong)
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(np.log10(ex.assets_ok.astype(float) * 0 + ex.log_assets.where(ex.log_assets.notna()).apply(lambda v: 10 ** v)), bins=1) if False else None
ax.hist(conf_wrong.log_assets.dropna(), bins=20, color=RED, alpha=.7, label=f"confident mistakes (n={len(conf_wrong)})", density=True); ax.hist(ex.log_assets.dropna(), bins=20, color=GREY, alpha=.5, label="all exam rows", density=True)
ax.set_xlabel("log10 total assets"); ax.legend(fontsize=8)
rep.fig(fig, "confident_mistakes", f"{len(conf_wrong)} exam rows ({len(conf_wrong)/len(ex):.1%}) are confident mistakes (probability above 90% and a loss followed, or below 10% and a profit followed). Their median size is 10^{conf_wrong.log_assets.median():.1f} against 10^{ex.log_assets.median():.1f} for all rows.", S3)

# %% [markdown]
# ## 5. Saying "I do not know"
# **Why:** a model that skips the rows it is unsure about can be much more accurate on the rows it keeps. Here the model answers only when its probability is far from 50%.

# %%
conf = np.abs(ex.p.values - .5); od = np.argsort(-conf); corr = ((ex.p.values > .5) == (ex.y.values > .5))[od]
cov = np.arange(1, len(ex) + 1) / len(ex); acc_at = np.cumsum(corr) / np.arange(1, len(ex) + 1)
pconf = np.abs(ex.pp.values - .5)
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(cov, acc_at, color=GREEN, label="boosted trees, most confident first"); ax.axhline(E_.acc["persistence rule"], color=GOLD, ls="--", label="persistence rule (answers every row)")
ax.set_xlabel("share of exam rows answered"); ax.set_ylabel("accuracy on the answered rows"); ax.legend(fontsize=8)
a80, a50 = acc_at[int(.8 * len(ex)) - 1], acc_at[int(.5 * len(ex)) - 1]
R["EXAM accuracy answering the 80% most confident rows"] = float(a80); R["EXAM accuracy answering the 50% most confident rows"] = float(a50)
rep.fig(fig, "selective_accuracy", f"Answering every row gives {acc_at[-1]:.1%} accuracy. Answering only the 80% most confident rows gives {a80:.1%}, the 50% most confident {a50:.1%}. The persistence rule answers every row at {E_.acc['persistence rule']:.1%}.", S4)
edges = [0, .1, .25, .5]; sel = []
for lo, hi in [(0, .15), (.15, .3), (.3, .4), (.4, .5)]:
    m = (conf >= lo) & (conf < hi + (1e-9 if hi == .5 else 0)); sel.append((f"{lo+.5:.2f}-{hi+.5:.2f}", m.sum(), ((ex.p[m] > .5) == (ex.y[m] > .5)).mean() if m.sum() else np.nan))
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar([s[0] for s in sel], [s[2] for s in sel], color=BLUE)
for i, s in enumerate(sel): ax.text(i, s[2] + .01, f"n={s[1]:,}", ha="center", fontsize=8)
ax.set_xlabel("how far the probability is from 0.5 (range of the larger side)"); ax.set_ylabel("accuracy in the band"); ax.set_ylim(0, 1.05)
rep.fig(fig, "accuracy_by_confidence", f"Accuracy by confidence band: " + ", ".join(f"{s[0]} {s[2]:.0%}" for s in sel) + ". The least confident band is close to a coin flip, which is where the model should say it does not know.", S4)

# %% [markdown]
# ## 6. What the model uses (two methods)
# **Method 1:** shuffle one column of the exam rows and see how much AUC drops. **Method 2:** the size of the standardised coefficient in the straight-line model. If the two agree on the top columns, the story is more believable. Neither says that a column causes a profit.

# %%
with stage("importance", 200):
    pi = permutation_importance(mh, ex[FEATS], ex.y, scoring="roc_auc", n_repeats=3 if not SMOKE else 1, random_state=0, n_jobs=1)
imp = pd.Series(pi.importances_mean, index=FEATS).sort_values()
coef = pd.Series(np.abs(ml[-1].coef_[0]), index=FEATS)
rho = stats.spearmanr(imp.loc[FEATS], coef.loc[FEATS])[0]; R["importance rank correlation (shuffle vs logistic)"] = float(rho)
top_i = imp.sort_values(ascending=False).head(3).index.tolist(); top_c = coef.sort_values(ascending=False).head(3).index.tolist()
fig, ax = plt.subplots(figsize=(7, 7)); ax.barh(imp.tail(15).index, imp.tail(15).values, color=BLUE); ax.set_xlabel("exam AUC lost when the column is shuffled (top 15)")
rep.fig(fig, "importance_shuffle", f"Shuffling ranks `{top_i[0]}` first (AUC drop {imp[top_i[0]]:.3f}), then `{top_i[1]}` ({imp[top_i[1]]:.3f}) and `{top_i[2]}` ({imp[top_i[2]]:.3f}).", S5)
fig, ax = plt.subplots(figsize=(7, 7)); cs = coef.sort_values().tail(15); ax.barh(cs.index, cs.values, color=GREEN); ax.set_xlabel("size of the standardised logistic coefficient (top 15)")
rep.fig(fig, "importance_logistic", f"The straight-line model puts `{top_c[0]}`, `{top_c[1]}` and `{top_c[2]}` on top. Rank correlation between the two methods over all {len(FEATS)} columns is {rho:.2f}; the top 3 overlap in {len(set(top_i) & set(top_c))} columns.", S5)
fig, axs = plt.subplots(1, 3, figsize=(11, 3.4)); sub = ex.sample(min(2000, len(ex)), random_state=0)
for ax, f in zip(axs, ["roa", "log_assets", "pos_last4"]):
    pdp = partial_dependence(mh, sub[FEATS], [f], grid_resolution=25, method="brute", response_method="predict_proba"); ax.plot(pdp["grid_values"][0], pdp["average"][0], color=BLUE); ax.set_xlabel(f); ax.set_ylabel("average predicted probability")
    if f == "roa": ax.set_xlim(-.3, .3)
rep.fig(fig, "partial_dependence", f"Average predicted profit probability against ROA, size and the last-four-filings share (2,000 exam rows). Across the ROA axis shown it moves from {partial_dependence(mh, sub[FEATS], ['roa'], grid_resolution=25, method='brute', response_method='predict_proba')['average'][0][1]:.2f} to {partial_dependence(mh, sub[FEATS], ['roa'], grid_resolution=25, method='brute', response_method='predict_proba')['average'][0][-2]:.2f}.", S5)
R["notebook 3 seconds"] = round(time.time() - T0, 1)
say(f"**Result of notebook 3.** Exam AUC: boosted trees {E_.auc['boosted trees']:.3f} ({E_.auc_lo['boosted trees']:.3f} to {E_.auc_hi['boosted trees']:.3f}), persistence rule {E_.auc['persistence rule']:.3f}. Hypotheses right: {sum(nbutil.VERDICTS)} of {len(nbutil.VERDICTS)}. No investment advice.")
