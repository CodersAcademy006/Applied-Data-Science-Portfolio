# %% [markdown]
# # Stack Overflow Developer Survey, part 3: the sealed exam, honest ranges, and what the models learned
#
# The 20% of people set aside in part 1 are opened **once**, here. Every choice (features, settings, outlier policy, whether to weight) was fixed in part 2 on dev rows only. Nothing below changes a choice; it only reports.
#
# **Plan**
# 1. Fit the final salary model on all dev rows, score it on the exam against the napkin rules, with ranges from 200 bootstrap redraws.
# 2. Where does it miss? By country size, experience and work setup.
# 3. Do the promised 80% ranges hold on people the models never saw?
# 4. Open the model with two methods that can disagree: permutation importance and SHAP. Add hand-made partial dependence.
# 5. The same exam for job satisfaction.
#
# **Words I use**
# * **Bootstrap range**: redraw the exam people with replacement 200 times, recompute the score each time, and report the middle 95%. It shows how much the score would wobble with a different set of people.
# * **Permutation importance**: shuffle one column and see how much worse the model gets. A big drop means the model leaned on that column.
# * **SHAP**: splits each single prediction into a contribution from every column, adding up to the prediction. Averaging the size of those pieces gives another importance ranking.
# * **Partial dependence**: set one column to each value on a grid for everybody, predict, and average. It shows the model's average response to that column.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, features as F, models as M, survey as S
import shap
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report("/tmp/so_smoke" if D.SMOKE else PROJ); SEED = 42; REPS = 200
SEC = "03 Final exam and interpretation"
pct = lambda x: f"{100 * x:.0f}%"
with stage("load", 600): raw, d = D.load_prepared()
t_all, _ = D.pay_table(d); t_all["outlier"] = D.country_outlier_flag(t_all)
dev, exam = D.split(t_all); dev = dev.reset_index(drop=True); exam = exam.reset_index(drop=True)
vocab = F.make_vocab(dev); X, Xe = F.build(dev, vocab), F.build(exam, vocab); y, ye = dev.ly.values, exam.ly.values; c, ce = dev.country.values, exam.country.values
FINAL = rep.res.get("final salary params", {}) or {}; POLICY = rep.res.get("outlier training policy chosen", "keep all"); USE_W = bool(rep.res.get("train with answer-weights", False))
print(f"dev {len(dev):,}, exam {len(exam):,}; choices from part 2: params={FINAL}, outlier policy={POLICY}, answer-weights={USE_W}")
assert not set(dev.resp) & set(exam.resp)

# %% [markdown]
# ## 1. The exam, opened once
# **Why:** all choices came from part 2. The cell below fits on dev, predicts the exam, and is never re-run with changes.

# %%
def fit_final(Xd, yd, cd, flags, w=None):
    keep = ~flags if POLICY == "drop flagged" else np.ones(len(yd), bool)
    est = M.lgbm(objective="huber", alpha=0.6, **FINAL) if POLICY == "Huber loss" else M.lgbm(**FINAL)
    return M.WithCountry(est, "eb").fit(Xd[keep], yd[keep], cd[keep], None if w is None else w[keep])
wv = None
if USE_W:
    emp = d[d.employed & ~D.is_exam(d.resp.values)]; _, _, _, w_all = S.response_model(emp); wv = w_all.reindex(dev["resp"].map(dict(zip(emp.resp, emp.index))).values).fillna(1.0).values
with stage("final fit", 600): mdl = fit_final(X, y, c, dev.outlier.values, wv)
p_model = mdl.predict(Xe, ce)
dev["expb"] = pd.cut(dev.exp, [-1, 3, 8, 15, 60], labels=["0-3", "4-8", "9-15", "16+"]).astype(str); exam["expb"] = pd.cut(exam.exp, [-1, 3, 8, 15, 60], labels=["0-3", "4-8", "9-15", "16+"]).astype(str)
p_med = np.full(len(exam), np.median(y)); p_rule = M.rule_predict(dev, exam, ["country", "expb"]); p_cty = M.rule_predict(dev, exam, ["country"])
rg = M.WithCountry(M.ridge(), "eb").fit(X, y, c); p_ridge = rg.predict(Xe, ce)
P = {"overall median": p_med, "country median": p_cty, "country + experience rule": p_rule, "linear model (ridge)": p_ridge, "final model (trees)": p_model}
SC = pd.DataFrame({k: M.scores(ye, v) for k, v in P.items()}).T; display(SC.round(3))
N = len(ye); ci_mae = {k: M.boot_ci(lambda i, v=v: np.abs(ye[i] - v[i]).mean(), N, REPS) for k, v in P.items()}
ci_pct = {k: M.boot_ci(lambda i, v=v: (np.exp(np.median(np.abs(ye[i] - v[i]))) - 1) * 100, N, REPS) for k, v in P.items()}
ci_r2 = {k: M.boot_ci(lambda i, v=v: M.scores(ye[i], v[i])["r2"], N, REPS) for k, v in P.items()}
best_base = SC.loc[["overall median", "country median", "country + experience rule"]].mae_log.idxmin()
ci_diff = M.boot_ci(lambda i: np.abs(ye[i] - P[best_base][i]).mean() - np.abs(ye[i] - p_model[i]).mean(), N, REPS)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained"); ks = list(P)
axs[0].barh(ks[::-1], [SC.mae_log[k] for k in ks[::-1]], xerr=[[max(SC.mae_log[k] - ci_mae[k][0], 0) for k in ks[::-1]], [max(ci_mae[k][1] - SC.mae_log[k], 0) for k in ks[::-1]]], color="#4c72b0", capsize=3); axs[0].set_xlabel("average miss in log pay (95% bootstrap range)")
axs[1].barh(ks[::-1], [SC.typical_pct_off[k] for k in ks[::-1]], xerr=[[max(SC.typical_pct_off[k] - ci_pct[k][0], 0) for k in ks[::-1]], [max(ci_pct[k][1] - SC.typical_pct_off[k], 0) for k in ks[::-1]]], color="#55a868", capsize=3); axs[1].set_xlabel("typical percent off")
fm = "final model (trees)"
rep.fig(fig, "exam_scores", f"On {N:,} sealed exam people the final model has a typical miss of {SC.typical_pct_off[fm]:.0f}% (range {ci_pct[fm][0]:.0f}% to {ci_pct[fm][1]:.0f}%) and R2 {SC.r2[fm]:.2f} ({ci_r2[fm][0]:.2f} to {ci_r2[fm][1]:.2f}). The best napkin rule ('{best_base}') misses by {SC.typical_pct_off[best_base]:.0f}%. The model's gain over it is {ci_diff[0]:.3f} to {ci_diff[1]:.3f} log points ({'the range excludes zero' if ci_diff[0] > 0 else 'the range includes zero, so the gain is not clearly real'}).", SEC)
for k, v in {"EXAM typical % off": SC.typical_pct_off[fm], "EXAM R2": SC.r2[fm], "EXAM R2 low": ci_r2[fm][0], "EXAM R2 high": ci_r2[fm][1], "EXAM best napkin rule": best_base, "EXAM napkin typical % off": SC.typical_pct_off[best_base], "EXAM gain over napkin low": ci_diff[0], "EXAM gain over napkin high": ci_diff[1], "EXAM rows (salary)": N}.items(): rep.result(k, v)

# %%
fig, ax = plt.subplots(figsize=(6.2, 5.6)); ax.hexbin(np.exp(p_model), np.exp(ye), gridsize=40, bins="log", xscale="log", yscale="log", cmap="Blues", mincnt=1)
lim = [np.exp(min(ye.min(), p_model.min())), np.exp(max(ye.max(), p_model.max()))]; ax.plot(lim, lim, "r--", lw=1); ax.set_xlabel("predicted yearly pay, USD"); ax.set_ylabel("actual yearly pay, USD"); ax.set_title("Exam: predicted against actual")
slope = np.polyfit(p_model, ye, 1)[0]
rep.fig(fig, "exam_pred_vs_actual", f"The cloud follows the red line but is wide: {pct(SC.within_25pct[fm])} of exam people are within 25% of the prediction. The fitted slope of actual on predicted log pay is {slope:.2f} ({'below 1: the model is over-confident at the extremes' if slope < .95 else 'above 1: the model is too cautious at the extremes' if slope > 1.05 else 'close to 1: no sign of compression'}).", SEC)
rep.result("EXAM calibration slope", float(slope))

# %%
res_ = ye - p_model; fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(res_, bins=60, color="#4c72b0", density=True); xs = np.linspace(res_.min(), res_.max(), 200); ax.plot(xs, stats.norm.pdf(xs, res_.mean(), res_.std()), "r-", lw=1, label="bell curve with same spread")
ax.set_xlabel("actual minus predicted log pay"); ax.legend(); ax.set_title("Exam residuals")
rep.fig(fig, "exam_residuals", f"Residuals centre at {res_.mean():+.3f} with spread {res_.std():.2f}; skew {stats.skew(res_):.2f} and excess kurtosis {stats.kurtosis(res_):.1f} mean {'long tails: a few people are far from the prediction' if stats.kurtosis(res_) > 1 else 'tails close to a bell curve'}. The worst {int((np.abs(res_) > 1).sum())} people ({pct((np.abs(res_) > 1).mean())}) are off by a factor of 2.7 or more.", SEC)

# %%
cs_ = ce.copy(); cnt = dev.country.value_counts(); bk = pd.cut(pd.Series(ce).map(cnt).fillna(0).values, [-1, 9, 29, 99, 10**6], labels=["unseen or under 10", "10-29", "30-99", "100+"])
E_ = pd.DataFrame({"b": bk, "model": np.abs(res_), "rule": np.abs(ye - p_rule)}); gb = E_.groupby("b", observed=True).agg(model=("model", "mean"), rule=("rule", "mean"), n=("model", "size"), sd=("model", "std")); gb = gb[gb.n >= 15]; gb["se"] = gb.sd / np.sqrt(gb.n)
fig, ax = plt.subplots(figsize=(8, 3.6)); x = np.arange(len(gb)); ax.bar(x - .2, gb.model, .4, yerr=1.96 * gb.se, color="#4c72b0", label="final model", capsize=3); ax.bar(x + .2, gb.rule, .4, color="#bbb", label="napkin rule")
ax.set_xticks(x); ax.set_xticklabels([f"{b}\n(n={n})" for b, n in zip(gb.index, gb.n)]); ax.set_ylabel("average miss, log pay"); ax.legend(); ax.set_title("Exam error by country size (people in the country in dev)")
rep.fig(fig, "exam_by_country_size", f"The model misses by {gb.model.iloc[0]:.2f} for '{gb.index[0]}' countries and {gb.model.iloc[-1]:.2f} for '{gb.index[-1]}' ones. It beats the napkin rule in {int((gb.model < gb.rule).sum())} of {len(gb)} size groups (groups under 15 exam people left out).", SEC)

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
ex2 = exam.assign(err=np.abs(res_), signed=res_)
for ax, col, title in zip(axs, ["expb", "workset", "icpm"], ["Experience (years of work)", "Work setting", "Role level"]):
    gm = ex2.groupby(col).agg(m=("err", "mean"), s=("err", "sem"), n=("err", "size"), b=("signed", "mean")); gm = gm[gm.n >= 20]
    ax.errorbar(range(len(gm)), gm.m, yerr=1.96 * gm.s, fmt="o", color="#4c72b0", label="average miss"); ax.plot(range(len(gm)), gm.b, "s", color="#c44e52", label="average signed error"); ax.set_xticks(range(len(gm))); ax.set_xticklabels(gm.index, rotation=25); ax.set_title(title); ax.axhline(0, color="k", lw=.6)
axs[0].legend(fontsize=7); axs[0].set_ylabel("log pay")
gm0 = ex2.groupby("expb").err.agg(["mean", "size"]); gm0 = gm0[gm0["size"] >= 20]
rep.fig(fig, "exam_by_group", f"By experience, the miss runs from {gm0['mean'].min():.2f} ('{gm0['mean'].idxmin()}') to {gm0['mean'].max():.2f} ('{gm0['mean'].idxmax()}'). Red squares are signed errors: where they sit away from zero, the model is biased for that group (positive = actual pay above prediction).", SEC)

# %% [markdown]
# ## 2. Ranges that keep their promise
# **Why:** a number with no range is a false promise. I fit the 10th and 90th percentile models on 75% of dev, widen them using the other 25% (conformal calibration), and test the promised range on the exam people. I also try five promise levels to check the whole calibration curve.

# %%
perm = np.random.RandomState(SEED).permutation(len(dev)); itr, ical = perm[: int(.75 * len(dev))], perm[int(.75 * len(dev)):]
def profile(yrs, country):
    r = X.median().copy(); r["yrs"] = yrs; r["exp"] = yrs; r["age_mid"] = 22 + yrs; return r, country
topc = dev.country.value_counts().head(4).index.tolist(); prof = [(yv, ct) for ct in topc for yv in (3, 10, 20)]
Xp = pd.DataFrame([profile(a, b)[0] for a, b in prof]); cp = np.array([b for a, b in prof])
Xall = pd.concat([Xe, Xp], ignore_index=True); call = np.r_[ce, cp]; cov = []; keep80 = None
with stage("cqr", 900):
    for a in [.5, .4, .3, .2, .1]:
        (l, h), (l2, h2), q = M.cqr(X.iloc[itr], y[itr], c[itr], X.iloc[ical], y[ical], c[ical], Xall, call, alpha=a)
        ins_raw = (ye >= l[:N]) & (ye <= h[:N]); ins = (ye >= l2[:N]) & (ye <= h2[:N]); cov.append((1 - a, ins_raw.mean(), ins.mean(), S.wilson(int(ins.sum()), N), np.median(np.exp(h2[:N] - l2[:N])), q))
        if np.isclose(a, .2): keep80 = (l2, h2, ins, l, h)
C = pd.DataFrame(cov, columns=["nominal", "raw", "conf", "wil", "factor", "widen"])
fig, ax = plt.subplots(figsize=(5.8, 5.4)); ax.plot([.4, 1], [.4, 1], "k--", lw=1, label="perfect"); ax.plot(C.nominal, C.raw, "o-", color="#c44e52", label="raw quantile models")
ax.errorbar(C.nominal, C.conf, yerr=[[max(c_ - w[0], 0) for c_, w in zip(C.conf, C.wil)], [max(w[1] - c_, 0) for c_, w in zip(C.conf, C.wil)]], fmt="o-", color="#4c72b0", label="after widening (95% range)", capsize=3)
ax.set_xlabel("range promised"); ax.set_ylabel("share of exam people inside"); ax.legend(); ax.set_title("Exam: do the ranges keep their promise?")
r8 = C[np.isclose(C.nominal, .8)].iloc[0]
rep.fig(fig, "exam_range_calibration", f"A promised 80% range contains {pct(r8.conf)} of exam people after widening (95% range {pct(r8.wil[0])} to {pct(r8.wil[1])}) and {pct(r8.raw)} before. Across the five promise levels the largest gap between promise and result is {np.abs(C.nominal - C.conf).max():.2f}. The typical 80% range has a high end {r8.factor:.1f} times its low end.", SEC)
rep.result("EXAM 80% range coverage (widened)", float(r8.conf)); rep.result("EXAM 80% range coverage (raw)", float(r8.raw)); rep.result("EXAM 80% range high/low factor", float(r8.factor))

# %%
l2, h2, ins, l_raw, h_raw = keep80
gb2 = pd.DataFrame({"b": bk, "in": ins}).groupby("b", observed=True).agg(rate=("in", "mean"), n=("in", "size")); gb2 = gb2[gb2.n >= 15]
gb2["lo"] = [S.wilson(int(r * n_), n_)[0] for r, n_ in zip(gb2.rate, gb2.n)]; gb2["hi"] = [S.wilson(int(r * n_), n_)[1] for r, n_ in zip(gb2.rate, gb2.n)]
fig, ax = plt.subplots(figsize=(7.5, 3.6)); ax.bar(gb2.index, gb2.rate, yerr=[np.clip(gb2.rate - gb2.lo, 0, None), np.clip(gb2.hi - gb2.rate, 0, None)], color="#4c72b0", capsize=4); ax.axhline(.8, color="k", ls="--", lw=1); ax.set_ylim(0, 1.05); ax.set_ylabel("share inside the 80% range"); ax.set_title("Exam: 80% range coverage by country size")
off = gb2[(gb2.lo > .8) | (gb2.hi < .8)]
rep.fig(fig, "exam_range_by_country", f"Coverage runs from {pct(gb2.rate.min())} ('{gb2.rate.idxmin()}') to {pct(gb2.rate.max())} ('{gb2.rate.idxmax()}'). {'Every group is consistent with 80% within its range.' if off.empty else 'Groups whose range excludes 80%: ' + ', '.join(off.index.astype(str)) + '. A single overall coverage figure hides this.'}", SEC)

# %%
mid = mdl.predict(Xp, cp); lo_p, hi_p = l2[N:], h2[N:]; lab = [f"{b}, {a} yrs" for a, b in prof]
fig, ax = plt.subplots(figsize=(9, 4.8)); yy = np.arange(len(prof))[::-1]
ax.hlines(yy, np.exp(lo_p), np.exp(hi_p), color="#6baed6", lw=6); ax.plot(np.exp(mid), yy, "o", color="#08519c"); ax.set_xscale("log"); ax.set_yticks(yy); ax.set_yticklabels(lab, fontsize=8); ax.set_xlabel("yearly pay, USD (dot = model's estimate, bar = 80% range)"); ax.set_title("What the model says for typical profiles")
a_, b_ = prof[0], prof[2]; ww = np.exp(hi_p - lo_p)
rep.fig(fig, "profile_ranges", f"For {a_[1]} with {a_[0]} years the estimate is {np.exp(mid[0]):,.0f} dollars with an 80% range of {np.exp(lo_p[0]):,.0f} to {np.exp(hi_p[0]):,.0f}; at {b_[0]} years it is {np.exp(mid[2]):,.0f} ({np.exp(lo_p[2]):,.0f} to {np.exp(hi_p[2]):,.0f}). The ranges are {ww.min():.1f} to {ww.max():.1f} times wide (high end over low end): the honest answer to 'what will I earn' is a range, not a point.", SEC)

# %% [markdown]
# ## 3. What did the model learn?
# **Why:** two importance methods answer slightly different questions. Permutation importance asks "how much worse is the model without this column's information?". SHAP asks "how much does this column push the average prediction?". If they rank columns similarly I trust the ranking more. Both run on a sample of at most 2,000 exam people.

# %%
ns = min(2000, N); si = np.random.RandomState(SEED).choice(N, ns, replace=False); Xs_, cs2, ys_ = Xe.iloc[si].reset_index(drop=True), ce[si], ye[si]
def pred_df(Z): return mdl.predict(Z.drop(columns="country"), Z["country"].values)
Zp = Xs_.assign(country=cs2)
with stage("permutation", 600): pi = M.perm_importance(pred_df, Zp, ys_, list(Zp.columns), reps=3)
pi_top = pi.head(14)
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.barh([i[:26] for i in pi_top.index[::-1]], pi_top["mean"][::-1], xerr=pi_top["std"][::-1], color="#4c72b0", capsize=2); ax.set_xlabel("rise in squared error when shuffled"); ax.set_title("Permutation importance (exam sample)")
rep.fig(fig, "perm_importance", f"Shuffling '{pi_top.index[0]}' hurts most (error rises {pi_top['mean'].iloc[0]:.3f}), then '{pi_top.index[1]}' ({pi_top['mean'].iloc[1]:.3f}) and '{pi_top.index[2]}' ({pi_top['mean'].iloc[2]:.3f}). {int((pi['mean'] <= pi['std']).sum())} of {len(pi)} columns change the error by no more than their own shuffle noise.", SEC)

# %%
Xf = mdl._x(Xs_, cs2, False)[mdl.cols_]; expl = shap.TreeExplainer(mdl.est); sv = expl.shap_values(Xf)
ms = pd.Series(np.abs(sv).mean(0), index=Xf.columns).sort_values(ascending=False); top = ms.head(14)
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.barh([i[:26] for i in top.index[::-1]], top.values[::-1], color="#55a868"); ax.set_xlabel("average size of the push on log pay"); ax.set_title("SHAP importance (exam sample)")
rep.fig(fig, "shap_importance", f"The three columns pushing predictions hardest are '{top.index[0]}' ({top.iloc[0]:.3f}), '{top.index[1]}' ({top.iloc[1]:.3f}) and '{top.index[2]}' ({top.iloc[2]:.3f}) in log-pay units. Together the top 3 account for {pct(top.iloc[:3].sum() / ms.sum())} of all push.", SEC)
plt.figure(figsize=(8, 5.2)); shap.summary_plot(sv, Xf, max_display=12, show=False, plot_size=None); fig = plt.gcf(); plt.title("SHAP: direction and size per person")
rep.fig(fig, "shap_beeswarm", f"Each dot is one person. For '{top.index[0]}' the dots spread over about {np.ptp(sv[:, list(Xf.columns).index(top.index[0])]):.2f} log points between the lowest and highest push, which is {np.exp(np.ptp(sv[:, list(Xf.columns).index(top.index[0])])):.1f} times in pay. Colour shows the column's own value, so red dots on the right mean 'high value, pushes pay up'.", SEC)

# %%
common = [c_ for c_ in pi.index if c_ in ms.index]; rk = pd.DataFrame({"perm": pi.loc[common, "mean"].rank(ascending=False), "shap": ms[common].rank(ascending=False)}); rho = stats.spearmanr(rk.perm, rk.shap)[0]
topn = lambda s, k=10: set(s.sort_values().head(k).index)
overlap = len(topn(rk.perm) & topn(rk.shap))
fig, ax = plt.subplots(figsize=(5.8, 5.4)); ax.scatter(rk.perm, rk.shap, s=14, color="#8172b2"); mx = rk.values.max(); ax.plot([0, mx], [0, mx], "k--", lw=1)
for k_, nm in enumerate(rk.sort_values("perm").head(5).sort_values("shap").index): ax.annotate(nm, (rk.perm[nm], rk.shap[nm]), xytext=(0.6, 0.06 + 0.055 * k_), textcoords="axes fraction", fontsize=7, arrowprops=dict(arrowstyle="-", color="#999", lw=0.6))
ax.set_xlabel("rank by permutation importance (1 = most)"); ax.set_ylabel("rank by SHAP importance"); ax.set_title("Do the two methods agree?")
rep.fig(fig, "importance_agreement", f"The two rankings agree with rank correlation {rho:.2f} over {len(rk)} columns, and {overlap} of their top 10 are shared. {'They agree well, so the main drivers are safe to report.' if rho > .8 else 'The agreement is only moderate, so report the main drivers cautiously; correlated columns share credit differently in the two methods.'}", SEC)
rep.result("importance rank agreement (Spearman)", float(rho)); rep.result("top driver (SHAP)", top.index[0])

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6), layout="constrained"); Xg = Xs_.copy(); Xg["country_dummy"] = 0
def pdp_curve(col, grid):
    return M.pdp(lambda Z: mdl.predict(Z, cs2), Xs_, col, grid)
pd_out = {}
for ax, col, title, mult in zip(axs, ["yrs", "org_log", "edu"], ["Years coding", "Company size (log employees)", "Education rank (1 to 7)"], [1, 1, 1]):
    g = np.linspace(Xs_[col].quantile(.02), Xs_[col].quantile(.98), 12); v = pdp_curve(col, g); pd_out[col] = (g, v)
    ax.plot(g, np.exp(v - v[0]), "o-", color="#4c72b0"); ax.set_title(title); ax.set_ylabel("pay relative to the lowest grid value")
gy, vy = pd_out["yrs"]; go, vo = pd_out["org_log"]; ge, ve = pd_out["edu"]
rep.fig(fig, "pdp_basics", f"Holding everything else as it is, going from {gy[0]:.0f} to {gy[-1]:.0f} years of coding multiplies predicted pay by {np.exp(vy[-1] - vy[0]):.2f}; the biggest single-step gain is between {gy[int(np.argmax(np.diff(vy)))]:.0f} and {gy[int(np.argmax(np.diff(vy))) + 1]:.0f} years. Company size changes it by a factor of {np.exp(vo[-1] - vo[0]):.2f} and education rank by {np.exp(ve[-1] - ve[0]):.2f}. These are hand-built averages, so they inherit the model's blind spots.", SEC)

# %%
sh = M.Shrunk("eb").fit(c, y); tb = pd.DataFrame({"eff": sh.table - sh.mu, "n": sh.n}); tb = tb[tb.n >= 20].sort_values("eff")
sel = pd.concat([tb.head(8), tb.tail(8)]) if len(tb) >= 16 else tb
fig, ax = plt.subplots(figsize=(8, 5.4)); ax.barh([f"{i} (n={int(n_)})" for i, n_ in zip(sel.index, sel.n)], np.exp(sel.eff), color=["#c44e52" if v < 0 else "#4c72b0" for v in sel.eff]); ax.axvline(1, color="k", lw=.8); ax.set_xlabel("pay relative to the overall average, shrunk (countries with 20+ dev people)"); ax.set_title("Country effects after shrinkage")
rep.fig(fig, "country_effects", f"Among countries with 20+ people, {tb.index[-1]} sits {np.exp(tb.eff.iloc[-1]):.1f} times the overall average and {tb.index[0]} {np.exp(tb.eff.iloc[0]):.2f} times, a ratio of {np.exp(tb.eff.iloc[-1] - tb.eff.iloc[0]):.0f} between the top and the bottom of {len(tb)} countries. Shrinkage changes these countries' averages by {np.abs(sh.table.reindex(tb.index) - pd.Series(y).groupby(c).mean().reindex(tb.index)).mean():.3f} log points on average.", SEC)

# %%
lc_ = [c_ for c_ in Xs_.columns if c_.startswith("lang_") and Xs_[c_].notna().sum() > 100][:40]; prev = Xs_[lc_].mean().sort_values(ascending=False).head(10).index
rows = []
for lg in prev:
    ans = Xs_[lg].notna().values; Z0 = Xs_[ans].copy(); Z0[lg] = 0; Z1 = Z0.copy(); Z1[lg] = 1; cz = cs2[ans]
    adj = float(np.mean(mdl.predict(Z1, cz) - mdl.predict(Z0, cz)))
    dd = dev[dev[lg].notna()]; dd = dd.assign(cc=dd.ly - dd.groupby("country").ly.transform("mean")); rw = float(dd[dd[lg] == 1].cc.mean() - dd[dd[lg] == 0].cc.mean())
    rows.append((D.LABELS[lg].split(" (")[0], rw, adj))
LP = pd.DataFrame(rows, columns=["lang", "gap", "model"]).sort_values("gap")
fig, ax = plt.subplots(figsize=(8.2, 4.4)); yy = np.arange(len(LP)); ax.barh(yy + .2, LP.gap, .4, color="#bbb", label="simple gap inside country (dev)"); ax.barh(yy - .2, LP.model, .4, color="#4c72b0", label="model: switch the language on"); ax.axvline(0, color="k", lw=.8)
ax.set_yticks(yy); ax.set_yticklabels(LP.lang); ax.legend(fontsize=7); ax.set_xlabel("effect on log pay"); ax.set_title("Language effects: simple gap and model-adjusted")
sh_ = float(np.median(np.abs(LP.model) / np.abs(LP.gap).clip(lower=1e-3)))
rep.fig(fig, "language_effects_model", f"Switching a language on moves predicted pay by at most {np.exp(LP.model.abs().max()) - 1:.1%}; the model-adjusted effects are typically {pct(min(sh_, 9.99))} of the simple within-country gaps. {'Languages are weak signals once experience, country and role are known.' if LP.model.abs().max() < .05 else 'At least one language still matters to the model after the other columns.'} They are correlated with each other, so no single language should be read as a raise.", SEC)
rep.result("largest single-language effect on predicted pay %", float(100 * (np.exp(LP.model.abs().max()) - 1)))

# %% [markdown]
# ## 4. Job satisfaction: the same exam
# **Why:** satisfaction models were compared in part 2 (dev only). Here the sealed satisfaction people (same ResponseId rule) are scored once. For relative pay on exam people, expected pay comes from the salary model fitted on dev.

# %%
pay_ref_exam = pd.Series(p_model, index=exam.resp.values)
oof_pay = pd.read_csv(D.DATA / ("salary_oof_sample.csv" if D.SMOKE else "salary_oof.csv")).set_index("resp").oof
sat_dev = F.sat_frame(d[d.jobsat.notna() & ~D.is_exam(d.resp.values)], oof_pay); sat_ex = F.sat_frame(d[d.jobsat.notna() & D.is_exam(d.resp.values)], pay_ref_exam)
vs = F.make_vocab(sat_dev); Xsd, Xse = F.sat_matrix(sat_dev, vs), F.sat_matrix(sat_ex, vs); ysd, yse = sat_dev.jobsat.values, sat_ex.jobsat.values; csd, cse = sat_dev.country.values, sat_ex.country.values
sat_est = lambda: M.lgbm(num_leaves=7, learning_rate=0.03, n_estimators=250, min_child_samples=40)
sm_tree = M.WithCountry(sat_est(), "eb").fit(Xsd, ysd, csd); sm_ridge = M.WithCountry(M.ridge(), "eb").fit(Xsd, ysd, csd)
g_ws = sat_dev.groupby("workset").jobsat.mean()
SP = {"overall mean": np.full(len(yse), ysd.mean()), "mean by work setting": sat_ex.workset.map(g_ws).fillna(ysd.mean()).values, "ridge": sm_ridge.predict(Xse, cse), "trees": sm_tree.predict(Xse, cse)}
def ss(y_, p_): return {"mae": float(np.mean(np.abs(y_ - p_))), "r2": float(1 - np.sum((y_ - p_) ** 2) / np.sum((y_ - y_.mean()) ** 2)), "rho": float(stats.spearmanr(y_, p_)[0]) if np.std(p_) > 0 else 0.0}
NS = len(yse); SS = pd.DataFrame({k: ss(yse, v) for k, v in SP.items()}).T; display(SS.round(3))
cis = {k: {m: M.boot_ci(lambda i, v=v, m=m: ss(yse[i], v[i])[m], NS, REPS) for m in ("mae", "r2", "rho")} for k, v in SP.items()}
fig, axs = plt.subplots(1, 3, figsize=(13, 3.4), layout="constrained")
for ax, m, ttl in zip(axs, ["mae", "r2", "rho"], ["average miss (points of 10)", "R2", "rank correlation"]):
    ax.barh(list(SP)[::-1], [SS[m][k] for k in list(SP)[::-1]], xerr=[[max(SS[m][k] - cis[k][m][0], 0) for k in list(SP)[::-1]], [max(cis[k][m][1] - SS[m][k], 0) for k in list(SP)[::-1]]], color="#8172b2", capsize=3); ax.set_xlabel(ttl)
axs[0].set_xlim(SS.mae.min() * .9, SS.mae.max() * 1.05); fig.suptitle("Exam: predicting job satisfaction (95% bootstrap ranges)")
rep.fig(fig, "exam_satisfaction", f"On {NS:,} sealed people the trees explain {pct(max(SS.r2['trees'], 0))} of the spread in satisfaction (R2 {SS.r2['trees']:.3f}, range {cis['trees']['r2'][0]:.3f} to {cis['trees']['r2'][1]:.3f}) with rank correlation {SS.rho['trees']:.2f}. The miss is {SS.mae['trees']:.2f} points against {SS.mae['overall mean']:.2f} for the overall mean; {'the R2 range excludes zero, so there is real but small signal' if cis['trees']['r2'][0] > 0 else 'the R2 range includes zero, so signal is not clearly real'}.", SEC)
rep.result("EXAM satisfaction R2 (trees)", float(SS.r2["trees"])); rep.result("EXAM satisfaction R2 low", cis["trees"]["r2"][0]); rep.result("EXAM satisfaction R2 high", cis["trees"]["r2"][1]); rep.result("EXAM satisfaction rank corr", float(SS.rho["trees"])); rep.result("EXAM rows (satisfaction)", NS)

# %%
dec = pd.qcut(pd.Series(SP["trees"]).rank(method="first"), 10, labels=False); ca = pd.DataFrame({"p": SP["trees"], "a": yse, "d": dec}).groupby("d").agg(p=("p", "mean"), a=("a", "mean"), s=("a", "sem"))
fig, ax = plt.subplots(figsize=(5.8, 5.2)); ax.errorbar(ca.p, ca.a, yerr=1.96 * ca.s, fmt="o-", color="#8172b2"); lim = [min(ca.p.min(), ca.a.min()) - .1, max(ca.p.max(), ca.a.max()) + .1]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("predicted satisfaction (deciles)"); ax.set_ylabel("actual mean satisfaction"); ax.set_title("Exam: does a higher prediction mean a happier person?")
rep.fig(fig, "exam_satisfaction_calibration", f"The ten prediction groups span only {ca.p.max() - ca.p.min():.2f} points of predicted satisfaction but {ca.a.max() - ca.a.min():.2f} points of actual; the happiest-predicted tenth scores {ca.a.iloc[-1]:.2f} and the least happy {ca.a.iloc[0]:.2f}. {'Ordering works but the model is too cautious: real differences are bigger than predicted.' if (ca.a.max() - ca.a.min()) > (ca.p.max() - ca.p.min()) * 1.2 else 'Predictions and outcomes spread about equally.'}", SEC)

# %%
Zs = Xse.assign(country=cse)
def pred_sat(Z): return sm_tree.predict(Z.drop(columns="country"), Z["country"].values)
sub = np.random.RandomState(SEED).choice(len(Zs), min(2000, len(Zs)), replace=False); Zs = Zs.iloc[sub].reset_index(drop=True); ys2 = yse[sub]
pis = M.perm_importance(pred_sat, Zs, ys2, list(Zs.columns), reps=3); tp = pis.head(12)
fig, ax = plt.subplots(figsize=(8, 4.6)); ax.barh([i[:26] for i in tp.index[::-1]], tp["mean"][::-1], xerr=tp["std"][::-1], color="#8172b2", capsize=2); ax.set_xlabel("rise in squared error when shuffled"); ax.set_title("What the satisfaction model relies on")
rep.fig(fig, "sat_perm_importance", f"The satisfaction model leans on '{tp.index[0]}', '{tp.index[1]}' and '{tp.index[2]}' (error rises {tp['mean'].iloc[0]:.3f}, {tp['mean'].iloc[1]:.3f}, {tp['mean'].iloc[2]:.3f}). {int((pis['mean'] <= pis['std']).sum())} of {len(pis)} columns are within shuffle noise, {'so most columns carry nothing this model can use.' if (pis['mean'] <= pis['std']).mean() > .5 else 'so most columns carry some signal.'}", SEC)

# %%
Xf2 = sm_tree._x(Xse.iloc[sub].reset_index(drop=True), cse[sub], False)[sm_tree.cols_]; sv2 = shap.TreeExplainer(sm_tree.est).shap_values(Xf2); ms2 = pd.Series(np.abs(sv2).mean(0), index=Xf2.columns).sort_values(ascending=False)
plt.figure(figsize=(8, 5)); shap.summary_plot(sv2, Xf2, max_display=10, show=False, plot_size=None); fig = plt.gcf(); plt.title("SHAP for job satisfaction")
agree = len(set(tp.index[:6]) & set(ms2.index[:6]))
rep.fig(fig, "sat_shap", f"By SHAP the biggest pushes come from '{ms2.index[0]}', '{ms2.index[1]}' and '{ms2.index[2]}' (about {ms2.iloc[0]:.2f}, {ms2.iloc[1]:.2f}, {ms2.iloc[2]:.2f} points of satisfaction). {agree} of the top 6 are also in the permutation top 6, so the two methods {'agree' if agree >= 4 else 'only partly agree'}.", SEC)

# %%
fig, axs = plt.subplots(1, 4, figsize=(14, 3.4), sharey=True); out = {}
for ax, col, ttl in zip(axs, ["yrs", "rel_pay", "ai_sent", "org_log"], ["Years coding", "Pay relative to expected (log points)", "AI sentiment (-2 to 2)", "Company size (log)"]):
    sam = Xse.iloc[sub].reset_index(drop=True); vals = sam[col].dropna()
    g = np.linspace(vals.quantile(.03), vals.quantile(.97), 10); v = M.pdp(lambda Z: sm_tree.predict(Z, cse[sub]), sam, col, g); out[col] = (g, v)
    ax.plot(g, v, "o-", color="#8172b2"); ax.set_title(ttl, fontsize=9)
axs[0].set_ylabel("predicted satisfaction")
rg_ = {k: v[1].max() - v[1].min() for k, v in out.items()}; kk = max(rg_, key=rg_.get)
rep.fig(fig, "sat_pdp", f"Across its grid, '{kk}' moves predicted satisfaction by {rg_[kk]:.2f} points, the most of these four; the smallest is '{min(rg_, key=rg_.get)}' at {min(rg_.values()):.2f}. For comparison the whole 0-10 scale has a spread (standard deviation) of {yse.std():.2f} points across people.", SEC)
rep.result("satisfaction PDP largest mover", kk)
print(rep.count(), "figures so far")
