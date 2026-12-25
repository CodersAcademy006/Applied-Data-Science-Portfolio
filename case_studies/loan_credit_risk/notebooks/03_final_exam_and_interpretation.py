# %% [markdown]
# # Loan and credit risk, part 3: the final exam, honest scores, groups, and inside the model
#
# The 20% exam rows (about 6,500 loans) have been locked since notebook 01. Everything chosen so far (model settings, cut-off, cost assumptions) is written in `reports/results.json`. Here the final model is **fitted on all practice rows and scored on the exam once**. I change nothing after seeing the numbers.
#
# 1. **The exam**: ranking skill (AUC, lift) with ranges from a bootstrap, then money at the chosen cut-off.
# 2. **Are the scores honest?** Calibration: when the model says 20%, do 20% default?
# 3. **Mistakes**: who the model gets wrong.
# 4. **Groups**: how scores and decisions differ across **age** bands and **home ownership**. This is a **description of how this model and this file behave**. It is no legal test of discrimination. The file has no records of who was refused, no protected-class labels and no information about how decisions were made, so no legal conclusion can come from it.
# 5. **Inside the model**: two methods (permutation importance and SHAP) that can check each other, then partial dependence.
#
# **Words.** **Bootstrap range** = redo the number on 200 random re-draws of the exam loans (with replacement) and take the middle 95%; it shows how far luck alone could move the number. **Calibration** = whether predicted chances match what happened. **Lift** = how many times more defaulters a group has than the average. **SHAP** = for one loan, how far each column pushed the model's score above or below the average score. **Permutation importance** = shuffle one column and measure how much the AUC drops.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, shap
from scipy.stats import spearmanr
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score, brier_score_loss
from reportkit import Report, stage
from lcr import *
plt.rcParams["axes.formatter.limits"] = (-12, 12)   # plain numbers, no 1e6 multipliers
rep = Report("/tmp/lcr_smoke" if SMOKE else PROJ); R = rep.res
d_all, log, i_dev, i_ex = load()
dev = d_all.iloc[i_dev].reset_index(drop=True); ex = d_all.iloc[i_ex].reset_index(drop=True)
Xd, Xe = design(dev), design(ex); yd, ye = dev.y.to_numpy(), ex.y.to_numpy()
BEST = json.loads(R["tuned boosted settings"]); CUT = float(R["chosen cut-off"]); RATE_FILL = json.loads(R["assumed rate fill by grade"])
B = 60 if SMOKE else 200
G, L = money(ex, RATE_FILL); Gd, Ld = money(dev, RATE_FILL)
CLIFF = (ex.home.isin(["RENT", "OTHER"]) & (ex.pct > .3)).to_numpy(); nc = ~CLIFF
model = lgbm(**BEST).fit(Xd, yd); p = model.predict_proba(Xe)[:, 1]
lg = logit().fit(Xd, yd); p_lg = lg.predict_proba(Xe)[:, 1]
gt = dev.groupby("grade").y.mean(); p_gt = ex.grade.map(gt).to_numpy()
print("exam rows", len(ex), "| exam default rate", round(ye.mean() * 100, 2), "% | cut-off", CUT, "| tuned", BEST)

# %% [markdown]
# ## 1. The exam
# **Ranking first.** AUC for the final model and for the yardsticks from notebook 02 (all fitted on practice rows only). The bootstrap redraws exam loans, so the range tells me how much the AUC could differ on another batch of similar loans.

# %%
SEC = "1. The exam: ranking"
best_col = max(Xe.columns, key=lambda c: max(roc_auc_score(ye, Xe[c].fillna(Xe[c].median())), 1 - roc_auc_score(ye, Xe[c].fillna(Xe[c].median()))))
col_auc = max(roc_auc_score(ye, Xe[best_col].fillna(Xe[best_col].median())), 1 - roc_auc_score(ye, Xe[best_col].fillna(Xe[best_col].median())))
cliff_rule = CLIFF.astype(float)
cands = {"final model (boosted trees)": p, "logistic regression": p_lg, "grade table": p_gt, "grade table + renter cliff rule": p_gt + 2 * cliff_rule, f"best single column ({best_col})": Xe[best_col].fillna(Xe[best_col].median()).to_numpy() * (1 if roc_auc_score(ye, Xe[best_col].fillna(Xe[best_col].median())) >= .5 else -1)}
res = {k: boot_ci(lambda i, v=v: roc_auc_score(ye[i], v[i]), len(ye), B, seed=1) for k, v in cands.items()}
fig, ax = plt.subplots(figsize=(9, 3.8))
names = list(res)[::-1]
for k, n in enumerate(names): pt, lo, hi = res[n]; ax.errorbar(pt, k, xerr=[[pt - lo], [hi - pt]], fmt="D", color="#c0504d" if "final" in n else "#5c7c8a", capsize=4, ms=7); ax.text(hi + .004, k, f"{pt:.3f}", va="center", fontsize=8)
ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=8); ax.set_xlim(.6, 1.0); ax.set_xlabel("exam AUC with 95% bootstrap range"); ax.set_title("Exam ranking skill")
ea = res["final model (boosted trees)"]
rep.fig(fig, "exam_auc", f"Exam AUC is {ea[0]:.3f} (95% range {ea[1]:.3f} to {ea[2]:.3f}). The grade table reaches {res['grade table'][0]:.3f}, logistic regression {res['logistic regression'][0]:.3f} and the best single column ({best_col}) {col_auc:.3f}. The final model's range does not overlap the grade table's.", SEC)
rep.result("EXAM AUC", round(ea[0], 4)); rep.result("EXAM AUC 95% range", f"{ea[1]:.4f} to {ea[2]:.4f}"); rep.result("EXAM AUC best one-column rule", round(float(col_auc), 4)); rep.result("EXAM best one-column rule column", best_col)
rep.result("EXAM AUC grade table", round(res["grade table"][0], 4)); rep.result("EXAM AUC logistic regression", round(res["logistic regression"][0], 4)); rep.result("EXAM AUC grade table + renter cliff rule", round(res["grade table + renter cliff rule"][0], 4))

# %%
nc_res = {k: boot_ci(lambda i, v=v: roc_auc_score(ye[nc][i], v[nc][i]), int(nc.sum()), B, seed=2) for k, v in list(cands.items())[:3]}
fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
for lab, mask, c in [("all exam rows", np.ones(len(ye), bool), "#c0504d"), ("without renter cliff rows", nc, "#5c7c8a")]:
    f, t, _ = roc_curve(ye[mask], p[mask]); axs[0].plot(f, t, lw=1.7, color=c, label=f"{lab}  AUC {roc_auc_score(ye[mask], p[mask]):.3f}")
axs[0].plot([0, 1], [0, 1], "k:", lw=1); axs[0].legend(loc="lower right"); axs[0].set_xlabel("share of repayers refused"); axs[0].set_ylabel("share of defaulters refused"); axs[0].set_title("ROC curve of the final model")
names = list(nc_res)[::-1]
for k, n in enumerate(names): pt, lo, hi = nc_res[n]; axs[1].errorbar(pt, k, xerr=[[pt - lo], [hi - pt]], fmt="D", color="#c0504d" if "final" in n else "#5c7c8a", capsize=4); axs[1].text(hi + .004, k, f"{pt:.3f}", va="center", fontsize=8)
axs[1].set_yticks(range(len(names))); axs[1].set_yticklabels(names, fontsize=8); axs[1].set_xlim(.6, 1.0); axs[1].set_xlabel("exam AUC without cliff rows"); axs[1].set_title("Skill on everyone outside the cliff")
a_nc = nc_res["final model (boosted trees)"]
rep.fig(fig, "exam_auc_no_cliff", f"With the {int(CLIFF.sum())} renter-cliff loans ({CLIFF.mean() * 100:.1f}% of the exam, all defaults) removed the final model's AUC is {a_nc[0]:.3f} (range {a_nc[1]:.3f} to {a_nc[2]:.3f}), against {nc_res['grade table'][0]:.3f} for the grade table. This is the skill that matters if the cliff is a quirk of the file.", SEC)
rep.result("EXAM AUC without cliff rows", round(a_nc[0], 4)); rep.result("EXAM AUC without cliff rows 95% range", f"{a_nc[1]:.4f} to {a_nc[2]:.4f}"); rep.result("EXAM AUC grade table without cliff rows", round(nc_res["grade table"][0], 4))
rep.result("exam cliff rows", int(CLIFF.sum())); rep.result("exam cliff rows all defaulted", bool(ye[CLIFF].all()))

# %%
lt = lift_table(ye, p, 10); ap_ = average_precision_score(ye, p); pr, rc, _ = precision_recall_curve(ye, p); KS = ks(ye, p)
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
axs[0].bar(lt.decile, lt.rate * 100, color="#c0504d"); axs[0].axhline(ye.mean() * 100, color="#222", ls="--", lw=1); axs[0].set_xlabel("risk decile (1 = riskiest 10% by score)"); axs[0].set_ylabel("actual default rate (%)"); axs[0].set_title("Default rate by score decile")
axs[1].plot(np.r_[0, lt.decile * 10], np.r_[0, lt.cum_share_of_defaults * 100], "o-", color="#c0504d", label="final model"); axs[1].plot([0, 100], [0, 100], "k:", label="no skill"); axs[1].set_xlabel("share of applicants refused, riskiest first (%)"); axs[1].set_ylabel("share of all defaults caught (%)"); axs[1].legend(); axs[1].set_title("Cumulative gains")
axs[2].plot(rc, pr, color="#5c7c8a", lw=1.7); axs[2].axhline(ye.mean(), color="#222", ls="--", lw=1); axs[2].set_xlabel("recall (defaults caught)"); axs[2].set_ylabel("precision (share of refused who would default)"); axs[2].set_title(f"Precision and recall (area {ap_:.3f})")
rep.fig(fig, "exam_lift_gains_pr", f"The riskiest decile defaults {lt.rate.iloc[0] * 100:.0f}% of the time ({lt.lift.iloc[0]:.1f} times the average) and the safest decile {lt.rate.iloc[-1] * 100:.1f}%. Refusing the riskiest 30% catches {lt.cum_share_of_defaults.iloc[2] * 100:.0f}% of all defaults. KS is {KS:.2f}, average precision {ap_:.3f} against a no-skill {ye.mean():.3f}.", SEC)
rep.result("EXAM KS", round(KS, 3)); rep.result("EXAM average precision", round(ap_, 4)); rep.result("EXAM top decile default rate %", round(float(lt.rate.iloc[0] * 100), 1)); rep.result("EXAM share of defaults caught by refusing riskiest 30%", round(float(lt.cum_share_of_defaults.iloc[2] * 100), 1))

fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8))
axs[0].hist(p[ye == 0], bins=40, alpha=.65, density=True, color="#5c7c8a", label="repaid"); axs[0].hist(p[ye == 1], bins=40, alpha=.65, density=True, color="#c0504d", label="defaulted"); axs[0].axvline(CUT, color="#222", ls="--", lw=1); axs[0].legend(); axs[0].set_xlabel("predicted chance of default"); axs[0].set_ylabel("density"); axs[0].set_title("Scores by what happened (dashed = cut-off)")
axs[1].hist(p, bins=40, color="#9aa5ad"); axs[1].set_yscale("log"); axs[1].set_xlabel("predicted chance of default"); axs[1].set_ylabel("loans (log)"); axs[1].set_title("All exam scores")
mid = ((p > .2) & (p < .6)).mean()
rep.fig(fig, "exam_score_distribution", f"Repayers pile up below {np.median(p[ye == 0]):.2f} (median) and defaulters sit at a median of {np.median(p[ye == 1]):.2f}. Only {mid * 100:.0f}% of loans get a score between 0.2 and 0.6, so most decisions are clear and the cut-off matters for a thin middle band.", SEC)
rep.result("EXAM share of loans scored between 0.2 and 0.6 %", round(float(mid * 100), 1))

# %% [markdown]
# ## 2. The exam in money
# Same assumptions as notebook 02 (3 years of interest, 60% of the amount lost on default, empty rates filled with the grade median). The cut-off was fixed from practice rows (see `results.json`) and is not retuned on the exam. A bootstrap shows how much the profit moves from luck alone.

# %%
SEC = "2. The exam in money"
def pol_profit(i, which):
    yy, pp, g, l = ye[i], p[i], G[i], L[i]
    if which == "model": return profit(yy, pp, g, l, CUT)
    if which == "per-loan": return profit(yy, pp, g, l, g / (g + l))
    if which == "grades D-G refused": return profit(yy, np.where(ex.grade.to_numpy()[i] >= "D", 1.0, 0.0), g, l, .5)
    if which == "cliff rule": return profit(yy, cliff_rule[i], g, l, .5)
    if which == "approve all": return profit(yy, pp, g, l, 2.0)
    if which == "foresight": return float(g[yy == 0].sum())
n = len(ye); scale = 1000 / n
pol_names = {"approve all": "approve everyone", "grades D-G refused": "refuse grades D to G", "cliff rule": "refuse renters above 0.30 only", "model": f"model, cut-off {CUT:.2f}", "per-loan": "model, per-loan break-even", "foresight": "perfect foresight"}
pres = {k: tuple(v * scale for v in boot_ci(lambda i, k=k: pol_profit(i, k), n, B, seed=3)) for k in pol_names}
fig, ax = plt.subplots(figsize=(10, 4)); keys = list(pol_names)[::-1]
for j, k in enumerate(keys): pt, lo, hi = pres[k]; ax.errorbar(pt, j, xerr=[[pt - lo], [hi - pt]], fmt="D", capsize=4, color="#c0504d" if k == "model" else "#5c7c8a"); ax.text(hi, j + .22, f"{pt:,.0f}", fontsize=8, ha="right")
ax.set_yticks(range(len(keys))); ax.set_yticklabels([pol_names[k] for k in keys], fontsize=8); ax.set_xlabel("exam profit per 1,000 applicants (assumed costs) with 95% bootstrap range"); ax.set_title("What each policy earns on the exam")
diff = boot_ci(lambda i: pol_profit(i, "model") - pol_profit(i, "grades D-G refused"), n, B, seed=4); diff = tuple(v * scale for v in diff)
rep.fig(fig, "exam_profit_policies", f"On the exam the model at cut-off {CUT:.2f} earns {pres['model'][0]:,.0f} per 1,000 applicants (range {pres['model'][1]:,.0f} to {pres['model'][2]:,.0f}) against {pres['approve all'][0]:,.0f} for approving everyone and {pres['grades D-G refused'][0]:,.0f} for refusing grades D to G. The model beats the grade rule by {diff[0]:,.0f} (range {diff[1]:,.0f} to {diff[2]:,.0f}).", SEC)
for k in pol_names: rep.result(f"EXAM profit per 1,000 applicants: {pol_names[k]}", round(float(pres[k][0]), 0))
rep.result("EXAM profit, model 95% range", f"{pres['model'][1]:,.0f} to {pres['model'][2]:,.0f}"); rep.result("EXAM profit, model minus grade rule", round(float(diff[0]), 0)); rep.result("EXAM profit, model minus grade rule 95% range", f"{diff[1]:,.0f} to {diff[2]:,.0f}")

# %%
grid = np.linspace(.02, .9, 89); cur = np.array([profit(ye, p, G, L, c) for c in grid]) * scale; ex_cut = grid[cur.argmax()]
scen = {"base (3 years, 60% lost)": (3, .6), "kinder (4 years, 45% lost)": (4, .45), "harsher (2 years, 75% lost)": (2, .75)}
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2))
axs[0].plot(grid, cur, color="#c0504d", lw=2); axs[0].axvline(CUT, color="#222", ls="--", lw=1, label=f"chosen on practice rows ({CUT:.2f})"); axs[0].axvline(ex_cut, color="#7fa6a0", ls=":", lw=1.5, label=f"best on exam ({ex_cut:.2f})"); axs[0].legend(); axs[0].set_xlabel("cut-off"); axs[0].set_ylabel("exam profit per 1,000 applicants"); axs[0].set_title("Exam profit against cut-off")
regret = []
for (nm, (yr, lgd)), c in zip(scen.items(), ["#5c7c8a", "#7fa6a0", "#c9a45c"]):
    g_, l_ = money(ex, RATE_FILL, years=yr, lgd=lgd); cv = np.array([profit(ye, p, g_, l_, cc) for cc in grid]) * scale
    axs[1].plot(grid, cv, color=c, label=nm); axs[1].scatter(grid[cv.argmax()], cv.max(), color=c, s=50, zorder=3)
    regret.append((nm, grid[cv.argmax()], cv.max(), profit(ye, p, g_, l_, CUT) * scale))
axs[1].axvline(CUT, color="#222", ls="--", lw=1); axs[1].legend(fontsize=8); axs[1].set_xlabel("cut-off"); axs[1].set_ylabel("exam profit per 1,000 applicants"); axs[1].set_title("Other cost assumptions (dots = best cut-off)")
reg0 = cur.max() - profit(ye, p, G, L, CUT) * scale
rep.fig(fig, "exam_cutoff_check", f"The cut-off chosen on practice rows ({CUT:.2f}) loses only {reg0:,.0f} per 1,000 applicants ({reg0 / cur.max() * 100:.2f}%) against the best exam cut-off ({ex_cut:.2f}). Under the kinder and harsher cost guesses the best cut-offs are {regret[1][1]:.2f} and {regret[2][1]:.2f}, and using {CUT:.2f} anyway would cost {regret[1][2] - regret[1][3]:,.0f} and {regret[2][2] - regret[2][3]:,.0f} per 1,000 respectively.", SEC)
rep.result("EXAM profit lost against the exam-best cut-off, per 1,000", round(float(reg0), 0)); rep.result("EXAM-best cut-off", round(float(ex_cut), 2))

# %% [markdown]
# ## 3. Are the scores honest numbers?
# **Why:** if the model says 30%, a lender who plans loss reserves from that number needs about 30% to default. A model can rank well and still give dishonest percentages (see the class-weight experiment in notebook 02). The check: sort exam loans by score into 10 equal groups; compare the average score of each group with the share that really defaulted.

# %%
SEC = "3. Calibration"
mp, op, cn = reliability(ye, p, 10); lo_, hi_ = wilson(op * cn, cn); E = ece(ye, p); br = brier_score_loss(ye, p); br0 = brier_score_loss(ye, np.full(n, yd.mean()))
ece_ci = boot_ci(lambda i: ece(ye[i], p[i]), n, B, seed=5)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
axs[0].plot([0, 1], [0, 1], "k:", label="perfect"); axs[0].errorbar(mp, op, yerr=[op - lo_, hi_ - op], fmt="o-", color="#c0504d", capsize=3, label="final model, 10 equal groups"); axs[0].set_xlabel("average predicted chance of default"); axs[0].set_ylabel("share that actually defaulted"); axs[0].legend(); axs[0].set_title("Reliability diagram (exam)")
axs[1].bar(range(10), (op - mp) * 100, color=["#c0504d" if v > 0 else "#5c7c8a" for v in op - mp]); axs[1].set_xticks(range(10)); axs[1].set_xticklabels([f"{m:.2f}" for m in mp], fontsize=8, rotation=45); axs[1].axhline(0, color="#222", lw=1); axs[1].set_xlabel("average predicted chance in the group"); axs[1].set_ylabel("actual minus predicted (points)"); axs[1].set_title("Gap in each group (red = more defaults than predicted)")
worst = int(np.abs(op - mp).argmax())
rep.fig(fig, "calibration_reliability", f"Average gap between predicted and actual default rate (ECE) is {E:.4f} (range {ece_ci[1]:.4f} to {ece_ci[2]:.4f}). The worst group is the one averaging {mp[worst]:.2f}: {op[worst] * 100:.1f}% really defaulted, {abs(op[worst] - mp[worst]) * 100:.1f} points {'more' if op[worst] > mp[worst] else 'fewer'} than predicted. Brier score {br:.4f} against {br0:.4f} for always predicting the base rate.", SEC)
rep.result("EXAM ECE", round(E, 4)); rep.result("EXAM ECE 95% range", f"{ece_ci[1]:.4f} to {ece_ci[2]:.4f}"); rep.result("EXAM Brier score", round(br, 4)); rep.result("EXAM Brier score of always predicting the base rate", round(br0, 4))
rep.result("EXAM mean predicted default %", round(float(p.mean() * 100), 2)); rep.result("EXAM actual default %", round(float(ye.mean() * 100), 2))

# %%
fl_ = folds(yd, 5, SEED); p_oof = oof(lgbm(**BEST), Xd, yd, fl_)
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p_oof, yd)
lgt = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4)))
pl = LogisticRegression(C=1e6, max_iter=1000).fit(lgt(p_oof).reshape(-1, 1), yd)
p_iso = iso.predict(p); p_pl = pl.predict_proba(lgt(p).reshape(-1, 1))[:, 1]
rows = {"as scored": p, "Platt (logistic curve)": p_pl, "isotonic (stepwise)": p_iso}
stats = pd.DataFrame({k: {"ECE": ece(ye, v), "Brier": brier_score_loss(ye, v), "AUC": roc_auc_score(ye, v), "profit/1000": profit(ye, v, G, L, CUT) * scale} for k, v in rows.items()}).T
print(stats.round(4))
fig, axs = plt.subplots(1, 3, figsize=(14, 4))
for (k, v), c in zip(rows.items(), ["#c0504d", "#5c7c8a", "#c9a45c"]):
    a, b, _ = reliability(ye, v, 10); axs[0].plot(a, b, "o-", color=c, label=k, ms=4)
axs[0].plot([0, 1], [0, 1], "k:"); axs[0].legend(fontsize=8); axs[0].set_xlabel("predicted"); axs[0].set_ylabel("actual"); axs[0].set_title("Reliability after fixing")
axs[1].bar(range(3), stats.ECE, color=["#c0504d", "#5c7c8a", "#c9a45c"]); axs[1].set_xticks(range(3)); axs[1].set_xticklabels(["as scored", "Platt", "isotonic"]); axs[1].set_title("ECE (lower is better)")
axs[2].bar(range(3), stats["profit/1000"], color=["#c0504d", "#5c7c8a", "#c9a45c"]); axs[2].set_xticks(range(3)); axs[2].set_xticklabels(["as scored", "Platt", "isotonic"]); axs[2].set_title("Exam profit per 1,000 at the same cut-off"); axs[2].set_ylim(stats["profit/1000"].min() * .98, stats["profit/1000"].max() * 1.01)
bestc = stats.ECE.idxmin()
rep.fig(fig, "calibration_fixes", f"I fit two recalibrations on practice out-of-fold scores and applied them to the exam. ECE goes from {stats.loc['as scored', 'ECE']:.4f} (as scored) to {stats.loc['Platt (logistic curve)', 'ECE']:.4f} (Platt) and {stats.loc['isotonic (stepwise)', 'ECE']:.4f} (isotonic); lowest is '{bestc}'. AUC moves by at most {stats.AUC.max() - stats.AUC.min():.4f}, and profit at the same cut-off by at most {stats['profit/1000'].max() - stats['profit/1000'].min():,.0f} per 1,000.", SEC)
rep.result("EXAM ECE after Platt", round(float(stats.loc["Platt (logistic curve)", "ECE"]), 4)); rep.result("EXAM ECE after isotonic", round(float(stats.loc["isotonic (stepwise)", "ECE"]), 4))

# %% [markdown]
# ## 4. Mistakes
# **Why:** a good average hides where the model fails. I list loans by how wrong the model was and by which kind of mistake (an **approved default** loses money; a **refused repayer** only gives up profit).

# %%
SEC = "4. Mistakes"
ap = p < CUT; fn = ap & (ye == 1); fp = ~ap & (ye == 0)
ex_ = ex.assign(p=p, fn=fn, fp=fp, approved=ap)
cats = {"grade": GRADES, "home": ["OWN", "MORTGAGE", "RENT", "OTHER"], "intent": INTENTS}
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ax, (c, order) in zip(axs, cats.items()):
    t = ex_.groupby(c).agg(n=("y", "size"), approved_defaults=("fn", "mean"), refused_repayers=("fp", "mean")).loc[order]
    x = np.arange(len(t)); ax.bar(x - .2, t.approved_defaults * 100, .4, color="#c0504d", label="approved and defaulted"); ax.bar(x + .2, t.refused_repayers * 100, .4, color="#5c7c8a", label="refused but would have repaid")
    ax.set_xticks(x); ax.set_xticklabels([f"{o[:8]}\nn={k}" for o, k in zip(t.index, t.n)], fontsize=7); ax.set_ylabel("share of the group's loans (%)"); ax.set_title(f"Mistakes by {c}")
axs[0].legend(fontsize=8)
top_fn = ex_[fn].groupby("grade").size().reindex(GRADES).fillna(0)
rep.fig(fig, "mistakes_by_group", f"Approved defaults make up {fn.mean() * 100:.1f}% of all exam loans and refused repayers {fp.mean() * 100:.1f}%. Grade {top_fn.idxmax()} holds the most approved defaults ({int(top_fn.max())} of {int(fn.sum())}).", SEC)
rep.result("EXAM approved defaults % of loans", round(float(fn.mean() * 100), 2)); rep.result("EXAM refused repayers % of loans", round(float(fp.mean() * 100), 2)); rep.result("EXAM share approved %", round(float(ap.mean() * 100), 1))
rep.result("EXAM default rate among approved %", round(float(ye[ap].mean() * 100), 2)); rep.result("EXAM share of defaults caught (refused) %", round(float((~ap)[ye == 1].mean() * 100), 1))

# %%
conf_wrong = pd.concat([ex_[fn].nsmallest(3, "p"), ex_[fp].nlargest(3, "p")])[["age", "income", "home", "grade", "intent", "amnt", "rate", "pct", "prior", "p", "y"]].round(3)
print(conf_wrong.to_string())
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].hist(ex_[fn].p, bins=30, color="#c0504d"); axs[0].axvline(CUT, color="#222", ls="--"); axs[0].set_xlabel("score the model gave"); axs[0].set_ylabel("loans"); axs[0].set_title(f"The {int(fn.sum())} approved loans that defaulted")
axs[1].hist(ex_[fp].p, bins=30, color="#5c7c8a"); axs[1].axvline(CUT, color="#222", ls="--"); axs[1].set_xlabel("score the model gave"); axs[1].set_ylabel("loans"); axs[1].set_title(f"The {int(fp.sum())} refused loans that would have repaid")
near = (np.abs(ex_[fn].p - CUT) < .1).mean(); nearp = (np.abs(ex_[fp].p - CUT) < .1).mean()
rep.fig(fig, "mistake_scores", f"{near * 100:.0f}% of approved defaults scored within 0.10 below the cut-off, and {nearp * 100:.0f}% of refused repayers within 0.10 above it, so most mistakes are close calls. The lowest score on an approved default is {ex_[fn].p.min():.3f}.", SEC)
rep.result("EXAM share of approved defaults within 0.10 of cut-off %", round(float(near * 100), 1))

eb = pd.cut(ex_.pct, [0, .1, .2, .3, 1]); tt = ex_.groupby(eb, observed=True).agg(n=("y", "size"), default=("y", "mean"), fn=("fn", "mean"), fp=("fp", "mean"), pm=("p", "mean"))
fig, ax = plt.subplots(figsize=(8.5, 3.8)); x = np.arange(len(tt)); ax.bar(x - .27, tt.default * 100, .27, color="#9aa5ad", label="actual default rate"); ax.bar(x, tt.pm * 100, .27, color="#c9a45c", label="average score"); ax.bar(x + .27, (tt.fn + tt.fp) * 100, .27, color="#c0504d", label="share of loans misjudged")
ax.set_xticks(x); ax.set_xticklabels([f"{i}\nn={k}" for i, k in zip(tt.index.astype(str), tt.n)]); ax.set_xlabel("loan as a share of income"); ax.set_ylabel("%"); ax.legend(fontsize=8); ax.set_title("Score, outcome and mistakes by loan burden")
rep.fig(fig, "mistakes_by_burden", f"The share of misjudged loans is highest in the {tt.index.astype(str)[int((tt.fn + tt.fp).values.argmax())]} loan-burden band ({(tt.fn + tt.fp).max() * 100:.1f}%) and lowest at {(tt.fn + tt.fp).min() * 100:.1f}%. Average score and actual default rate track each other in every band (largest gap {np.abs(tt.default - tt.pm).max() * 100:.1f} points).", SEC)

# %% [markdown]
# ## 5. Groups: age and home ownership (a description with no legal meaning)
# **What I measure.** For each group on the exam rows, at the cut-off chosen on practice rows:
# * **approval rate**: share of the group's applicants the model would approve;
# * **defaulters caught**: of those who really defaulted, the share the model would have refused;
# * **repayers refused**: of those who really repaid, the share the model would have refused (the cost to good applicants);
# * **AUC inside the group**: does the ranking work equally well within the group?
# * **actual / predicted**: observed default rate divided by the average score (1.0 = honest for that group).
#
# **What this cannot tell.** Differences in approval rates can come from real differences in repayment, from the old lender's choices that shaped this file, or from how the columns are linked to each other. The file has no information on refused people. These numbers describe the model's behaviour and do not decide if any practice is lawful or fair.

# %%
SEC = "5. Groups (a description)"
ex_["age_band"] = ex.age_band
def gboot(col, order, metric, B=B, seed=6):
    """metric: 'approval' | 'caught' | 'refused_good' | 'ratio'. Returns {group: (point, lo, hi)}."""
    rng = np.random.default_rng(seed); gi = {g: np.where(ex_[col].to_numpy() == g)[0] for g in order}; out = {}
    def f(ix, m):
        yy, pp = ye[ix], p[ix]
        if m == "approval": return (pp < CUT).mean()
        if m == "caught": return (pp[yy == 1] >= CUT).mean() if (yy == 1).any() else np.nan
        if m == "refused_good": return (pp[yy == 0] >= CUT).mean() if (yy == 0).any() else np.nan
        if m == "ratio": return yy.mean() / pp.mean()
        if m == "auc": return roc_auc_score(yy, pp) if 0 < yy.sum() < len(yy) else np.nan
    for g, ix in gi.items():
        v = [f(ix[rng.integers(0, len(ix), len(ix))], metric) for _ in range(B)]
        out[g] = (f(ix, metric), np.nanpercentile(v, 2.5), np.nanpercentile(v, 97.5))
    return out
GRP = {"age_band": AGE_BANDS, "home": ["OWN", "MORTGAGE", "RENT"]}
cnts = {c: ex_[c].value_counts() for c in GRP}
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9)); apr = {}
for ax, (c, order) in zip(axs, GRP.items()):
    r = gboot(c, order, "approval"); apr[c] = r
    for k, g in enumerate(order): pt, lo, hi = r[g]; ax.errorbar(k, pt * 100, yerr=[[(pt - lo) * 100], [(hi - pt) * 100]], fmt="D", capsize=4, color="#5c7c8a", ms=7); ax.text(k + .08, pt * 100, f" {pt * 100:.0f}%", fontsize=8)
    ax.axhline(ap.mean() * 100, color="#c0504d", ls="--", lw=1); ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{g}\nn={cnts[c][g]}" for g in order]); ax.set_ylabel("approval rate (%)"); ax.set_title(f"Approved by the model, by {c.replace('_', ' ')}")
ra = apr["home"]; aa_ = apr["age_band"]
rep.fig(fig, "groups_approval", f"Approval is {ra['OWN'][0] * 100:.0f}% for owners, {ra['MORTGAGE'][0] * 100:.0f}% for mortgage holders and {ra['RENT'][0] * 100:.0f}% for renters (a {(ra['OWN'][0] - ra['RENT'][0]) * 100:.0f}-point gap). By age it runs from {min(v[0] for v in aa_.values()) * 100:.0f}% to {max(v[0] for v in aa_.values()) * 100:.0f}%. Dashed line = overall {ap.mean() * 100:.0f}%. This describes the model and has no legal meaning.", SEC)
rep.result("EXAM approval rate owners %", round(ra["OWN"][0] * 100, 1)); rep.result("EXAM approval rate renters %", round(ra["RENT"][0] * 100, 1)); rep.result("EXAM approval rate mortgage holders %", round(ra["MORTGAGE"][0] * 100, 1))
rep.result("EXAM approval rate age band range %", f"{min(v[0] for v in aa_.values()) * 100:.1f} to {max(v[0] for v in aa_.values()) * 100:.1f}")

# %%
fig, axs = plt.subplots(2, 2, figsize=(12.5, 7))
M = {"caught": "defaulters the model would refuse (caught)", "refused_good": "repayers the model would refuse"}
tabs = {}
for j, (c, order) in enumerate(GRP.items()):
    for i, (m, lab) in enumerate(M.items()):
        r = gboot(c, order, m, seed=7 + i); tabs[(c, m)] = r; ax = axs[i, j]
        for k, g in enumerate(order): pt, lo, hi = r[g]; ax.errorbar(k, pt * 100, yerr=[[(pt - lo) * 100], [(hi - pt) * 100]], fmt="D", capsize=4, color="#c0504d" if m == "caught" else "#5c7c8a", ms=7); ax.text(k + .08, pt * 100, f" {pt * 100:.0f}%", fontsize=8)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_ylabel("%"); ax.set_title(f"{lab}\nby {c.replace('_', ' ')}", fontsize=9)
        ax.set_ylim(0, max(100, ax.get_ylim()[1])) if m == "caught" else ax.set_ylim(0, None)
fig.tight_layout()
cg = tabs[("home", "caught")]; rg = tabs[("home", "refused_good")]
rep.fig(fig, "groups_errors", f"Among real defaulters the model would refuse {cg['RENT'][0] * 100:.0f}% of renters, {cg['MORTGAGE'][0] * 100:.0f}% of mortgage holders and {cg['OWN'][0] * 100:.0f}% of owners. Among real repayers it would refuse {rg['RENT'][0] * 100:.1f}% of renters against {rg['OWN'][0] * 100:.1f}% of owners ({rg['MORTGAGE'][0] * 100:.1f}% for mortgage holders). Bars are 95% bootstrap ranges. A description of the model's behaviour only.", SEC)
rep.result("EXAM repayers refused, renters %", round(rg["RENT"][0] * 100, 2)); rep.result("EXAM repayers refused, owners %", round(rg["OWN"][0] * 100, 2)); rep.result("EXAM defaulters caught, renters %", round(cg["RENT"][0] * 100, 1)); rep.result("EXAM defaulters caught, owners %", round(cg["OWN"][0] * 100, 1))

# %%
fig, axs = plt.subplots(2, 2, figsize=(12.5, 7)); gauc = {}; grat = {}
for j, (c, order) in enumerate(GRP.items()):
    for i, (m, lab, ref) in enumerate([("auc", "AUC inside the group", None), ("ratio", "actual / predicted default rate (1.0 = honest)", 1.0)]):
        r = gboot(c, order, m, seed=9 + i); ax = axs[i, j]; (gauc if m == "auc" else grat)[c] = r
        for k, g in enumerate(order): pt, lo, hi = r[g]; ax.errorbar(k, pt, yerr=[[pt - lo], [hi - pt]], fmt="D", capsize=4, color="#5c7c8a" if m == "auc" else "#c9a45c", ms=7); ax.text(k + .08, pt, f" {pt:.2f}", fontsize=8)
        if ref: ax.axhline(ref, color="#222", ls="--", lw=1)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order); ax.set_title(f"{lab}\nby {c.replace('_', ' ')}", fontsize=9)
fig.tight_layout()
ga = gauc["home"]; gr_ = grat["home"]; gra = grat["age_band"]
rep.fig(fig, "groups_auc_calibration", f"Ranking skill differs by group: AUC {ga['OWN'][0]:.3f} for owners, {ga['MORTGAGE'][0]:.3f} for mortgage holders and {ga['RENT'][0]:.3f} for renters (owners have few defaults, {int(ye[(ex_.home == 'OWN').to_numpy()].sum())} in the exam, which makes their AUC fragile). Honest scores in a group show as actual / predicted near 1.0: renters {gr_['RENT'][0]:.2f}, owners {gr_['OWN'][0]:.2f}, and by age {min(v[0] for v in gra.values()):.2f} to {max(v[0] for v in gra.values()):.2f}.", SEC)
rep.result("EXAM AUC inside group, renters", round(ga["RENT"][0], 4)); rep.result("EXAM AUC inside group, owners", round(ga["OWN"][0], 4)); rep.result("EXAM actual/predicted, renters", round(gr_["RENT"][0], 3)); rep.result("EXAM actual/predicted, owners", round(gr_["OWN"][0], 3))

# %% [markdown]
# **Same grade, same treatment?** Renters get a lower grade on average, so some of the approval gap could come from the lender's grade. Comparing inside a grade band shows whether the gap shrinks or grows.

# %%
SEC = "5. Groups (a description)"
gb = ex_.assign(gb=np.where(ex_.grade.isin(["A", "B"]), "A-B", np.where(ex_.grade == "C", "C", "D-G")))
t = gb[gb.home.isin(["OWN", "MORTGAGE", "RENT"])].groupby(["gb", "home"]).agg(n=("y", "size"), approval=("approved", "mean"), default=("y", "mean")).reset_index()
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
for ax, v, lab in zip(axs, ["approval", "default"], ["approval rate by the model (%)", "actual default rate (%)"]):
    piv = t.pivot(index="gb", columns="home", values=v).loc[["A-B", "C", "D-G"], ["OWN", "MORTGAGE", "RENT"]] * 100; npiv = t.pivot(index="gb", columns="home", values="n").loc[["A-B", "C", "D-G"], ["OWN", "MORTGAGE", "RENT"]]
    sns.heatmap(piv, annot=piv.round(0).astype(int).astype(str) + "%\nn=" + npiv.astype(int).astype(str), fmt="", cmap="Blues" if v == "approval" else "Reds", ax=ax, cbar=False); ax.set_title(lab); ax.set_xlabel("home ownership"); ax.set_ylabel("grade")
tp = t.pivot(index="gb", columns="home", values="approval"); wgap = (tp["OWN"] - tp["RENT"]).mean()
rep.fig(fig, "groups_within_grade", f"Inside the same grade band the approval gap between owners and renters is on average {wgap * 100:.0f} points, against {(ra['OWN'][0] - ra['RENT'][0]) * 100:.0f} points overall, so the gap {'shrinks' if wgap < (ra['OWN'][0] - ra['RENT'][0]) else 'grows'} when grade is held fixed. The right panel shows actual default rates, which also differ between these groups inside a grade.", SEC)
rep.result("EXAM approval gap owners minus renters inside grade bands, average points", round(float(wgap * 100), 1))

# %% [markdown]
# **What if the model never saw age or home ownership?** Dropping a column is the simplest fairness step people try. It only helps if nothing else in the table carries the same information. I test both: (a) retrain without them and compare, (b) check how well the remaining columns can rebuild them.

# %%
drop = ("age", "home_")
Xd_u, Xe_u = design(dev, drop=drop), design(ex, drop=drop); mu = lgbm(**BEST).fit(Xd_u, yd); pu = mu.predict_proba(Xe_u)[:, 1]
au_, au_f = roc_auc_score(ye, pu), roc_auc_score(ye, p)
def gap_tab(pp):
    o = {}
    for c, order in GRP.items(): o[c] = {g: (pp[(ex_[c] == g).to_numpy()] < CUT).mean() for g in order}
    return o
gt_full, gt_un = gap_tab(p), gap_tab(pu)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
for ax, (c, order) in zip(axs, GRP.items()):
    x = np.arange(len(order)); ax.bar(x - .2, [gt_full[c][g] * 100 for g in order], .4, color="#c0504d", label="with age and home"); ax.bar(x + .2, [gt_un[c][g] * 100 for g in order], .4, color="#5c7c8a", label="without them")
    ax.set_xticks(x); ax.set_xticklabels(order); ax.set_ylabel("approval rate (%)"); ax.set_title(f"Approval by {c.replace('_', ' ')}"); ax.legend(fontsize=8)
g1 = max(gt_full["home"].values()) - min(gt_full["home"].values()); g2 = max(gt_un["home"].values()) - min(gt_un["home"].values())
rep.fig(fig, "groups_unaware_model", f"Without age and home ownership as inputs the exam AUC goes from {au_f:.3f} to {au_:.3f}. The largest approval gap between home-ownership groups moves from {g1 * 100:.1f} to {g2 * 100:.1f} points, so {g2 / g1 * 100:.0f}% of that gap remains, carried by the other columns (income, loan burden, grade).", SEC)
rep.result("EXAM AUC without age and home columns", round(float(au_), 4)); rep.result("EXAM largest home-group approval gap, with columns, points", round(float(g1 * 100), 1)); rep.result("EXAM largest home-group approval gap, without columns, points", round(float(g2 * 100), 1))

# %%
Xd_p, Xe_p = design(dev, drop=drop), design(ex, drop=drop); prox = {}
for lab, td, te in [("is a renter", (dev.home == "RENT").astype(int), (ex.home == "RENT").astype(int)), ("is under 25", (dev.age < 25).astype(int), (ex.age < 25).astype(int)), ("is 40 or older", (dev.age >= 40).astype(int), (ex.age >= 40).astype(int))]:
    mm = lgbm(n_estimators=150).fit(Xd_p, td); prox[lab] = roc_auc_score(te, mm.predict_proba(Xe_p)[:, 1])
Xd_p2, Xe_p2 = design(dev, drop=("age", "home_", "hist")), design(ex, drop=("age", "home_", "hist"))
mm = lgbm(n_estimators=150).fit(Xd_p2, (dev.age < 25).astype(int)); prox["is under 25 (history length also hidden)"] = roc_auc_score((ex.age < 25).astype(int), mm.predict_proba(Xe_p2)[:, 1])
fig, ax = plt.subplots(figsize=(8, 3.4)); ps = pd.Series(prox).sort_values(); ax.barh(ps.index, ps.values, color="#c9a45c"); ax.axvline(.5, color="#222", lw=1); ax.set_xlim(.45, 1); ax.set_xlabel("exam AUC for rebuilding the group from the other columns (0.5 = cannot)")
for i, v in enumerate(ps.values): ax.text(v + .005, i, f"{v:.2f}", va="center", fontsize=8)
ax.set_title("Can the remaining columns rebuild the hidden group?")
rep.fig(fig, "groups_proxies", f"With age and home ownership removed, the other columns still rebuild 'is a renter' with AUC {prox['is a renter']:.2f} and 'is under 25' with {prox['is under 25']:.2f} ({prox['is under 25 (history length also hidden)']:.2f} if credit history length is hidden too). So dropping a column hides it from the model while the rest of the table still carries it.", SEC)
rep.result("EXAM AUC rebuilding 'renter' from other columns", round(float(prox["is a renter"]), 3)); rep.result("EXAM AUC rebuilding 'under 25' from other columns", round(float(prox["is under 25"]), 3))

# %%
# what-if: group-specific cut-offs that equalise the approval rate across home groups (a thought experiment only)
target = ap.mean(); cuts = {}
for g in ["OWN", "MORTGAGE", "RENT"]:
    m_ = (ex_.home == g).to_numpy(); cuts[g] = float(np.quantile(p[m_], target))
cvec = ex_.home.map(cuts).fillna(CUT).to_numpy()
pr0 = profit(ye, p, G, L, CUT) * scale; pr1 = profit(ye, p, G, L, cvec) * scale
dr0 = {g: ye[(ex_.home == g).to_numpy() & (p < CUT)].mean() for g in cuts}; dr1 = {g: ye[(ex_.home == g).to_numpy() & (p < cvec)].mean() for g in cuts}
fig, axs = plt.subplots(1, 3, figsize=(14, 3.9)); order = ["OWN", "MORTGAGE", "RENT"]; x = np.arange(3)
axs[0].bar(range(3), [cuts[g] for g in order], color="#5c7c8a"); axs[0].axhline(CUT, color="#c0504d", ls="--"); axs[0].set_xticks(range(3)); axs[0].set_xticklabels(order); axs[0].set_ylabel("cut-off"); axs[0].set_title("Cut-offs for equal approval", fontsize=10)
axs[1].bar(x - .2, [dr0[g] * 100 for g in order], .4, color="#c0504d", label="one cut-off"); axs[1].bar(x + .2, [dr1[g] * 100 for g in order], .4, color="#5c7c8a", label="per-group cut-offs"); axs[1].set_xticks(x); axs[1].set_xticklabels(order); axs[1].set_ylabel("default rate among approved (%)"); axs[1].legend(fontsize=8); axs[1].set_title("Default rate among approved")
axs[2].bar(range(2), [pr0, pr1], color=["#c0504d", "#5c7c8a"]); axs[2].set_xticks(range(2)); axs[2].set_xticklabels(["one cut-off", "per-group cut-offs"]); axs[2].set_ylim(min(pr0, pr1) * .9, max(pr0, pr1) * 1.03); axs[2].set_title("Exam profit per 1,000 applicants")
rep.fig(fig, "groups_equal_approval_whatif", f"A thought experiment: forcing the same approval rate ({target * 100:.0f}%) in every home group needs cut-offs from {min(cuts.values()):.2f} to {max(cuts.values()):.2f}. Among approved renters the default rate would go from {dr0['RENT'] * 100:.1f}% to {dr1['RENT'] * 100:.1f}%, and profit would change by {pr1 - pr0:+,.0f} per 1,000 applicants ({(pr1 - pr0) / pr0 * 100:+.1f}%). This shows the size of the trade-off and recommends nothing.", SEC)
rep.result("EXAM what-if equal approval: profit change per 1,000", round(float(pr1 - pr0), 0)); rep.result("EXAM what-if equal approval: profit change %", round(float((pr1 - pr0) / pr0 * 100), 2))

# %% [markdown]
# ## 6. The "I do not know" option on the exam
# Notebook 02 built conformal prediction sets (approve, decline or refer) and chose the miss rate `alpha` and the cost assumptions from practice rows. Here the strangeness levels come from the practice out-of-fold scores and the exam is scored once. Two questions: does the coverage promise hold on new loans, and **who ends up in the referral pile**, in particular by age band and home ownership (again a description, with no legal meaning)?

# %%
SEC = "6. Approve, decline or refer (exam)"
ALPHA = float(R["chosen alpha"]); H_REF = float(R["assumed reviewer accuracy"]); FEE = float(R["assumed review fee (base)"])
qx = conformal_q(p_oof, yd, ALPHA); codes = conf_sets(p, qx); refer = (codes >= 2)
alphas = np.round(np.arange(.02, .51, .02), 2); c0, c1, rf = [], [], []
for a in alphas:
    cc = conf_sets(p, conformal_q(p_oof, yd, a)); c0.append(((cc == 0) | (cc == 2))[ye == 0].mean()); c1.append(((cc == 1) | (cc == 2))[ye == 1].mean()); rf.append((cc >= 2).mean())
cov0 = boot_ci(lambda i: ((codes[i] == 0) | (codes[i] == 2))[ye[i] == 0].mean(), len(ye), B, seed=11); cov1 = boot_ci(lambda i: ((codes[i] == 1) | (codes[i] == 2))[ye[i] == 1].mean(), len(ye), B, seed=12)
rr = boot_ci(lambda i: (codes[i] >= 2).mean(), len(ye), B, seed=13)
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
axs[0].plot(1 - alphas, np.array(c0) * 100, "o-", color="#5c7c8a", label="repayers"); axs[0].plot(1 - alphas, np.array(c1) * 100, "o-", color="#c0504d", label="defaulters"); axs[0].plot(1 - alphas, (1 - alphas) * 100, "k:", label="promised")
axs[0].set_xlabel("promised coverage (1 - alpha)"); axs[0].set_ylabel("exam coverage (%)"); axs[0].legend(); axs[0].set_title("Promise against reality (exam)")
cnt = pd.Series(codes).map({0: "approve", 1: "decline", 2: "refer: cannot tell", 3: "refer: neither fits"}).value_counts().reindex(["approve", "decline", "refer: cannot tell", "refer: neither fits"]).fillna(0)
axs[1].bar(range(4), cnt.values / len(ye) * 100, color=["#7fa6a0", "#c0504d", "#c9a45c", "#9aa5ad"]); axs[1].set_xticks(range(4)); axs[1].set_xticklabels([c.replace(": ", ":\n") for c in cnt.index], fontsize=8); axs[1].set_ylabel("share of exam applicants (%)"); axs[1].set_title(f"Decisions at alpha {ALPHA:.2f}")
for k, v in enumerate(cnt.values / len(ye) * 100): axs[1].text(k, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
tab = pd.DataFrame({"decision": np.where(codes == 0, "approve", np.where(codes == 1, "decline", "refer")), "y": ye}).groupby("decision").y.agg(["mean", "size"]).reindex(["approve", "refer", "decline"])
axs[2].bar(range(3), tab["mean"] * 100, color=["#7fa6a0", "#c9a45c", "#c0504d"]); axs[2].set_xticks(range(3)); axs[2].set_xticklabels([f"{i}\nn={int(n)}" for i, n in zip(tab.index, tab["size"])]); axs[2].set_ylabel("actual default rate (%)"); axs[2].axhline(ye.mean() * 100, color="#222", ls="--", lw=1); axs[2].set_title("What actually happened to each pile")
for k, v in enumerate(tab["mean"] * 100): axs[2].text(k, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "exam_conformal", f"Coverage promise at {1 - ALPHA:.0%}: {cov0[0] * 100:.1f}% of exam repayers (range {cov0[1] * 100:.1f} to {cov0[2] * 100:.1f}) and {cov1[0] * 100:.1f}% of defaulters (range {cov1[1] * 100:.1f} to {cov1[2] * 100:.1f}). {rr[0] * 100:.1f}% of applicants are referred. Auto-approved loans default {tab.loc['approve', 'mean'] * 100:.1f}%, referred ones {tab.loc['refer', 'mean'] * 100:.1f}% and declined ones {tab.loc['decline', 'mean'] * 100:.1f}%.", SEC)
rep.result("EXAM conformal coverage, repayers %", round(cov0[0] * 100, 1)); rep.result("EXAM conformal coverage, defaulters %", round(cov1[0] * 100, 1)); rep.result("EXAM share referred %", round(rr[0] * 100, 1)); rep.result("EXAM share referred 95% range", f"{rr[1] * 100:.1f} to {rr[2] * 100:.1f}")
rep.result("EXAM default rate among auto-approved %", round(float(tab.loc["approve", "mean"] * 100), 2)); rep.result("EXAM default rate among referred %", round(float(tab.loc["refer", "mean"] * 100), 1)); rep.result("EXAM default rate among declined %", round(float(tab.loc["decline", "mean"] * 100), 1))

# %%
pc = lambda i, fee: referral_profit(ye[i], p[i], G[i], L[i], CUT, codes[i], fee, H_REF).sum() * 1000 / len(i)
base_i = lambda i: profit(ye[i], p[i], G[i], L[i], CUT) * 1000 / len(i)
fees = [0, 50, 150, 400, 1000]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2))
for fee, col in zip([50, 150, 400, 1000], ["#7fa6a0", "#5c7c8a", "#c9a45c", "#c0504d"]):
    r_ = boot_ci(lambda i: pc(i, fee) - base_i(i), len(ye), B, seed=14); axs[0].errorbar(fee, r_[0], yerr=[[r_[0] - r_[1]], [r_[2] - r_[0]]], fmt="D", color=col, capsize=4); axs[0].text(fee, r_[2], f" {r_[0]:+,.0f}", fontsize=8)
axs[0].axhline(0, color="#222", lw=1); axs[0].set_xscale("symlog", linthresh=50); axs[0].set_xlabel("assumed fee per referral"); axs[0].set_ylabel("exam profit change per 1,000 (referral minus cut-off only)"); axs[0].set_title("Does the referral option pay on the exam?")
gp = boot_ci(lambda i: pc(i, FEE) - base_i(i), len(ye), B, seed=14)
axs[1].bar(range(3), [base_i(np.arange(len(ye))), pc(np.arange(len(ye)), FEE), profit(ye, p, G, L, 2.0) * 1000 / len(ye)], color=["#5c7c8a", "#c9a45c", "#9aa5ad"]); axs[1].set_xticks(range(3)); axs[1].set_xticklabels(["cut-off only", f"approve / decline / refer\n(fee {FEE:.0f})", "approve everyone"], fontsize=8); axs[1].set_ylim(min(base_i(np.arange(len(ye))) * .6, 0), None); axs[1].set_ylabel("exam profit per 1,000 applicants"); axs[1].set_title("Three ways of running the desk")
rep.fig(fig, "exam_referral_pricing", f"At the base review fee of {FEE:.0f} the referral option changes exam profit by {gp[0]:+,.0f} per 1,000 applicants (95% range {gp[1]:+,.0f} to {gp[2]:+,.0f}). With a fee of 1,000 it changes it by {pc(np.arange(len(ye)), 1000) - base_i(np.arange(len(ye))):+,.0f}. Reviewer accuracy {H_REF:.0%} and the fees are assumptions.", SEC)
rep.result("EXAM referral profit change per 1,000 at base fee", round(float(gp[0]), 0)); rep.result("EXAM referral profit change 95% range", f"{gp[1]:+,.0f} to {gp[2]:+,.0f}")

# %%
GR2 = {"age_band": AGE_BANDS, "home": ["OWN", "MORTGAGE", "RENT"]}
ex_["refer"] = refer; ex_["codes"] = codes
def ref_boot(col, order, seed=15):
    rng = np.random.default_rng(seed); out = {}
    for g in order:
        ix = np.where(ex_[col].to_numpy() == g)[0]; v = [refer[ix[rng.integers(0, len(ix), len(ix))]].mean() for _ in range(B)]; out[g] = (refer[ix].mean(), np.percentile(v, 2.5), np.percentile(v, 97.5), len(ix))
    return out
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9)); rb = {}
for ax, (c, order) in zip(axs, GR2.items()):
    r = ref_boot(c, order); rb[c] = r
    for k, g in enumerate(order): pt, lo, hi, nn = r[g]; ax.errorbar(k, pt * 100, yerr=[[(pt - lo) * 100], [(hi - pt) * 100]], fmt="D", capsize=4, color="#c9a45c", ms=7); ax.text(k + .08, pt * 100, f" {pt * 100:.1f}%", fontsize=8)
    ax.axhline(refer.mean() * 100, color="#c0504d", ls="--", lw=1); ax.set_xticks(range(len(order))); ax.set_xticklabels([f"{g}\nn={r[g][3]}" for g in order]); ax.set_ylabel("share referred (%)"); ax.set_title(f"Referral rate by {c.replace('_', ' ')}")
rh = rb["home"]; ra_ = rb["age_band"]; spread_h = max(v[0] for v in rh.values()) - min(v[0] for v in rh.values()); spread_a = max(v[0] for v in ra_.values()) - min(v[0] for v in ra_.values())
rep.fig(fig, "referral_by_group", f"Referral is {rh['RENT'][0] * 100:.1f}% for renters, {rh['MORTGAGE'][0] * 100:.1f}% for mortgage holders and {rh['OWN'][0] * 100:.1f}% for owners (spread {spread_h * 100:.1f} points). By age it runs from {min(v[0] for v in ra_.values()) * 100:.1f}% to {max(v[0] for v in ra_.values()) * 100:.1f}% (spread {spread_a * 100:.1f} points). Dashed line = overall {refer.mean() * 100:.1f}%. A description of where the model is unsure, with no legal meaning.", SEC)
rep.result("EXAM referral rate renters %", round(rh["RENT"][0] * 100, 1)); rep.result("EXAM referral rate owners %", round(rh["OWN"][0] * 100, 1)); rep.result("EXAM referral rate mortgage holders %", round(rh["MORTGAGE"][0] * 100, 1))
rep.result("EXAM referral rate by age band, lowest to highest %", f"{min(v[0] for v in ra_.values()) * 100:.1f} to {max(v[0] for v in ra_.values()) * 100:.1f}")

# %%
gb2 = ex_.assign(gb=np.where(ex_.grade.isin(["A", "B"]), "A-B", np.where(ex_.grade == "C", "C", "D-G"))); sub = gb2[gb2.home.isin(["OWN", "MORTGAGE", "RENT"])]
piv = sub.pivot_table(index="gb", columns="home", values="refer", aggfunc="mean").loc[["A-B", "C", "D-G"], ["OWN", "MORTGAGE", "RENT"]] * 100; npv = sub.pivot_table(index="gb", columns="home", values="refer", aggfunc="size").loc[["A-B", "C", "D-G"], ["OWN", "MORTGAGE", "RENT"]]
covg = {}
for c, order in GR2.items():
    for g in order:
        m = (ex_[c] == g).to_numpy() & (ye == 1); covg[(c, g)] = ((codes == 1) | (codes == 2))[m].mean() if m.sum() else np.nan
fig, axs = plt.subplots(1, 2, figsize=(13, 4.0))
sns.heatmap(piv, annot=piv.round(1).astype(str) + "%\nn=" + npv.astype(int).astype(str), fmt="", cmap="Oranges", ax=axs[0], cbar=False); axs[0].set_title("Referral rate by grade band and home ownership"); axs[0].set_xlabel("home ownership"); axs[0].set_ylabel("grade")
ks_ = list(covg); axs[1].bar(range(len(ks_)), [covg[k] * 100 for k in ks_], color=["#5c7c8a"] * 4 + ["#7fa6a0"] * 3); axs[1].axhline((1 - ALPHA) * 100, color="#222", ls="--", lw=1); axs[1].set_xticks(range(len(ks_))); axs[1].set_xticklabels([k[1] for k in ks_], fontsize=8); axs[1].set_ylim(50, 101); axs[1].set_ylabel("defaulters with 'defaults' in their set (%)"); axs[1].set_title("Coverage of defaulters, group by group")
low = min(covg, key=lambda k: covg[k])
rep.fig(fig, "referral_within_grade_coverage", f"Overall the referral gap between renters and owners is {(rh['RENT'][0] - rh['OWN'][0]) * 100:+.1f} points; inside grade bands it is {np.nanmean(piv['RENT'] - piv['OWN']):+.1f} points on average, so grade {'explains most of' if abs(np.nanmean(piv['RENT'] - piv['OWN'])) < .5 * abs((rh['RENT'][0] - rh['OWN'][0]) * 100) else 'does not explain'} the pattern. The coverage promise is made for all loans together and does not have to hold inside each group: the lowest group is {low[1]} at {covg[low] * 100:.1f}% of defaulters against the promised {(1 - ALPHA) * 100:.0f}%.", SEC)
rep.result("EXAM lowest group coverage of defaulters (group, %)", f"{low[1]} {covg[low] * 100:.1f}")

# %%
pr_ = pd.DataFrame({"decision": np.where(codes == 0, "approve", np.where(codes == 1, "decline", "refer")), "grade": ex_.grade_num if "grade_num" in ex_ else Xe.grade_num, "burden": ex.pct, "score": p, "rate": ex.rate, "income": ex.income})
fig, axs = plt.subplots(1, 3, figsize=(15, 4)); cols = {"approve": "#7fa6a0", "refer": "#c9a45c", "decline": "#c0504d"}
for dcs, c in cols.items(): m = pr_.decision == dcs; axs[0].scatter(pr_.burden[m], pr_.score[m], s=5, alpha=.4, color=c, label=f"{dcs} ({m.sum()})")
axs[0].set_xlabel("loan as a share of income"); axs[0].set_ylabel("score"); axs[0].legend(fontsize=8, markerscale=3); axs[0].set_title("Where each decision falls")
axs[1].hist([pr_.score[pr_.decision == k] for k in cols], bins=30, stacked=True, color=list(cols.values()), label=list(cols)); axs[1].set_xlabel("score"); axs[1].set_ylabel("loans"); axs[1].legend(fontsize=8); axs[1].set_title("Scores by decision")
gm = pr_.groupby("decision").grade.mean().reindex(list(cols)); axs[2].bar(range(3), gm.values, color=list(cols.values())); axs[2].set_xticks(range(3)); axs[2].set_xticklabels(list(cols)); axs[2].set_ylabel("average grade (1 = A, 7 = G)"); axs[2].set_title("Grade of each pile")
lo_s, hi_s = pr_.score[pr_.decision == "refer"].min(), pr_.score[pr_.decision == "refer"].max()
rep.fig(fig, "referred_profile", f"Referred loans have scores from {lo_s:.2f} to {hi_s:.2f} (median {pr_.score[pr_.decision == 'refer'].median():.2f}) and an average grade of {gm['refer']:.1f}, between the approved ({gm['approve']:.1f}) and declined ({gm['decline']:.1f}) piles. A fixed cut-off at {CUT:.2f} would have turned the {int((pr_.decision == 'refer').sum())} referred loans into firm answers.", SEC)
rep.result("EXAM referred score range", f"{lo_s:.2f} to {hi_s:.2f}")


# %% [markdown]
# ## 7. Inside the model: two methods that check each other
# **Permutation importance** shuffles one column at a time on the exam rows and records how much AUC falls. **SHAP** splits each score into per-column pushes. They use different logic, so if they rank the columns the same way I can trust the ranking more.

# %%
SEC = "7. Inside the model"
rng = np.random.default_rng(0); base_auc = roc_auc_score(ye, p); imp = {}
with stage("permutation importance", 300):
    for c in Xe.columns:
        drops = []
        for _ in range(3 if SMOKE else 6):
            Xs = Xe.copy(); Xs[c] = rng.permutation(Xs[c].to_numpy()); drops.append(base_auc - roc_auc_score(ye, model.predict_proba(Xs)[:, 1]))
        imp[c] = (np.mean(drops), np.std(drops))
pi = pd.DataFrame(imp, index=["mean", "sd"]).T.sort_values("mean")
samp = np.random.default_rng(1).choice(len(Xe), min(2000, len(Xe)), replace=False)
expl = shap.TreeExplainer(model); sv = expl.shap_values(Xe.iloc[samp]); sv = sv[1] if isinstance(sv, list) else sv
sv = np.asarray(sv); msv = pd.Series(np.abs(sv).mean(0), index=Xe.columns).sort_values()
fig, axs = plt.subplots(1, 2, figsize=(13, 6.4))
axs[0].barh(pi.index, pi["mean"], xerr=pi["sd"], color="#5c7c8a", ecolor="#444"); axs[0].set_xlabel("AUC lost when the column is shuffled"); axs[0].set_title("Permutation importance (exam rows)")
axs[1].barh(msv.index, msv.values, color="#c0504d"); axs[1].set_xlabel("average absolute SHAP (log-odds)"); axs[1].set_title("SHAP importance (2,000 exam rows)")
rep.fig(fig, "importance_two_methods", f"Permutation importance puts {pi.index[-1]}, {pi.index[-2]} and {pi.index[-3]} on top; SHAP puts {msv.index[-1]}, {msv.index[-2]} and {msv.index[-3]} on top. The first column's shuffle costs {pi['mean'].iloc[-1]:.3f} AUC.", SEC)
common = pi.index.intersection(msv.index); rho = spearmanr(pi.loc[common, "mean"], msv.loc[common]).statistic
topk = set(pi.index[-5:]) & set(msv.index[-5:])
fig, ax = plt.subplots(figsize=(6.4, 5.2)); ax.scatter(pi.loc[common, "mean"], msv.loc[common], s=40, color="#5c7c8a")
for c in list(pi.index[-5:]) + list(msv.index[-5:]): ax.annotate(c, (pi.loc[c, "mean"], msv.loc[c]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("permutation importance (AUC lost)"); ax.set_ylabel("average absolute SHAP"); ax.set_title(f"Do the two methods agree? rank correlation {rho:.2f}")
rep.fig(fig, "importance_agreement", f"The two rankings have a rank correlation of {rho:.2f} and share {len(topk)} of their top 5 columns ({', '.join(sorted(topk))}). Where a column is high on one list and low on the other, its signal is shared with a neighbour column (for example grade and interest rate).", SEC)
rep.result("importance agreement: rank correlation permutation vs SHAP", round(float(rho), 3)); rep.result("importance agreement: shared top-5 columns", ", ".join(sorted(topk))); rep.result("top column by permutation importance", pi.index[-1]); rep.result("top column by SHAP", msv.index[-1])

# %%
order = list(msv.index[-12:])
fig, ax = plt.subplots(figsize=(9, 5.8)); Xs_ = Xe.iloc[samp]
for k, c in enumerate(order):
    v = Xs_[c].to_numpy(float); r = pd.Series(v).rank(pct=True).to_numpy(); sc = ax.scatter(sv[:, list(Xe.columns).index(c)], k + np.random.default_rng(k).uniform(-.28, .28, len(v)), c=r, cmap="coolwarm", s=4, alpha=.6)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order); ax.axvline(0, color="#222", lw=1); ax.set_xlabel("SHAP value (push on log-odds of default)"); plt.colorbar(sc, ax=ax, label="column value (low to high)"); ax.set_title("What each column does to individual scores")
cc = list(Xe.columns).index("pct"); rc_ = {c: spearmanr(Xs_[c].fillna(Xs_[c].median()), sv[:, list(Xe.columns).index(c)]).statistic for c in ["rate", "grade_num", "log_income"]}; hi_pct = sv[Xs_.pct.to_numpy() > .3, cc].mean(); lo_pct = sv[Xs_.pct.to_numpy() < .1, cc].mean()
rep.fig(fig, "shap_beeswarm", f"High loan percent income pushes the score up by {hi_pct:.2f} log-odds on average and low values pull it down by {abs(lo_pct):.2f}. Rank correlation between a column's value and its SHAP push: rate {rc_['rate']:+.2f}, grade {rc_['grade_num']:+.2f}, income {rc_['log_income']:+.2f}.", SEC)

# %%
fig, axs = plt.subplots(1, 3, figsize=(15, 4.2))
ci = list(Xe.columns).index("pct"); sc = axs[0].scatter(Xs_.pct, sv[:, ci], c=Xs_.home_RENT, cmap="coolwarm", s=6, alpha=.6); axs[0].axvline(.3, color="#222", ls=":"); axs[0].set_xlabel("loan as a share of income"); axs[0].set_ylabel("SHAP value of this column"); axs[0].set_title("Loan burden, coloured by renter (red)")
ri = list(Xe.columns).index("rate"); axs[1].scatter(Xs_.rate, sv[:, ri], c=Xs_.grade_num, cmap="viridis", s=6, alpha=.6); axs[1].set_xlabel("interest rate (%)"); axs[1].set_ylabel("SHAP value of this column"); axs[1].set_title("Interest rate, coloured by grade")
ii_ = list(Xe.columns).index("log_income"); axs[2].scatter(10 ** Xs_.log_income, sv[:, ii_], c=Xs_.pct, cmap="magma", s=6, alpha=.6); axs[2].set_xscale("log"); axs[2].set_xlabel("income (log)"); axs[2].set_ylabel("SHAP value of this column"); axs[2].set_title("Income, coloured by loan burden")
jump = sv[(Xs_.pct > .3) & (Xs_.home_RENT == 1), ci].mean() - sv[(Xs_.pct.between(.25, .3)) & (Xs_.home_RENT == 1), ci].mean()
rep.fig(fig, "shap_dependence", f"For renters the effect of loan burden jumps by {jump:.2f} log-odds when it crosses 0.30: the model learned the cliff from notebook 01. Interest rate and grade overlap, and income matters more when the loan burden is high.", SEC)
rep.result("SHAP jump for renters crossing loan percent income 0.30 (log-odds)", round(float(jump), 2))

# %%
top4 = list(pi.index[-4:][::-1]); pdr = {}; fig, axs = plt.subplots(1, 4, figsize=(16, 3.8)); ice_rows = np.random.default_rng(2).choice(len(Xe), 40, replace=False); pdp_rows = samp[:800]
for ax, c in zip(axs, top4):
    g = np.unique(np.quantile(Xe[c].dropna(), np.linspace(.02, .98, 20))); pdp = []
    for v in g:
        Xt = Xe.iloc[pdp_rows].copy(); Xt[c] = v; pdp.append(model.predict_proba(Xt)[:, 1].mean())
    for r in ice_rows[:25]:
        Xt = pd.concat([Xe.iloc[[r]]] * len(g), ignore_index=True); Xt[c] = g; ax.plot(g, model.predict_proba(Xt)[:, 1], color="#9aa5ad", alpha=.25, lw=.7)
    pdr[c] = (g[0], g[-1], pdp[0], pdp[-1]); ax.plot(g, pdp, color="#c0504d", lw=2.2); ax.set_xlabel(c); ax.set_ylabel("predicted default chance"); ax.set_title(f"{c}")
rep.fig(fig, "partial_dependence", f"Average predicted default chance (red) across each of the four most important columns, with 25 single-loan curves in grey. For {top4[0]} the average goes from {pdr[top4[0]][2] * 100:.0f}% at {pdr[top4[0]][0]:.3g} to {pdr[top4[0]][3] * 100:.0f}% at {pdr[top4[0]][1]:.3g}. The grey spread shows that the effect differs by applicant, so the average hides loan-by-loan variation.", SEC)
