# %% [markdown]
# # Loan and credit risk, part 2: simple rules first, then models, experiments and the cut-off
#
# Everything here uses only the **practice rows** (80%). The exam stays locked until notebook 03.
#
# **Plan**
# 1. **Simple rules first.** A one-line rule is the bar a model has to beat, or it has no reason to exist.
# 2. **Validation scheme and its noise.** 5-fold cross-validation (cut the practice rows into 5 parts, train on 4, score on the 5th, rotate). Repeating it with different cuts tells me how big a difference must be to count.
# 3. **Models** from plain logistic regression to boosted trees, and a credit-scorecard model.
# 4. **Experiments**, one change at a time, each against the same folds: what happens when the lender's own columns are removed, how to treat gaps, engineered columns, the renter cliff from notebook 01, class weights, monotone constraints, learning curve, and look-alike data.
# 5. **Tuning** with a small random search.
# 6. **The cut-off.** Turn scores into approve or refuse decisions under costs I state openly. These costs are **assumptions** and are not taken from the data.
#
# **Words.** **AUC** = the chance that a randomly chosen defaulter gets a higher risk score than a randomly chosen repayer (0.5 = coin flip, 1 = perfect). **Out-of-fold score** = a row's score from a model that never saw that row. **Brier score** = average squared gap between the predicted chance and what happened (lower is better). **ECE** = average gap between predicted and observed default rate across score groups.

# %%
import sys, pathlib, warnings, time, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from reportkit import Report, stage
from lcr import *
plt.rcParams["axes.formatter.limits"] = (-12, 12)   # plain numbers, no 1e6 multipliers
rep = Report("/tmp/lcr_smoke" if SMOKE else PROJ)
d_all, log, i_dev, i_ex = load()
dev = d_all.iloc[i_dev].reset_index(drop=True); y = dev.y.to_numpy()
X = design(dev); FL = folds(y, 5, SEED)
CLIFF = (dev.home.isin(["RENT", "OTHER"]) & (dev.pct > .3)).to_numpy()
B = 40 if SMOKE else 200
COL = {"logit": "#5c7c8a", "boost": "#c0504d", "other": "#c9a45c", "rule": "#9aa5ad"}
def dots(ax, res, colors=None, horizontal=True, xlabel="AUC across the 5 folds"):
    names = list(res); ys = np.arange(len(names))
    for k, n in enumerate(names):
        v = np.asarray(res[n]); c = (colors or {}).get(n, "#5c7c8a")
        ax.scatter(v, [k] * len(v), s=14, color=c, alpha=.5); ax.scatter(v.mean(), k, s=70, color=c, marker="D", edgecolor="k", zorder=3)
    ax.set_yticks(ys); ax.set_yticklabels(names, fontsize=8); ax.set_xlabel(xlabel); ax.invert_yaxis()
print("practice rows", len(dev), "| renter cliff rows", int(CLIFF.sum()), "| folds", [len(v) for _, v in FL])

# %% [markdown]
# ## 1. Simple rules first
# **Why:** "approve everyone" and one-column rules cost nothing. If a model only matches them, it adds nothing. I score each rule by AUC. For a rule that is a lookup (grade table, grade and prior-default table), the table is learned on 4 folds and scored on the 5th, so it gets no unfair look at the answers.

# %%
SEC = "1. Simple rules first"
def lookup_oof(cols):
    p = np.zeros(len(dev))
    for tr, va in FL:
        t = dev.iloc[tr].groupby(cols).y.mean(); key = dev.iloc[va][cols].apply(tuple, axis=1) if len(cols) > 1 else dev.iloc[va][cols[0]]
        p[va] = key.map(t).fillna(y[tr].mean()).to_numpy()
    return p
cliff_rule = np.where(CLIFF, 1.0, 0.0)
rules = {
    "approve everyone (all scores equal)": np.zeros(len(dev)),
    "grade letter (lookup table)": lookup_oof(["grade"]),
    "grade + home ownership (lookup)": lookup_oof(["grade", "home"]),
    "interest rate alone": X.rate.fillna(X.rate.median()).to_numpy(),
    "loan percent income alone": X.pct.to_numpy(),
    "low income alone": -X.log_income.to_numpy(),
    "renter cliff rule only (rent and pct > 0.30)": cliff_rule,
    "default on file alone": X.prior_default.to_numpy().astype(float),
}
rules["grade + cliff (grade table, cliff rows last)"] = rules["grade letter (lookup table)"] + 2 * cliff_rule
rule_auc = {k: roc_auc_score(y, v) if np.ptp(v) > 0 else .5 for k, v in rules.items()}
ra = pd.Series(rule_auc).sort_values()
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.barh(ra.index, ra.values, color=COL["rule"]); ax.axvline(.5, color="#222", lw=1)
for i, v in enumerate(ra.values): ax.text(v + .003, i, f"{v:.3f}", va="center", fontsize=8)
ax.set_xlim(.45, ra.max() + .06); ax.set_xlabel("AUC (practice rows, lookups from out-of-fold)"); ax.set_title("What one-line rules already achieve")
best_rule, best_rule_auc = ra.index[-1], ra.iloc[-1]
rep.fig(fig, "rule_auc", f"'Approve everyone' scores {ra['approve everyone (all scores equal)']:.3f} (a coin flip). The best one-line rule is '{best_rule}' at AUC {best_rule_auc:.3f}, and the grade table alone reaches {ra['grade letter (lookup table)']:.3f}. This is the bar a model has to clear.", SEC)
rep.result("best simple rule (practice, out-of-fold)", best_rule); rep.result("best simple rule AUC (practice)", round(float(best_rule_auc), 4))
rep.result("grade lookup AUC (practice)", round(float(ra["grade letter (lookup table)"]), 4))

# %%
fig, ax = plt.subplots(figsize=(6.2, 5.6))
for k, c in [("grade letter (lookup table)", "#5c7c8a"), ("interest rate alone", "#7fa6a0"), ("loan percent income alone", "#c9a45c"), ("grade + cliff (grade table, cliff rows last)", "#c0504d")]:
    f, t, _ = roc_curve(y, rules[k]); ax.plot(f, t, color=c, lw=1.6, label=f"{k.split(' (')[0]}  {rule_auc[k]:.3f}")
ax.plot([0, 1], [0, 1], "k:", lw=1); ax.set_xlabel("share of repayers refused"); ax.set_ylabel("share of defaulters refused"); ax.legend(fontsize=7.5, loc="lower right"); ax.set_title("ROC curves of four simple rules")
f, t, _ = roc_curve(y, rules["grade letter (lookup table)"]); i = np.argmin(np.abs(f - .1))
rep.fig(fig, "rule_roc", f"Refusing the riskiest grades until only 10% of repayers are turned away catches {t[i] * 100:.0f}% of defaulters. Adding the renter cliff on top lifts the grade table from {rule_auc['grade letter (lookup table)']:.3f} to {rule_auc['grade + cliff (grade table, cliff rows last)']:.3f}.", SEC)

# %% [markdown]
# ## 2. How noisy is my yardstick?
# **Why:** two models at AUC 0.920 and 0.921 are not different if cutting the folds another way moves the score by 0.003. I repeat 5-fold cross-validation with 5 different cuts for one fixed model (logistic regression) and look at the spread.

# %%
SEC = "2. Validation scheme"
reps = [fold_auc(logit(), X, y, folds(y, 5, 100 + s)) for s in range(5)]
rm = np.array([r.mean() for r in reps]); within = np.concatenate([r - r.mean() for r in reps]).std()
fig, ax = plt.subplots(figsize=(8, 3.8))
for k, r in enumerate(reps): ax.scatter([k] * 5, r, color="#5c7c8a", alpha=.55, s=18); ax.scatter(k, r.mean(), marker="D", s=70, color="#c0504d", edgecolor="k", zorder=3)
ax.set_xticks(range(5)); ax.set_xticklabels([f"cut {k + 1}" for k in range(5)]); ax.set_ylabel("AUC"); ax.set_title("Same model, five different ways of cutting into folds")
CUT_SD = float(rm.std(ddof=1)); FOLD_SD = float(within); NOISE = max(CUT_SD, FOLD_SD / np.sqrt(5))   # standard error of a 5-fold average
rep.fig(fig, "validation_noise", f"Re-cutting the folds moves the 5-fold average AUC by only {CUT_SD:.4f} (standard deviation over 5 cuts), but single folds vary by about {FOLD_SD:.3f}. A 5-fold average then has an error of about {NOISE:.4f} (single-fold spread divided by the square root of 5), and I treat gaps below that as noise.", SEC)
rep.result("5-fold AUC noise used (standard error)", round(NOISE, 5)); rep.result("single-fold AUC sd", round(FOLD_SD, 4))

# %% [markdown]
# ## 3. The model zoo
# **Why this list:** one plain linear model (can be explained to anyone), a credit-scorecard model (what banks use), a shallow tree (readable), a forest, and boosted trees (usually strongest on tables). The same 5 folds for all.

# %%
SEC = "3. Models"
zoo = {
    "logistic regression": logit(),
    "scorecard (binned, weights of evidence)": Scorecard(bins=8),
    "decision tree (depth 4)": DecisionTreeClassifier(max_depth=4, min_samples_leaf=50, random_state=SEED),
    "random forest (150 trees)": RandomForestClassifier(150, max_depth=10, min_samples_leaf=15, n_jobs=NJOBS, random_state=SEED),
    "boosted trees (LightGBM)": lgbm(),
}
Xf = X.copy()
t0 = {}; zres = {}; zp = {}
for n, m in zoo.items():
    t = time.time()
    if n.startswith("decision") or n.startswith("random"):
        Xin = Xf.fillna(Xf.median())
    else:
        Xin = Xf
    zres[n] = fold_auc(m, Xin, y, FL); t0[n] = time.time() - t
    zp[n] = oof(m, Xin, y, FL)
zdf = pd.DataFrame({"mean AUC": {k: v.mean() for k, v in zres.items()}, "sd": {k: v.std() for k, v in zres.items()}, "seconds": t0}); print(zdf.round(4))
fig, ax = plt.subplots(figsize=(9, 3.8)); dots(ax, zres, {n: COL["boost"] if "LightGBM" in n else COL["logit"] for n in zres}); ax.set_title("Five models, five folds each (diamond = mean)")
bz = zdf["mean AUC"].idxmax()
rep.fig(fig, "model_zoo", f"Best average AUC: {bz} at {zdf.loc[bz, 'mean AUC']:.4f}. Plain logistic regression gets {zdf.loc['logistic regression', 'mean AUC']:.4f} and the best rule got {best_rule_auc:.3f}. The gap from the best model to the worst of the five is {zdf['mean AUC'].max() - zdf['mean AUC'].min():.3f}, against a noise floor of {NOISE:.4f}.", SEC)
rep.result("model zoo best", bz); rep.result("model zoo best AUC (5-fold)", round(float(zdf.loc[bz, "mean AUC"]), 4))

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for n in zres: axs[0].scatter(t0[n], zres[n].mean(), s=90, color=COL["boost"] if "LightGBM" in n else COL["logit"]); axs[0].annotate(n.split(" (")[0], (t0[n], zres[n].mean()), fontsize=8, xytext=(4, 4), textcoords="offset points")
axs[0].set_xscale("log"); axs[0].set_xlabel("seconds for 5 folds (log)"); axs[0].set_ylabel("mean AUC"); axs[0].set_title("Skill against cost")
for n in ["logistic regression", "boosted trees (LightGBM)"]:
    f, t, _ = roc_curve(y, zp[n]); axs[1].plot(f, t, lw=1.6, label=f"{n}  {roc_auc_score(y, zp[n]):.3f}")
f, t, _ = roc_curve(y, rules["grade letter (lookup table)"]); axs[1].plot(f, t, lw=1.2, ls="--", color="#888", label=f"grade table  {rule_auc['grade letter (lookup table)']:.3f}")
axs[1].plot([0, 1], [0, 1], "k:", lw=1); axs[1].legend(fontsize=8, loc="lower right"); axs[1].set_xlabel("share of repayers refused"); axs[1].set_ylabel("share of defaulters refused"); axs[1].set_title("ROC on out-of-fold scores")
slow = max(t0, key=t0.get)
rep.fig(fig, "model_cost", f"{slow} takes {t0[slow]:.0f} s for its 5 folds and logistic regression {t0['logistic regression']:.1f} s. The boosted model beats the grade table by {zres['boosted trees (LightGBM)'].mean() - rule_auc['grade letter (lookup table)']:.3f} AUC.", SEC)

# %%
depths = list(range(1, 11)); td = {k: fold_auc(DecisionTreeClassifier(max_depth=k, min_samples_leaf=30, random_state=SEED), Xf.fillna(Xf.median()), y, FL) for k in depths}
tm = np.array([td[k].mean() for k in depths]); bm = zres["boosted trees (LightGBM)"].mean()
fig, ax = plt.subplots(figsize=(8, 4)); ax.errorbar(depths, tm, yerr=[td[k].std() for k in depths], fmt="o-", color="#5c7c8a", capsize=3, label="single decision tree"); ax.axhline(bm, color="#c0504d", ls="--", label=f"boosted trees {bm:.3f}"); ax.axhline(zres["logistic regression"].mean(), color="#9aa5ad", ls=":", label="logistic regression")
ax.set_xlabel("tree depth (number of yes/no questions in a row)"); ax.set_ylabel("5-fold AUC"); ax.legend(); ax.set_title("How many yes/no questions does it take?")
k90 = next((k for k in depths if tm[k - 1] >= bm - .01), None)
best = int(np.argmax(tm)) + 1; lr = zres["logistic regression"].mean()
rep.fig(fig, "tree_depth_rules", f"A tree with at most 4 yes/no questions in a row gets AUC {tm[3]:.3f}, against {lr:.3f} for logistic regression and {bm:.3f} for the boosted model. " + (f"It takes {k90} questions in a row to come within 0.01 of the boosted model." if k90 else f"No depth up to {depths[-1]} comes within 0.01 of the boosted model: the best tree (depth {best}) gets {tm[best - 1]:.3f}, {bm - tm[best - 1]:.3f} short."), SEC)
rep.result("depth of the shallowest tree within 0.01 AUC of boosted", k90 or f"none up to {depths[-1]}"); rep.result("best single tree AUC gap to boosted", round(float(bm - tm[best - 1]), 4)); rep.result("AUC of a depth-4 tree", round(float(tm[3]), 4))

# %%
sc = Scorecard(bins=6).fit(Xf[["pct", "log_income", "rate", "grade_num", "emp", "prior_default", "home_RENT", "age"]], y)
pts = pd.DataFrame([(c, k, w) for c in sc.cols for k, w in sc.woe[c].items()], columns=["column", "bin", "woe"])
coef = pd.Series(sc.lr.coef_[0], index=sc.cols).sort_values()
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
axs[0].barh(coef.index, coef.values, color="#5c7c8a"); axs[0].set_xlabel("weight in the final logistic step (on weights of evidence)"); axs[0].set_title("How much each column counts in the scorecard")
for c, col in [("pct", "#c0504d"), ("log_income", "#5c7c8a"), ("grade_num", "#c9a45c")]:
    w = pts[(pts.column == c) & (pts.bin >= 0)].sort_values("bin"); axs[1].plot(w.bin, w.woe, "o-", color=col, label=c)
axs[1].axhline(0, color="#222", lw=1); axs[1].set_xlabel("bin number (low to high values)"); axs[1].set_ylabel("weight of evidence (higher = more default)"); axs[1].legend(); axs[1].set_title("How the bins score")
rep.fig(fig, "scorecard_weights", f"In the scorecard {coef.index[-1]} counts most (weight {coef.iloc[-1]:.2f}) and {coef.index[0]} least (weight {coef.iloc[0]:.2f}). Weights of evidence make each column's effect readable bin by bin, which is why banks like this form.", SEC)

# %% [markdown]
# ## 4. Experiments, one change at a time
# For each experiment: the question, the guess, the result. All use the same 5 folds, and I call a difference real only if it beats the noise floor measured above.

# %%
SEC = "4. Experiments"
def lgb_cv(Xin, **kw): return fold_auc(lgbm(**kw), Xin, y, FL)
# E1 lender columns
e1 = {"all columns": lgb_cv(X), "without grade, rate and rate-missing flag": lgb_cv(X.drop(columns=LENDER)),
      "lender columns only (grade, rate, rate-missing)": lgb_cv(X[LENDER])}
e1l = {"all columns": fold_auc(logit(), X, y, FL), "without grade, rate and rate-missing flag": fold_auc(logit(), X.drop(columns=LENDER), y, FL), "lender columns only (grade, rate, rate-missing)": fold_auc(logit(), X[LENDER], y, FL)}
fig, axs = plt.subplots(1, 2, figsize=(12, 3.6), sharey=True)
dots(axs[0], e1, {k: COL["boost"] for k in e1}); axs[0].set_title("Boosted trees"); dots(axs[1], e1l, {k: COL["logit"] for k in e1l}); axs[1].set_title("Logistic regression")
dr = e1["all columns"].mean() - e1["without grade, rate and rate-missing flag"].mean(); dl = e1l["all columns"].mean() - e1l["without grade, rate and rate-missing flag"].mean()
rep.fig(fig, "exp_lender_columns", f"Taking the grade and rate away costs the boosted model {dr:.3f} AUC and the logistic model {dl:.3f}. The three lender columns alone reach {e1['lender columns only (grade, rate, rate-missing)'].mean():.3f} (boosted). A model that ignores the lender's own opinion keeps {e1['without grade, rate and rate-missing flag'].mean():.3f}.", SEC)
rep.result("AUC drop when lender columns removed (boosted)", round(float(dr), 4)); rep.result("AUC without lender columns (boosted)", round(float(e1["without grade, rate and rate-missing flag"].mean()), 4))

# E2 missing handling
Xm = X.copy()
e2 = {"LightGBM sees the gaps": lgb_cv(X), "fill with median + keep missing flags (logistic)": fold_auc(logit(), X, y, FL),
      "fill with median, drop flags (logistic)": fold_auc(logit(), X.drop(columns=["rate_missing", "emp_missing"]), y, FL),
      "drop columns rate and emp (logistic)": fold_auc(logit(), X.drop(columns=["rate", "rate_missing", "emp", "emp_missing"]), y, FL)}
keep = ~(dev.rate.isna() | dev.emp.isna()).to_numpy()
fl_keep = [(tr[keep[tr]], va[keep[va]]) for tr, va in FL]
e2["drop rows with a gap, score the rest (logistic)"] = fold_auc(logit(), X, y, fl_keep)
fig, ax = plt.subplots(figsize=(9, 3.8)); dots(ax, e2); ax.set_title("Five ways of handling empty cells")
e2m = pd.Series({k: v.mean() for k, v in e2.items()})
rep.fig(fig, "exp_missing", f"Median fill with flags ({e2m.iloc[1]:.4f}) against no flags ({e2m.iloc[2]:.4f}) differs by {e2m.iloc[1] - e2m.iloc[2]:+.4f}. Dropping the rate and job-length columns gives {e2m.iloc[3]:.4f}. Dropping rows with gaps changes the rows being scored, so its {e2m.iloc[4]:.4f} cannot be compared directly.", SEC)
rep.result("missing handling: flags minus no flags (logistic AUC)", round(float(e2m.iloc[1] - e2m.iloc[2]), 4))

# E3 transforms
Xr = X.copy(); Xr["log_income"] = 10 ** Xr.log_income
e3 = {"income on a log scale": fold_auc(logit(), X, y, FL), "income as is": fold_auc(logit(), Xr, y, FL)}
# E4 engineered
Xe_ = design(dev, extra=True)
e4 = {"base columns (logistic)": e3["income on a log scale"], "base + engineered (logistic)": fold_auc(logit(), Xe_, y, FL), "base columns (boosted)": e1["all columns"], "base + engineered (boosted)": lgb_cv(Xe_)}
fig, axs = plt.subplots(1, 2, figsize=(12, 3.4)); dots(axs[0], e3); axs[0].set_title("Log income against raw income (logistic)"); dots(axs[1], e4); axs[1].set_title("Four engineered columns added")
g3 = e3["income on a log scale"].mean() - e3["income as is"].mean(); g4 = e4["base + engineered (boosted)"].mean() - e4["base columns (boosted)"].mean(); g4l = e4["base + engineered (logistic)"].mean() - e4["base columns (logistic)"].mean()
rep.fig(fig, "exp_transform_features", f"Log income beats raw income by {g3:+.4f} AUC in the logistic model. The four engineered columns (rate versus grade peers, history as share of life, income left after the loan, log amount) change the boosted model by {g4:+.4f} and the logistic one by {g4l:+.4f}; the noise floor is {NOISE:.4f}.", SEC)
rep.result("engineered columns effect on boosted AUC", round(float(g4), 4))

# %% [markdown]
# **The renter cliff, as an experiment.** Notebook 01 found that every renter with loan percent income over 0.30 defaulted. Two questions: how much of the model's AUC is just that cliff, and what is the skill on everyone else?

# %%
p_all = zp["boosted trees (LightGBM)"]
nc = ~CLIFF
auc_nc = roc_auc_score(y[nc], p_all[nc]); auc_all = roc_auc_score(y, p_all)
sub = np.where(nc)[0]; pos = {j: k for k, j in enumerate(sub)}
fl_nc = [(np.array([pos[i] for i in tr if i in pos]), np.array([pos[i] for i in va if i in pos])) for tr, va in FL]
p_nc_only = oof(lgbm(), X.iloc[sub].reset_index(drop=True), y[sub], fl_nc)
auc_nc_trained = roc_auc_score(y[sub], p_nc_only)
rate_nc = {"grade table": roc_auc_score(y[nc], rules["grade letter (lookup table)"][nc]), "interest rate alone": roc_auc_score(y[nc], rules["interest rate alone"][nc]), "loan percent income alone": roc_auc_score(y[nc], rules["loan percent income alone"][nc])}
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2))
for lab, pv, yy, c in [("all rows", p_all, y, "#c0504d"), ("without the cliff rows", p_all[nc], y[nc], "#5c7c8a")]:
    f, t, _ = roc_curve(yy, pv); axs[0].plot(f, t, lw=1.7, color=c, label=f"{lab}  {roc_auc_score(yy, pv):.3f}")
axs[0].plot([0, 1], [0, 1], "k:", lw=1); axs[0].legend(loc="center right"); axs[0].set_xlabel("share of repayers refused"); axs[0].set_ylabel("share of defaulters refused"); axs[0].set_title("Boosted model (out-of-fold)")
bars = {"all rows": auc_all, "cliff rows removed": auc_nc, "cliff removed, retrained": auc_nc_trained, **{f"{k} (no cliff rows)": v for k, v in rate_nc.items()}}
axs[1].barh(list(bars)[::-1], list(bars.values())[::-1], color=["#9aa5ad"] * 3 + ["#5c7c8a", "#5c7c8a", "#c0504d"]); axs[1].set_xlim(.5, 1); axs[1].set_xlabel("AUC"); axs[1].set_title("Skill with and without the cliff")
for i, v in enumerate(list(bars.values())[::-1]): axs[1].text(v + .004, i, f"{v:.3f}", va="center", fontsize=8)
share = CLIFF.sum() / len(y) * 100
rep.fig(fig, "exp_cliff", f"The cliff rows are {share:.1f}% of practice rows but {y[CLIFF].sum() / y.sum() * 100:.0f}% of defaults. Without them the boosted model's AUC drops from {auc_all:.3f} to {auc_nc:.3f}; the same rows give {rate_nc['grade table']:.3f} for the grade table. Skill on everyone else is the more honest number.", SEC)
rep.result("AUC of boosted model, all practice rows (out-of-fold)", round(float(auc_all), 4)); rep.result("AUC of boosted model without cliff rows", round(float(auc_nc), 4))
rep.result("cliff rows share of practice rows %", round(float(share), 2))

# %%
# E6 class weights, E7 monotone, E8 learning curve
def cal_stats(p): return brier_score_loss(y, p), ece(y, p)
mono = [0] * X.shape[1]
for c, s in {"grade_num": 1, "rate": 1, "pct": 1, "prior_default": 1, "log_income": -1}.items(): mono[list(X.columns).index(c)] = s
variants = {"plain boosted": lgbm(), "balanced class weights": lgbm(class_weight="balanced"), "monotone constraints": lgbm(monotone_constraints=mono)}
e6 = {}; cs = {}
for n, m in variants.items():
    e6[n] = fold_auc(m, X, y, FL); cs[n] = cal_stats(oof(m, X, y, FL))
fig, axs = plt.subplots(1, 3, figsize=(14, 3.6)); dots(axs[0], e6); axs[0].set_title("AUC")
axs[1].bar(range(3), [cs[n][0] for n in variants], color="#5c7c8a"); axs[1].set_xticks(range(3)); axs[1].set_xticklabels([n.replace(" ", "\n", 1) for n in variants], fontsize=8); axs[1].set_title("Brier score (lower is better)")
axs[2].bar(range(3), [cs[n][1] for n in variants], color="#c9a45c"); axs[2].set_xticks(range(3)); axs[2].set_xticklabels([n.replace(" ", "\n", 1) for n in variants], fontsize=8); axs[2].set_title("Calibration gap, ECE (lower is better)")
rep.fig(fig, "exp_weights_monotone", f"Balanced class weights change AUC by {e6['balanced class weights'].mean() - e6['plain boosted'].mean():+.4f} but push the calibration gap from {cs['plain boosted'][1]:.3f} to {cs['balanced class weights'][1]:.3f}: the scores stop being honest probabilities. Monotone constraints (risk only rises with grade, rate, loan burden and prior default, and only falls with income) change AUC by {e6['monotone constraints'].mean() - e6['plain boosted'].mean():+.4f}.", SEC)
rep.result("class weights: ECE plain vs balanced", f"{cs['plain boosted'][1]:.4f} vs {cs['balanced class weights'][1]:.4f}")

sizes = [.1, .2, .4, .6, .8, 1.0]; rng = np.random.default_rng(1); lc = {"logistic": [], "boosted": []}
for f in sizes:
    a, b = [], []
    for tr, va in FL:
        s = rng.choice(tr, int(len(tr) * f), replace=False); a.append(roc_auc_score(y[va], logit().fit(X.iloc[s], y[s]).predict_proba(X.iloc[va])[:, 1])); b.append(roc_auc_score(y[va], lgbm().fit(X.iloc[s], y[s]).predict_proba(X.iloc[va])[:, 1]))
    lc["logistic"].append(a); lc["boosted"].append(b)
fig, ax = plt.subplots(figsize=(8, 4))
for n, c in [("logistic", COL["logit"]), ("boosted", COL["boost"])]:
    m = np.array([np.mean(v) for v in lc[n]]); s = np.array([np.std(v) for v in lc[n]]); ax.plot([int(len(FL[0][0]) * f) for f in sizes], m, "o-", color=c, label=n); ax.fill_between([int(len(FL[0][0]) * f) for f in sizes], m - s, m + s, color=c, alpha=.15)
ax.set_xlabel("training rows"); ax.set_ylabel("AUC on the held-out fold"); ax.legend(); ax.set_title("Does more data help?")
gain = np.mean(lc["boosted"][-1]) - np.mean(lc["boosted"][sizes.index(.6)])
rep.fig(fig, "learning_curve", f"Going from 60% to 100% of the training rows adds {gain:.4f} AUC for the boosted model. " + ("The curve is nearly flat by then, so collecting more of the same rows would give little." if gain < .005 else "The curve is still climbing, so more rows of the same kind would likely help."), SEC)
rep.result("learning curve: boosted AUC gain from 60% to 100% of rows", round(float(gain), 4))

# %% [markdown]
# **Look-alike data as an experiment.** Notebook 00 showed the look-alike file has the same columns and a different default rate (14% against 22%). Two tests: (a) train only on look-alike rows and score real practice rows, (b) add look-alike rows to each training fold.

# %%
syn_raw = pd.read_csv(DATA / "synthetic.csv").rename(columns=RENAME).drop(columns="id")
if SMOKE: syn_raw = syn_raw.sample(5000, random_state=1)
syn, _ = clean(syn_raw); syn = syn.reset_index(drop=True); Xs = design(syn); ys = syn.y.to_numpy()
ms = lgbm().fit(Xs, ys); p_syn = ms.predict_proba(X)[:, 1]
auc_syn = roc_auc_score(y, p_syn); auc_syn_nc = roc_auc_score(y[nc], p_syn[nc])
aug = []
for tr, va in FL:
    Xa = pd.concat([X.iloc[tr], Xs.sample(min(20000, len(Xs)), random_state=1)]); ya = np.concatenate([y[tr], ys[Xs.sample(min(20000, len(Xs)), random_state=1).index]])
    aug.append(roc_auc_score(y[va], lgbm().fit(Xa, ya).predict_proba(X.iloc[va])[:, 1]))
plain = e1["all columns"]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.8))
dots(axs[0], {"real rows only": plain, "real + 20,000 look-alike rows": np.array(aug)}); axs[0].set_title("Adding look-alike rows to training")
axs[1].hist(p_syn[y == 0], bins=40, alpha=.6, density=True, label="repaid", color="#5c7c8a"); axs[1].hist(p_syn[y == 1], bins=40, alpha=.6, density=True, label="defaulted", color="#c0504d")
axs[1].set_xlabel("score from a model trained on look-alike rows only"); axs[1].set_ylabel("density"); axs[1].legend(); axs[1].set_title(f"Look-alike model on real rows: AUC {auc_syn:.3f}")
rep.fig(fig, "exp_synthetic", f"A model trained only on look-alike rows scores AUC {auc_syn:.3f} on real practice rows ({auc_syn_nc:.3f} without the cliff rows), against {plain.mean():.3f} for training on real rows. Adding 20,000 look-alike rows to real training changes the average by {np.mean(aug) - plain.mean():+.4f}. Their mean score is {p_syn.mean() * 100:.1f}%, against {y.mean() * 100:.1f}% real defaults.", SEC)
rep.result("train on look-alike only, AUC on real practice rows", round(float(auc_syn), 4)); rep.result("real + look-alike training, AUC change", round(float(np.mean(aug) - plain.mean()), 4))

# %% [markdown]
# ## 5. Tuning
# **Why a small random search:** 14 random settings of the boosted model, 3 folds each. The practice rows are small (about 26,000), so a tight search would only fit noise. I keep the setting with the best mean AUC, then compare it with the default.

# %%
SEC = "5. Tuning"
rs = np.random.default_rng(7); FL3 = folds(y, 3, 11); trials = []
with stage("random search", 600):
    for t in range(6 if SMOKE else 14):
        p = dict(num_leaves=int(rs.choice([4, 7, 15, 31, 63])), learning_rate=float(rs.choice([.02, .04, .08])), n_estimators=int(rs.choice([150, 300, 500])),
                 min_child_samples=int(rs.choice([20, 40, 80, 160])), reg_lambda=float(rs.choice([0, 1, 5, 20])), colsample_bytree=float(rs.choice([.5, .8, 1.0])))
        a = fold_auc(lgbm(**p), X, y, FL3); trials.append({**p, "auc": a.mean(), "sd": a.std()})
tr_df = pd.DataFrame(trials).sort_values("auc", ascending=False).reset_index(drop=True); print(tr_df.round(4).head(6).to_string())
best = tr_df.iloc[0]; BEST = {k: (int(best[k]) if k in ("num_leaves", "n_estimators", "min_child_samples") else float(best[k])) for k in ["num_leaves", "learning_rate", "n_estimators", "min_child_samples", "reg_lambda", "colsample_bytree"]}
default3 = fold_auc(lgbm(), X, y, FL3).mean()
fig, axs = plt.subplots(1, 2, figsize=(12, 4))
axs[0].scatter(range(len(tr_df)), tr_df.auc, s=60, color=["#c0504d"] + ["#5c7c8a"] * (len(tr_df) - 1)); axs[0].errorbar(range(len(tr_df)), tr_df.auc, yerr=tr_df.sd, fmt="none", ecolor="#999", lw=1); axs[0].axhline(default3, color="#222", ls="--", lw=1, label=f"default setting {default3:.4f}")
axs[0].set_xlabel("setting, best first"); axs[0].set_ylabel("3-fold AUC"); axs[0].legend(); axs[0].set_title("Fourteen random settings")
sc_ = axs[1].scatter(tr_df.num_leaves, tr_df.learning_rate * tr_df.n_estimators, c=tr_df.auc, cmap="viridis", s=90); axs[1].set_xscale("log", base=2); axs[1].set_xlabel("leaves per tree"); axs[1].set_ylabel("learning rate x trees (total push)"); plt.colorbar(sc_, ax=axs[1], label="AUC"); axs[1].set_title("Which regions work")
rep.fig(fig, "tuning_search", f"Best setting: {BEST['num_leaves']} leaves, learning rate {BEST['learning_rate']}, {BEST['n_estimators']} trees, AUC {best.auc:.4f} against {default3:.4f} for the default. The spread across all {len(tr_df)} settings is {tr_df.auc.max() - tr_df.auc.min():.4f}; the winner's edge over the default is {best.auc - default3:+.4f}, which is {'above' if best.auc - default3 > NOISE else 'inside'} the noise floor.", SEC)
rep.result("tuned boosted settings", json.dumps(BEST)); rep.result("tuned AUC (3-fold)", round(float(best.auc), 4)); rep.result("default AUC (3-fold)", round(float(default3), 4))

# %%
FINAL = lgbm(**BEST); final_cv = fold_auc(FINAL, X, y, FL); p_final = oof(FINAL, X, y, FL)
Cs = [.001, .01, .1, 1, 10]; cres = {c: fold_auc(logit(C=c), X, y, FL).mean() for c in Cs}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].plot(range(len(Cs)), list(cres.values()), "o-", color="#5c7c8a"); axs[0].set_xticks(range(len(Cs))); axs[0].set_xticklabels([str(c) for c in Cs]); axs[0].set_xlabel("logistic regression strength C (higher = less shrinkage)"); axs[0].set_ylabel("5-fold AUC"); axs[0].set_title("Logistic regression: how much shrinkage")
dots(axs[1], {"logistic regression": zres["logistic regression"], "scorecard": zres["scorecard (binned, weights of evidence)"], "boosted, default": zres["boosted trees (LightGBM)"], "boosted, tuned": final_cv}); axs[1].set_title("Final contenders")
fin_best = max([("boosted, tuned", final_cv.mean()), ("logistic regression", zres["logistic regression"].mean())], key=lambda t: t[1])
rep.fig(fig, "final_contenders", f"Logistic regression is best at C={max(cres, key=cres.get)} ({max(cres.values()):.4f}). The tuned boosted model averages {final_cv.mean():.4f}, which is {final_cv.mean() - zres['logistic regression'].mean():+.4f} against logistic regression and {final_cv.mean() - zres['boosted trees (LightGBM)'].mean():+.4f} against the default boosted model.", SEC)
rep.result("final model", "boosted trees (LightGBM), tuned settings"); rep.result("final model AUC (5-fold, practice)", round(float(final_cv.mean()), 4))

# %% [markdown]
# ## 6. The cut-off, in money
# A cut-off turns a score into a decision: **approve if the default score is below the cut-off, refuse otherwise.** To say what makes money I must price the two kinds of mistake. The data has no payment history, so **these prices are my assumptions**, stated here and tested for sensitivity below:
# * A loan that repays earns **interest for 3 years**: `amount x interest rate x 3` (missing rates are filled with the median rate of the grade). Terms are not in the file; 3 years is a guess.
# * A loan that defaults loses **60% of the amount** (40% is recovered). Again a guess.
# * Refused applicants earn and lose nothing. There is no cost for refusing a good customer beyond the profit not made.
#
# **A catch to remember:** the file only contains people who were approved by someone and whose outcome is known. People who were refused are missing, so any profit number here describes a lender who used the old approval rule. It does not show what would happen if the cut-off reached applicants the old rule never approved.

# %%
SEC = "6. The cut-off"
RATE_FILL = dev.groupby("grade").rate.median().to_dict()
G, L = money(dev, RATE_FILL)
p_use = p_final
cut_p, curve, grid = best_cut(y, p_use, G, L)
per_loan = G / (G + L)
pol = {"approve everyone": profit(y, p_use, G, L, 2.0), "refuse grades D to G": profit(y, np.where(dev.grade.isin(list("DEFG")), 1.0, 0.0), G, L, .5),
       "refuse renters above 0.30 only": profit(y, cliff_rule, G, L, .5), "model, one cut-off": profit(y, p_use, G, L, cut_p), "model, per-loan break-even": profit(y, p_use, G, L, per_loan),
       "perfect foresight (upper bound)": float(G[y == 0].sum())}
per1000 = {k: v / len(y) * 1000 for k, v in pol.items()}
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2))
axs[0].plot(grid, curve / len(y) * 1000, color="#c0504d", lw=2); axs[0].axvline(cut_p, color="#222", ls="--", lw=1); axs[0].axhline(0, color="#999", lw=1)
axs[0].set_xlabel("cut-off: approve if default score is below this"); axs[0].set_ylabel("profit per 1,000 applicants"); axs[0].set_title("Profit against cut-off (practice rows, out-of-fold scores)")
nm = list(per1000)[::-1]; axs[1].barh(nm, [per1000[k] for k in nm], color=["#9aa5ad", "#c0504d", "#c0504d", "#9aa5ad", "#9aa5ad", "#9aa5ad"][::-1] if False else ["#5c7c8a"] * len(nm))
for i, k in enumerate(nm): axs[1].text(per1000[k], i, f" {per1000[k]:,.0f}", va="center", fontsize=8)
axs[1].set_xlabel("profit per 1,000 applicants (assumed costs, file's currency)"); axs[1].set_title("Policies compared")
rep.fig(fig, "profit_curve_policies", f"Profit peaks at a cut-off of {cut_p:.2f}: {per1000['model, one cut-off']:,.0f} per 1,000 applicants against {per1000['approve everyone']:,.0f} for approving everyone and {per1000['refuse grades D to G']:,.0f} for refusing grades D to G. A per-loan break-even rule gives {per1000['model, per-loan break-even']:,.0f}. Perfect foresight would give {per1000['perfect foresight (upper bound)']:,.0f}.", SEC)
for k, v in per1000.items(): rep.result(f"profit per 1,000 applicants: {k}", round(float(v), 0))
rep.result("chosen cut-off", round(cut_p, 2)); rep.result("tuned model, cut-off chosen on practice out-of-fold scores", "yes")
rep.result("assumed years of interest", ASSUME["years_of_interest"]); rep.result("assumed share of principal lost on default", ASSUME["loss_given_default"])
rep.result("assumed rate fill by grade", json.dumps({k: round(v, 3) for k, v in RATE_FILL.items()}))

# %%
ap = p_use < cut_p
tab = pd.DataFrame({"approved": [ap.sum(), (~ap).sum()], "defaults": [y[ap].sum(), y[~ap].sum()]}, index=["approved", "refused"]); tab["default rate"] = tab.defaults / tab.approved
conf = np.array([[((y == 0) & ap).sum(), ((y == 1) & ap).sum()], [((y == 0) & ~ap).sum(), ((y == 1) & ~ap).sum()]])
fig, axs = plt.subplots(1, 2, figsize=(11.5, 3.9))
sns.heatmap(conf, annot=[[f"{v:,}\n{v / len(y) * 100:.1f}%" for v in r] for r in conf], fmt="", cmap="Blues", cbar=False, ax=axs[0], xticklabels=["repaid", "defaulted"], yticklabels=["approved", "refused"]); axs[0].set_title(f"Outcomes at cut-off {cut_p:.2f}")
g_a, l_a = G[ap & (y == 0)].sum(), L[ap & (y == 1)].sum(); g_m = G[~ap & (y == 0)].sum(); l_s = L[~ap & (y == 1)].sum()
parts = {"interest earned on\nrepaid loans": g_a, "loss on approved\ndefaults": -l_a, "interest given up on\nrefused good loans": -g_m, "loss avoided on\nrefused defaults": l_s}
axs[1].bar(range(4), [v / len(y) * 1000 for v in parts.values()], color=["#5c7c8a", "#c0504d", "#c9a45c", "#7fa6a0"]); axs[1].set_xticks(range(4)); axs[1].set_xticklabels(list(parts), fontsize=8); axs[1].axhline(0, color="#222", lw=1); axs[1].set_ylabel("per 1,000 applicants"); axs[1].set_title("Where the money comes from and goes")
rep.fig(fig, "decision_table", f"At cut-off {cut_p:.2f} the lender approves {ap.mean() * 100:.0f}% of applicants and {tab.loc['approved', 'default rate'] * 100:.1f}% of those approved default, against {tab.loc['refused', 'default rate'] * 100:.0f}% of the refused. Refusing costs {g_m / len(y) * 1000:,.0f} of interest per 1,000 applicants, and avoids {l_s / len(y) * 1000:,.0f} of losses.", SEC)
rep.result("share approved at chosen cut-off %", round(float(ap.mean() * 100), 1)); rep.result("default rate among approved (practice) %", round(float(tab.loc['approved', 'default rate'] * 100), 2))

# %%
lgds = [.3, .45, .6, .75, .9]; yrs = [1, 2, 3, 4, 5]; BC = np.zeros((5, 5)); BP = np.zeros((5, 5))
for a, lg in enumerate(lgds):
    for b, yr in enumerate(yrs):
        g_, l_ = money(dev, RATE_FILL, years=yr, lgd=lg); c, v, _ = best_cut(y, p_use, g_, l_); BC[a, b] = c; BP[a, b] = v.max() / len(y) * 1000
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4))
sns.heatmap(pd.DataFrame(BC, index=[f"{int(l * 100)}%" for l in lgds], columns=yrs), annot=True, fmt=".2f", cmap="viridis", ax=axs[0], cbar_kws={"label": "best cut-off"}); axs[0].set_xlabel("years of interest earned"); axs[0].set_ylabel("share of principal lost"); axs[0].set_title("Best cut-off under other assumptions")
sns.heatmap(pd.DataFrame(BP, index=[f"{int(l * 100)}%" for l in lgds], columns=yrs), annot=True, fmt=".0f", cmap="YlGn", ax=axs[1], cbar_kws={"label": "profit per 1,000 applicants"}); axs[1].set_xlabel("years of interest earned"); axs[1].set_ylabel("share of principal lost"); axs[1].set_title("Best profit under other assumptions")
rep.fig(fig, "cutoff_sensitivity", f"The best cut-off ranges from {BC.min():.2f} (heavy losses, short interest) to {BC.max():.2f} (light losses, long interest) over this grid, so it depends heavily on the two guessed costs. Profit stays positive in {int((BP > 0).sum())} of 25 cells.", SEC)
rep.result("best cut-off range over cost grid", f"{BC.min():.2f} to {BC.max():.2f}")

# %% [markdown]
# ## 7. Dirty rows: how much does leaving them in change the score?
# **Why this matters:** the file has exact duplicate rows, impossible ages and job lengths, and a few extreme incomes. A common shortcut is to skip cleaning. With random folds, a duplicate can sit in training and in the held-out fold at once, so the model is "tested" on a row it has seen. This experiment measures how much each oddity moves the AUC. To keep the exam locked, I use only raw rows that are not copies of an exam row.

# %%
SEC = "7. Dirty rows"
raw_all = load_raw(); ex_keys = set(map(tuple, d_all.iloc[i_ex][list(RENAME.values())].itertuples(index=False)))
mask_ex = np.array([tuple(r) in ex_keys for r in raw_all[list(RENAME.values())].itertuples(index=False)])
raw_dev = raw_all[~mask_ex].reset_index(drop=True)
def auc5(df):
    df = df.reset_index(drop=True)
    return fold_auc(lgbm(), design(df), df.y.to_numpy(), folds(df.y.to_numpy(), 5, SEED))
imp_mask = (raw_dev.age > 100) | (raw_dev.emp > 60)
variants = {"everything left in": raw_dev, "impossible ages and jobs removed": raw_dev[~imp_mask], "duplicates removed": raw_dev[~raw_dev.duplicated()],
            "both removed (the cleaning used here)": raw_dev[~imp_mask & ~raw_dev.duplicated()],
            "both removed + incomes of 1 million or more removed": raw_dev[~imp_mask & ~raw_dev.duplicated() & (raw_dev.income < 1_000_000)]}
vr = {k: auc5(v) for k, v in variants.items()}; vm = pd.Series({k: v.mean() for k, v in vr.items()})
hi_inc = raw_dev[raw_dev.income >= 1_000_000]
fig, axs = plt.subplots(1, 2, figsize=(12.5, 3.9)); dots(axs[0], vr); axs[0].set_title("5-fold AUC with different amounts of cleaning")
axs[1].scatter(raw_dev.age.clip(upper=70), raw_dev.income, s=4, alpha=.25, color="#9aa5ad"); axs[1].scatter(hi_inc.age.clip(upper=70), hi_inc.income, s=30, color="#c0504d", label=f"income of 1 million or more ({len(hi_inc)} rows)")
axs[1].set_yscale("log"); axs[1].set_xlabel("age (cut at 70)"); axs[1].set_ylabel("income (log)"); axs[1].legend(fontsize=8); axs[1].set_title("Where the extreme incomes sit")
dup_infl = vm["duplicates removed"] - vm["everything left in"]
rep.fig(fig, "exp_dirty_rows", f"Leaving every oddity in gives AUC {vm.iloc[0]:.4f} against {vm.iloc[3]:.4f} after cleaning (difference {vm.iloc[0] - vm.iloc[3]:+.4f}). Leaving the duplicates in moves it by {-dup_infl:+.4f}, which is {'above' if abs(dup_infl) > NOISE else 'inside'} the noise floor of {NOISE:.4f}. The {len(hi_inc)} incomes of a million or more include {int((hi_inc.age < 30).sum())} applicants under 30 and {int((hi_inc.emp < 3).sum())} with under 3 years in their job, so typing mistakes cannot be ruled out; removing them changes AUC by {vm.iloc[4] - vm.iloc[3]:+.4f}.", SEC)
rep.result("AUC change from cleaning: everything left in minus cleaned", round(float(vm.iloc[0] - vm.iloc[3]), 4)); rep.result("incomes of a million or more (rows)", len(hi_inc))

# %% [markdown]
# ## 8. The "I do not know" option: prediction sets with conformal prediction
# **The idea nobody asked the model for.** A score near 0.4 and a score of 0.02 are very different, but a plain cut-off treats both as a firm answer. **Conformal prediction** wraps the model so each applicant gets a *set* of answers that is guaranteed to contain the true outcome a chosen share of the time (when the new applicant looks like the ones used to calibrate):
# * set `{repays}` only: **approve**
# * set `{defaults}` only: **decline**
# * set `{repays, defaults}` (the model cannot tell) or the empty set (the model is surprised by both): **refer to a person**.
#
# **How it is built here (class by class, "Mondrian" split conformal).** For each known loan I take `1 - (the model's chance of the true outcome)` as its *strangeness*. For the repayers I find the strangeness that 90% of known repayers fall under, and the same for defaulters. A new loan keeps an answer if its strangeness for that answer is below that level. Doing this per class means the guarantee holds **for defaulters and for repayers separately** (about 90% of real defaulters will have `defaults` inside their set), which matters because defaulters are the minority. I use the practice rows' out-of-fold scores as the known loans. `alpha` = the allowed miss rate per class.
#
# **Pricing a referral (assumptions, stated).** A person looks at the file and makes the right call 80% of the time; the other 20% the cut-off rule decides. Each referral costs a fixed review fee (base 150 in the file's currency; 50 to 1,000 tested). The review desk can take at most **10% of applications**. All three numbers are guesses.

# %%
SEC = "8. Approve, decline or refer"
rng2 = np.random.default_rng(5); half = rng2.random(len(y)) < .5
def sets_eval(alpha, cal, ev):
    q = conformal_q(p_final[cal], y[cal], alpha); c = conf_sets(p_final[ev], q); return c
alphas = np.round(np.arange(.02, .51, .02), 2); share = {k: [] for k in range(4)}; cov0, cov1, err_dec = [], [], []
for a in alphas:
    cs = []
    for cal, ev in ((half, ~half), (~half, half)):
        c = sets_eval(a, cal, ev); yy = y[ev]; cs.append((c, yy))
    c = np.concatenate([x[0] for x in cs]); yy = np.concatenate([x[1] for x in cs])
    for k in range(4): share[k].append((c == k).mean())
    cov0.append(((c == 0) | (c == 2))[yy == 0].mean()); cov1.append(((c == 1) | (c == 2))[yy == 1].mean())
    dec = (c == 0) | (c == 1); err_dec.append(((c == 0) & (yy == 1)).sum() / max(1, ((c == 0)).sum()))
cov0, cov1, err_dec = map(np.array, (cov0, cov1, err_dec)); refer = np.array(share[2]) + np.array(share[3])
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
axs[0].stackplot(alphas, np.array(share[0]) * 100, np.array(share[1]) * 100, np.array(share[2]) * 100, np.array(share[3]) * 100, colors=["#7fa6a0", "#c0504d", "#c9a45c", "#9aa5ad"], labels=["approve", "decline", "refer (cannot tell)", "refer (neither fits)"])
axs[0].set_xlabel("allowed miss rate per class (alpha)"); axs[0].set_ylabel("share of applicants (%)"); axs[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2); axs[0].set_title("What happens to applicants")
axs[1].plot(alphas, cov0 * 100, "o-", color="#5c7c8a", label="repayers whose set contains 'repays'"); axs[1].plot(alphas, cov1 * 100, "o-", color="#c0504d", label="defaulters whose set contains 'defaults'"); axs[1].plot(alphas, (1 - alphas) * 100, "k:", label="promised (1 - alpha)")
axs[1].set_xlabel("alpha"); axs[1].set_ylabel("coverage on rows not used for calibration (%)"); axs[1].legend(fontsize=7.5); axs[1].set_title("Is the promise kept? (two-way split of practice rows)")
axs[2].plot(refer * 100, err_dec * 100, "o-", color="#c0504d"); axs[2].set_xlabel("share referred (%)"); axs[2].set_ylabel("approved loans that default (%)"); axs[2].set_title("More referrals, safer approvals")
a_i = int(np.argmin(np.abs(alphas - .1)))
rep.fig(fig, "conformal_coverage", f"At alpha 0.10 the promise holds: {cov0[a_i] * 100:.1f}% of repayers and {cov1[a_i] * 100:.1f}% of defaulters have their true answer in the set (promised 90%). {refer[a_i] * 100:.1f}% of applicants are referred ({share[2][a_i] * 100:.1f}% cannot tell, {share[3][a_i] * 100:.1f}% neither fits), and {err_dec[a_i] * 100:.1f}% of auto-approved loans default, against {y.mean() * 100:.1f}% of all loans.", SEC)
rep.result("conformal coverage of repayers at alpha 0.10 (practice halves) %", round(float(cov0[a_i] * 100), 1)); rep.result("conformal coverage of defaulters at alpha 0.10 (practice halves) %", round(float(cov1[a_i] * 100), 1))

# %%
H_REF = .8; COSTS = [50, 150, 400, 1000]; BASE_COST = 150; ALPHA_MAX = .2; CAP = .10   # alpha capped at 0.2 (sets keep at least 80% coverage) and reviewers can take at most 10% of applications
base_profit = profit(y, p_final, G, L, cut_p) / len(y) * 1000
fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.2)); best_alpha = {}; vcur = {}
for cst, col in zip(COSTS, ["#7fa6a0", "#5c7c8a", "#c9a45c", "#c0504d"]):
    v = []
    for a in alphas:
        tot = 0
        for cal, ev in ((half, ~half), (~half, half)):
            c = sets_eval(a, cal, ev); tot += referral_profit(y[ev], p_final[ev], G[ev], L[ev], cut_p, c, cst, H_REF).sum()
        v.append(tot / len(y) * 1000)
    v = np.array(v); vcur[cst] = v; axs[0].plot(alphas, v, "o-", color=col, ms=3, label=f"review fee {cst}"); ok = (alphas <= ALPHA_MAX) & (refer <= CAP); best_alpha[cst] = (alphas[ok][v[ok].argmax()], v[ok].max(), alphas[v.argmax()], v.max())
axs[0].axvline(ALPHA_MAX, color="#888", ls=":", lw=1); axs[0].axhline(base_profit, color="#222", ls="--", lw=1, label="no referral (cut-off only)"); axs[0].set_xlabel("alpha"); axs[0].set_ylabel("profit per 1,000 applicants"); axs[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.2), ncol=3); axs[0].set_title("Profit when uncertain cases go to a person")
fees = np.array([0, 25, 50, 100, 150, 250, 400, 700, 1000, 1500]); be = []
for cst in fees:
    tot = 0
    for cal, ev in ((half, ~half), (~half, half)):
        c = sets_eval(best_alpha[BASE_COST][0], cal, ev); tot += referral_profit(y[ev], p_final[ev], G[ev], L[ev], cut_p, c, cst, H_REF).sum()
    be.append(tot / len(y) * 1000)
be = np.array(be); axs[1].plot(fees, be, "o-", color="#5c7c8a"); axs[1].axhline(base_profit, color="#222", ls="--", lw=1); axs[1].set_xlabel("fee per referral"); axs[1].set_ylabel("profit per 1,000 applicants"); axs[1].set_title(f"How dear can a review be? (alpha {best_alpha[BASE_COST][0]:.2f})")
cross = fees[np.where(be < base_profit)[0][0]] if (be < base_profit).any() else None
ALPHA = float(best_alpha[BASE_COST][0])
rep.fig(fig, "conformal_pricing", f"With a review fee of {BASE_COST}, at most 10% of applications referred and alpha capped at {ALPHA_MAX} (so coverage stays at 80% or more) the best alpha is {ALPHA:.2f} ({refer[list(alphas).index(ALPHA)] * 100:.1f}% referred): profit {best_alpha[BASE_COST][1]:,.0f} per 1,000 applicants against {base_profit:,.0f} with no referral ({best_alpha[BASE_COST][1] - base_profit:+,.0f}). Without the two caps the best alpha would be {best_alpha[BASE_COST][2]:.2f} with {refer[list(alphas).index(best_alpha[BASE_COST][2])] * 100:.0f}% referred. {'Even a free review does not beat the cut-off alone at this alpha, because the referred loans score only ' + f'{np.median(p_final[(p_final > .1) & (p_final < .25)]):.2f}' + ' on average and the cut-off already approves them at a profit.' if cross == 0 else 'Referral stops paying at a review fee of ' + (str(cross) if cross is not None else 'more than the top of the tested range') + ' or more.'} Reviewer accuracy (80%) and fees are assumptions.", SEC)
rep.result("assumed reviewer accuracy", H_REF); rep.result("assumed review desk capacity (share of applications)", CAP); rep.result("assumed review fee (base)", BASE_COST); rep.result("chosen alpha", round(ALPHA, 2)); rep.result("best alpha without the cap", round(float(best_alpha[BASE_COST][2]), 2))
rep.result("profit per 1,000 with referral at chosen alpha (practice halves)", round(float(best_alpha[BASE_COST][1]), 0)); rep.result("profit per 1,000 without referral (practice, same rows)", round(float(base_profit), 0))
rep.result("review fee above which referral loses money", str(cross))

# %%
caps = [.02, .05, .10, .20, .30, .50]; cb = []
for c_ in caps:
    ok = refer <= c_; i_ = int(np.argmax(np.where(ok, vcur[BASE_COST], -np.inf))); cb.append((alphas[i_], vcur[BASE_COST][i_], refer[i_]))
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot([c * 100 for c in caps], [v[1] for v in cb], "o-", color="#5c7c8a"); ax.axhline(base_profit, color="#222", ls="--", lw=1, label="no referral")
for c_, v in zip(caps, cb): ax.annotate(f"alpha {v[0]:.2f}", (c_ * 100, v[1]), fontsize=7, xytext=(3, 5), textcoords="offset points")
ax.set_xlabel("most applications the review desk can take (%)"); ax.set_ylabel("profit per 1,000 applicants"); ax.legend(); ax.set_title("Does a bigger review desk pay? (fee 150, reviewer 80% right)")
first = next((c_ for c_, v in zip(caps, cb) if v[1] > base_profit), None)
rep.fig(fig, "conformal_desk_size", f"With a desk that can take {caps[0] * 100:.0f}% of applications referral changes profit by {cb[0][1] - base_profit:+,.0f} per 1,000; at {caps[-1] * 100:.0f}% by {cb[-1][1] - base_profit:+,.0f}. Referral first pays at a desk size of {str(int(first * 100)) + '%' if first else 'none of the sizes tested'}. This depends on the guessed reviewer accuracy and fee.", SEC)
rep.result("smallest desk size where referral beats cut-off alone (assumed costs)", f"{int(first * 100)}%" if first else "none tested")

# %% [markdown]
# ## What I take into notebook 03
# * Final model: the tuned boosted trees, chosen from the settings above. Cut-off chosen on practice out-of-fold scores, written to `results.json`.
# * The exam will be scored once at that cut-off. I will also report the exam AUC without the renter cliff rows, the calibration of the scores, group-level behaviour for age and home ownership, and two views of what drives the model (permutation importance and SHAP).
# * Costs are assumptions; the cut-off moves a lot with them (see the sensitivity figure).
