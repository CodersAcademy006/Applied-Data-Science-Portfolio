# %% [markdown]
# # Credit card fraud, part 3: the sealed test, uncertainty, calibration and cost
#
# This is the only notebook that scores the last 20% of rows (the sealed test). Models are fitted on training rows only. Every choice that could be tuned (threshold, probability calibration) is set on the last slice of the **training** rows. The test is looked at once.
#
# **The catch to keep in mind: the test holds only about 74 frauds.** One extra caught fraud moves recall by more than a percentage point. So every number below comes with a bootstrap interval, and I say how sure the ranking of models is.
#
# ### Words used here
# * **Bootstrap interval**: draw rows from the test again and again with replacement (here 400 times), recompute the score each time, and report the middle 95% of those scores. A wide interval means the score could easily have been different with another batch of transactions.
# * **Paired bootstrap**: every model is scored on the *same* redrawn rows, so differences between models are not blurred by luck of the draw.
# * **Calibration**: does a model that says "30% fraud" turn out to be fraud about 30% of the time? Class weights push predicted probabilities far above the truth, so raw scores are rankings, not probabilities, until I correct them (Platt scaling: a small logistic curve fitted on held-back training rows).
# * **Expected cost view**: money lost. **These costs are assumptions I picked as examples, not facts about any bank.** Assumption 1: a missed fraud costs the transaction Amount. Assumption 2: every alert (right or wrong) costs 5 currency units for a person to review. Part 3 also tries other review costs.
# * **Permutation importance**: shuffle one column on the test rows and see how much the score drops. **SHAP**: how much each column pushed one row's score up or down. **Partial dependence**: average predicted risk as one column is moved across its range. V1..V28 are anonymised PCA parts, so these tools can say *which* columns matter and in which direction but never what they mean in real life.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from IPython.display import display, Markdown
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from reportkit import Report, stage
from data import load_raw, clean, time_split, V
from features import add_features, BASE, ENG
from models import zoo, iso, score, oversampler, recall_at_precision, cost, paired_bootstrap, cv_for_test_models, REVIEW_COST, SEED
pd.set_option("display.width", 200, "display.max_columns", 40, "display.float_format", "{:.4f}".format)
rep = Report(PROJ); RED, BLUE, GREY, GREEN = "#e45756", "#4c78a8", "#999999", "#54a24b"
def md(s): display(Markdown(s))
df, _ = clean(load_raw()); f = add_features(df); tr, te = time_split(f)
FEATS = ENG if "round_amount" in str(rep.res.get("features_used", "")) else BASE
FIX = rep.res.get("final_imbalance_fix", "class weights"); PARAMS = rep.res.get("lgbm_params"); PARAMS = PARAMS if isinstance(PARAMS, dict) else None
print("features:", len(FEATS), "| fix:", FIX, "| tuned params:", PARAMS)
Xtr, ytr, Xte, yte, amt = tr[FEATS], tr.Class, te[FEATS], te.Class.values, te.Amount.values
print(f"test rows {len(te):,}, frauds {int(yte.sum())}, total fraud Amount {amt[yte==1].sum():,.0f}")

def gb(weight):
    p = dict(PARAMS or dict(num_leaves=31, learning_rate=.05, n_estimators=300, min_child_samples=20, colsample_bytree=.8))
    return lgb.LGBMClassifier(subsample=.8, subsample_freq=1, scale_pos_weight=(100 if weight else 1), random_state=SEED, n_jobs=2, verbose=-1, **p)
KIND = {"class weights": "none", "no fix": "none", "random oversample": "random", "SMOTE": "smote"}
CHAMP = f"Boosting + {FIX}"; CHALL = "Boosting + SMOTE" if FIX != "SMOTE" else "Boosting + class weights"
def fit_gb(which, X, y):
    if which == CHAMP: return oversampler(KIND[FIX])(gb(FIX == "class weights"), X, y)
    return oversampler("smote" if FIX != "SMOTE" else "none")(gb(FIX == "SMOTE"), X, y)

# %% [markdown]
# ## A. Fit on training rows, score the sealed test once
# **Why five models:** logistic regression, random forest and gradient boosting (the main supervised comparison), the isolation forest with no labels, and the challenger to the oversampling decision from part 2.

# %%
models = {}
with stage("fit logistic", 300): models["Logistic regression"] = zoo()["Logistic regression"].fit(Xtr, ytr)
with stage("fit forest", 900): models["Random forest"] = zoo()["Random forest"].fit(Xtr, ytr)
with stage("fit boosting", 900): models[CHAMP] = fit_gb(CHAMP, Xtr, ytr)
with stage("fit challenger", 900): models[CHALL] = fit_gb(CHALL, Xtr, ytr)
with stage("fit isolation", 600): models["Isolation forest (no labels)"] = iso().fit(Xtr)
S = {k: score(m, Xte) for k, m in models.items()}
point = {k: dict(pr=average_precision_score(yte, s), roc=roc_auc_score(yte, s), p90=recall_at_precision(yte, s, .9)) for k, s in S.items()}
print(pd.DataFrame(point).T.round(4).to_string())

# %% [markdown]
# ## B. Every score with an interval
# **Guess H1:** the models will reproduce the order from part 2 (boosting and forest on top, logistic behind, isolation forest last), but the intervals on 74 frauds will be wide enough that the top two cannot be separated.

# %%
with stage("bootstrap", 1800):
    B = {"pr": paired_bootstrap(yte, S, average_precision_score, 400), "roc": paired_bootstrap(yte, S, roc_auc_score, 400), "p90": paired_bootstrap(yte, S, lambda a, b: recall_at_precision(a, b, .9), 400)}
CI = {m: pd.DataFrame({k: [point[k][m], B[m][k].quantile(.025), B[m][k].quantile(.975)] for k in S}, index=["point", "low", "high"]).T for m in B}
for m in CI: print(m); print(CI[m].round(3).to_string())
names = list(S)

# %%
def forest(ax, m, title, color):
    t = CI[m].loc[names[::-1]]; y_ = np.arange(len(t))
    ax.errorbar(t.point, y_, xerr=[t.point - t.low, t.high - t.point], fmt="o", color=color, capsize=4); ax.set_yticks(y_); ax.set_yticklabels(t.index); ax.set_title(title)
    for yy, (a, b) in enumerate(zip(t.low, t.high)): ax.text(b + .01, yy, f"{t.point.iloc[yy]:.3f} ({a:.2f} to {b:.2f})", va="center", fontsize=8)
    ax.set_xlim(0, 1.25)
fig, ax = plt.subplots(figsize=(10, 3.9)); forest(ax, "pr", "Sealed test PR-AUC with 95% bootstrap interval", BLUE); ax.set_xlabel("PR-AUC")
best = CI["pr"].point.idxmax(); w = CI["pr"].loc[best]
overl = [k for k in names if k != best and CI["pr"].loc[k, "high"] >= w.low and CI["pr"].loc[k, "point"] > w.low]
rep.fig(fig, "test_pr_auc_intervals", f"{best} scores PR-AUC {w.point:.3f} (95% interval {w.low:.2f} to {w.high:.2f}, width {w.high-w.low:.2f}); {len(overl)} other model(s) have a point score inside that interval: {', '.join(overl) if overl else 'none'}.", "3. Sealed test, uncertainty and cost")

# %%
fig, ax = plt.subplots(figsize=(10, 3.9)); forest(ax, "p90", "Sealed test: share of frauds found while alerts are at least 90% right", RED); ax.set_xlabel("recall at precision 0.9")
b90 = CI["p90"].point.idxmax()
rep.fig(fig, "test_recall_at_p90_intervals", f"At 90% precision the best model ({b90}) finds {CI['p90'].point[b90]:.0%} of the {int(yte.sum())} test frauds (interval {CI['p90'].low[b90]:.0%} to {CI['p90'].high[b90]:.0%}); that is {int(round(CI['p90'].point[b90]*yte.sum()))} frauds, and one fraud moves the figure by {1/yte.sum():.1%}.", "3. Sealed test, uncertainty and cost")

# %%
fig, ax = plt.subplots(figsize=(8.5, 5.4))
for (k, s), c in zip(S.items(), [BLUE, GREEN, RED, "#f58518", GREY]):
    p_, r_, _ = precision_recall_curve(yte, s); ax.plot(r_, p_, color=c, label=f"{k} (AP {point[k]['pr']:.2f})")
ax.axhline(yte.mean(), color="k", ls=":", lw=1); ax.axhline(.9, color="k", ls="--", lw=.8); ax.text(.01, .91, "precision 0.9", fontsize=8)
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Sealed test precision-recall curves (74 frauds, so the curves are jagged)"); ax.legend(fontsize=8, loc="lower left")
rep.fig(fig, "test_pr_curves", f"With {int(yte.sum())} frauds each step on a curve is one fraud; at recall 0.8 the best model keeps precision {np.interp(.8, precision_recall_curve(yte, S[best])[1][::-1], precision_recall_curve(yte, S[best])[0][::-1]):.2f} and the isolation forest keeps {np.interp(.8, precision_recall_curve(yte, S['Isolation forest (no labels)'])[1][::-1], precision_recall_curve(yte, S['Isolation forest (no labels)'])[0][::-1]):.2f}.", "3. Sealed test, uncertainty and cost")

# %% [markdown]
# ## C. How sure is the ranking?
# **Why:** a table of point scores invites "model A beats model B". With 74 frauds, A may beat B only in some of the redrawn test sets. Counting how often is the honest answer.

# %%
R = B["pr"].rank(axis=1, ascending=False, method="min").astype(int)
rank_tab = pd.DataFrame({k: R[k].value_counts(normalize=True).reindex(range(1, len(S) + 1)).fillna(0) for k in names}).T
win = pd.DataFrame({a: {b: float((B["pr"][a] > B["pr"][b]).mean()) for b in names} for a in names}).T      # win[a][b] = P(a beats b)
print(rank_tab.round(2).to_string()); print(win.round(2).to_string())
fig, ax = plt.subplots(figsize=(9, 3.9)); left = np.zeros(len(names)); cmap = plt.cm.RdYlGn_r(np.linspace(.1, .9, len(S)))
for r in range(1, len(S) + 1):
    v = rank_tab[r].values; ax.barh(names[::-1], v[::-1], left=left[::-1], color=cmap[r - 1], label=f"rank {r}"); left += v
ax.set_xlabel("share of 400 redrawn test sets"); ax.set_title("Which rank does each model get (by PR-AUC)?"); ax.legend(ncol=5, fontsize=7, loc="lower center", bbox_to_anchor=(.5, -.35))
top_p = {k: rank_tab.loc[k, 1] for k in names}; t1 = max(top_p, key=top_p.get)
rep.fig(fig, "rank_probabilities", f"{t1} ranks first in {top_p[t1]:.0%} of redrawn test sets; no model ranks first in more than {max(top_p.values()):.0%}, and the weakest ({min(names, key=lambda k: CI['pr'].point[k])}) finishes last in {rank_tab.loc[min(names, key=lambda k: CI['pr'].point[k]), len(S)]:.0%}.", "3. Sealed test, uncertainty and cost")

# %%
fig, ax = plt.subplots(figsize=(7.2, 5.2)); mask = np.eye(len(names), dtype=bool)
sns.heatmap(win, annot=True, fmt=".2f", cmap="RdBu", center=.5, vmin=0, vmax=1, mask=mask, ax=ax, xticklabels=[n.split(" (")[0] for n in names], yticklabels=[n.split(" (")[0] for n in names], cbar_kws={"label": "share of redraws where ROW beats COLUMN"})
ax.set_title("Pairwise: how often does the row model beat the column model?"); plt.xticks(rotation=30, ha="right")
sup = [k for k in names if "Isolation" not in k]; pairs = [(a, b, win.loc[a, b]) for a in sup for b in sup if a < b]; closest = min(pairs, key=lambda p: abs(p[2] - .5))
rep.fig(fig, "pairwise_win_matrix", f"The closest supervised pair is {closest[0]} vs {closest[1]}: the first wins in {closest[2]:.0%} of redraws; the isolation forest loses to {best} in {win.loc[best, 'Isolation forest (no labels)']:.0%} of them.", "3. Sealed test, uncertainty and cost")
n_sure = sum(1 for a, b, p in pairs if p > .95 or p < .05)
ordr = CI["pr"].point.sort_values(ascending=False); ordtxt = " > ".join(k + " (" + format(v, ".3f") + ")" for k, v in ordr.items())
md(f"**Verdict H1.** Order of point PR-AUC on the sealed test: {ordtxt}. Among the {len(pairs)} supervised pairs, {n_sure} are separated with more than 95% confidence; the others are not. In plain words: the broad ranking (labelled models above the isolation forest) holds up; the fine ranking inside the top group would flip with a different batch of transactions.")

# %%
d = B["pr"][CHAMP] - B["pr"][CHALL]; dlo, dhi = d.quantile([.025, .975]); dpt = point[CHAMP]["pr"] - point[CHALL]["pr"]
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(d, bins=40, color=BLUE); ax.axvline(0, color="k", lw=1); ax.axvline(dpt, color=RED, label=f"observed {dpt:+.3f}"); ax.axvspan(dlo, dhi, alpha=.15, color=BLUE, label=f"95% interval {dlo:+.3f} to {dhi:+.3f}")
ax.set_xlabel(f"PR-AUC of ({CHAMP}) minus PR-AUC of ({CHALL})"); ax.set_ylabel("redrawn test sets"); ax.legend(); ax.set_title(f"{CHAMP} versus {CHALL} on the sealed test")
rep.fig(fig, "oversampling_test_difference", f"{CHAMP} minus {CHALL} is {dpt:+.3f} PR-AUC on the test; across redraws the 95% interval is {dlo:+.3f} to {dhi:+.3f}, and the champion is ahead in {(d>0).mean():.0%} of them.", "3. Sealed test, uncertainty and cost")
md(f"**Oversampling verdict.** On the sealed test {CHAMP} is {'ahead of' if dpt > 0 else 'behind'} {CHALL} by {abs(dpt):.3f}, with the interval {dlo:+.3f} to {dhi:+.3f}. {'The interval includes zero, so the test cannot say which is better.' if dlo < 0 < dhi else 'The interval excludes zero.'} Together with part 2 this answers the question: oversampling inside the training folds {'did not beat' if (dpt > 0 or (dlo < 0 < dhi)) else 'beat'} class weights here.")
rep.result("test_pr_auc", {k: [float(x) for x in CI["pr"].loc[k]] for k in names}); rep.result("test_recall_at_p90", {k: [float(x) for x in CI["p90"].loc[k]] for k in names}); rep.result("test_roc_auc", {k: [float(x) for x in CI["roc"].loc[k]] for k in names})
rep.result("champion", CHAMP); rep.result("champion_vs_challenger_pr_diff", [float(dpt), float(dlo), float(dhi)])

# %%
cvm = cv_for_test_models(rep.res["cv_pr_auc"], CHAMP, rep.res["cv_pr_auc_champion"])
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ks = list(cvm); xx = np.arange(len(ks))
ax.bar(xx - .2, [cvm[k] for k in ks], .38, color=GREY, label="training folds (part 2)"); ax.bar(xx + .2, [CI["pr"].point[k] for k in ks], .38, yerr=[[CI["pr"].point[k] - CI["pr"].low[k] for k in ks], [CI["pr"].high[k] - CI["pr"].point[k] for k in ks]], color=BLUE, capsize=4, label="sealed test (95% interval)")
ax.set_xticks(xx); ax.set_xticklabels([k.replace(" + ", "\n+ ") for k in ks]); ax.set_ylabel("PR-AUC"); ax.legend(); ax.set_title("Did the training-fold estimate hold up on the test?")
gaps = [CI["pr"].point[k] - cvm[k] for k in ks]; gap_txt = ", ".join(k.split(" + ")[0] + " " + format(g, "+.3f") for k, g in zip(ks, gaps))
rep.fig(fig, "cv_vs_test", f"Test minus training-fold PR-AUC is {gap_txt}; {sum(CI['pr'].low[k] <= cvm[k] <= CI['pr'].high[k] for k in ks)} of {len(ks)} training-fold estimates sit inside the test interval. The boosting training-fold score was measured with default tree settings{' and the test model uses the tuned ones' if PARAMS else ''}.", "3. Sealed test, uncertainty and cost")

# %% [markdown]
# ## D. Calibration and a cost-chosen threshold
# **Plan:** (1) fit the boosting model on the first 80% of training rows, (2) score the last 20% of training rows (the *calibration slice*), (3) fit a Platt curve there that turns scores into probabilities, (4) choose the alert threshold on that slice by cost, (5) apply both, unchanged, to the sealed test. *Why not tune on the test:* it would reuse the same 74 frauds to choose and to judge.
# **Guess H2:** raw class-weighted scores are far too high as probabilities, and Platt scaling fixes most of it.

# %%
cut = int(len(tr) * .8); Xa, ya, Xb, yb = Xtr.iloc[:cut], ytr.iloc[:cut], Xtr.iloc[cut:], ytr.iloc[cut:]; amt_b = tr.Amount.iloc[cut:].values
with stage("calibration model", 900): mc = fit_gb(CHAMP, Xa, ya)
mb, mt = mc.predict(Xb, raw_score=True), mc.predict(Xte, raw_score=True); st = mc.predict_proba(Xte)[:, 1]   # margins (log-odds) never saturate; raw probabilities are kept for the "before" picture
platt = LogisticRegression(C=1e6, max_iter=1000).fit(mb.reshape(-1, 1), yb)
cal = lambda m: platt.predict_proba(np.asarray(m).reshape(-1, 1))[:, 1]
pb, pt = cal(mb), cal(mt)
print(f"calibration slice: {len(yb):,} rows, {int(yb.sum())} frauds | Platt slope {platt.coef_[0,0]:.3f} intercept {platt.intercept_[0]:.3f}")
brier = lambda y_, p_: float(np.mean((p_ - y_) ** 2))
bs = pd.DataFrame({"raw": [brier(yte, st)], "calibrated": [brier(yte, pt)], "always the base rate": [brier(yte, np.full(len(yte), ytr.mean()))]}, index=["Brier score on test"]); print(bs.round(6).to_string())

# %%
def reliability(y_, p_, bins=8):
    q = pd.qcut(pd.Series(p_).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"p": p_, "y": y_, "q": q}).groupby("q"); return g.p.mean().values, g.y.mean().values, g.y.sum().values
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for a_, (p_, t_) in zip(ax, [(st, "raw boosting scores"), (pt, "after Platt scaling")]):
    mp, fr, nf = reliability(yte, p_, 10); a_.loglog(mp, np.maximum(fr, 1e-5), "o-", color=BLUE); a_.loglog([1e-5, 1], [1e-5, 1], "k--", lw=1)
    for x_, y_, n_ in zip(mp, fr, nf): a_.text(x_, max(y_, 1e-5) * 1.3, int(n_), fontsize=7, ha="center")
    a_.set_xlabel("average predicted probability in the bin"); a_.set_ylabel("share that is really fraud (floor 1e-5)"); a_.set_title(t_)
rep.fig(fig, "calibration_reliability", f"Top-score decile: raw scores average {reliability(yte, st, 10)[0][-1]:.3f} while {reliability(yte, st, 10)[1][-1]:.3f} are fraud; after Platt scaling the same decile averages {reliability(yte, pt, 10)[0][-1]:.3f} against {reliability(yte, pt, 10)[1][-1]:.3f} real. Numbers above points are frauds in the bin.", "3. Sealed test, uncertainty and cost")
r_pred, r_real = reliability(yte, st, 10)[0][-1], reliability(yte, st, 10)[1][-1]; c_pred, c_real = reliability(yte, pt, 10)[0][-1], reliability(yte, pt, 10)[1][-1]
md(f"**Verdict H2: {'right' if abs(c_pred - c_real) < abs(r_pred - r_real) else 'wrong'}.** The most suspicious decile is predicted at {r_pred:.3f} raw and is {r_real:.3f} fraud in reality. After Platt scaling it is predicted at {c_pred:.3f}. Brier score (lower is better; the 'always the base rate' score is the number to beat): raw {bs.raw.iloc[0]:.5f}, calibrated {bs.calibrated.iloc[0]:.5f}, base rate {bs['always the base rate'].iloc[0]:.5f}. Caveat: the bins hold few frauds (numbers above the points), so the picture is rough. The calibration slice itself has {int(yb.sum())} frauds, which is also thin.")

# %%
fig, ax = plt.subplots(figsize=(9, 3.8)); bins_ = np.logspace(-6, 0, 50)
ax.hist(pt[yte == 0], bins=bins_, alpha=.6, color=BLUE, label="normal", density=True); ax.hist(pt[yte == 1], bins=bins_, alpha=.6, color=RED, label="fraud", density=True); ax.set_xscale("log")
ax.set_xlabel("calibrated fraud probability (log scale)"); ax.set_ylabel("density"); ax.legend(); ax.set_title("Calibrated probabilities: normal rows pile up near zero")
rep.fig(fig, "probability_histogram", f"{(pt[yte==0] < .01).mean():.1%} of normal test rows get a calibrated probability under 1% and {(pt[yte==1] > .5).mean():.0%} of the {int(yte.sum())} frauds get over 50%; {(pt[yte==1] < .01).sum()} frauds sit under 1%.", "3. Sealed test, uncertainty and cost")

# %% [markdown]
# ## E. Expected cost with stated assumptions
# **Assumptions (examples, not facts):** a missed fraud costs its Amount; each alert costs 5 to review; the Amount is the whole loss (no fees, no lost customer trust). With these, an alert is worth raising when *probability of fraud x Amount* is more than the review cost. That gives a rule: **flag when p x Amount >= review cost.**
# **Guess H3:** the cost rule beats a fixed "flag when probability is over 50%", and both beat flagging nothing.
# **Why the rule needs calibrated probabilities:** a probability of 0.9 that really means 0.01 would flag thousands of cheap rows.

# %%
rc = REVIEW_COST
thr_b, cost_b = None, None
grid = np.unique(np.quantile(pb, np.linspace(.9, .99999, 400)))
cs_b = np.array([cost(yb, amt_b, pb >= t, rc) for t in grid]); thr_b = float(grid[cs_b.argmin()])
flags = {"flag nothing": np.zeros(len(yte), bool), "flag everything": np.ones(len(yte), bool),
         "probability >= 0.5": pt >= .5, f"threshold {thr_b:.3f} (chosen on training slice)": pt >= thr_b, "cost rule: p x Amount >= 5": pt * amt >= rc}
tot = {k: cost(yte, amt, v, rc) for k, v in flags.items()}
rng = np.random.default_rng(SEED); boot = {k: [] for k in flags}
for _ in range(400):
    i = rng.integers(0, len(yte), len(yte))
    for k, v in flags.items(): boot[k].append(cost(yte[i], amt[i], v[i], rc))
cc = pd.DataFrame({k: [tot[k], np.percentile(boot[k], 2.5), np.percentile(boot[k], 97.5), int(v.sum()), int((v & (yte == 1)).sum())] for k, v in flags.items()}, index=["cost", "low", "high", "alerts", "frauds caught"]).T; print(cc.round(1).to_string())
fig, ax = plt.subplots(figsize=(10, 4)); k_ = list(cc.index[[0, 2, 3, 4]]); yv = cc.loc[k_]
ax.barh([s.replace(" (chosen on training slice)", "\n(chosen on training slice)") for s in k_][::-1], yv.cost[::-1], xerr=[(yv.cost - yv.low)[::-1], (yv.high - yv.cost)[::-1]], color=[GREEN, BLUE, BLUE, GREY][::-1], capsize=4)
ax.set_xlabel(f"total cost on the test (assumed: missed fraud = its Amount, alert = {rc:g}); bar = 95% interval"); ax.set_title("Assumed-cost comparison of alert policies")
for i, (k, r) in enumerate(yv[::-1].iterrows()): ax.text(r.high * 1.01, i, f"{int(r.alerts)} alerts, {int(r['frauds caught'])} caught", va="center", fontsize=8)
ax.set_xlim(0, yv.high.max() * 1.35)
rep.fig(fig, "cost_policies", f"Flagging nothing costs {tot['flag nothing']:,.0f} (all {amt[yte==1].sum():,.0f} of fraud Amount, assumed); the cost rule costs {tot['cost rule: p x Amount >= 5']:,.0f} with {int(cc.loc['cost rule: p x Amount >= 5','alerts'])} alerts catching {int(cc.loc['cost rule: p x Amount >= 5','frauds caught'])} of {int(yte.sum())} frauds; probability >= 0.5 costs {tot['probability >= 0.5']:,.0f}.", "3. Sealed test, uncertainty and cost")
CR = "cost rule: p x Amount >= 5"; TH = [k for k in flags if k.startswith("threshold")][0]
saving = np.array(boot["flag nothing"]) - np.array(boot[CR])
md(f"**Verdict H3: {'right' if tot[CR] < tot['probability >= 0.5'] and tot[CR] < tot['flag nothing'] else 'partly right'}.** (All money below is in the assumed units.) Cost rule {tot[CR]:,.0f}, fixed 0.5 {tot['probability >= 0.5']:,.0f}, threshold from training slice {tot[TH]:,.0f}, nothing {tot['flag nothing']:,.0f}. Saving of the cost rule over flagging nothing: {tot['flag nothing']-tot[CR]:,.0f} (95% interval {np.percentile(saving,2.5):,.0f} to {np.percentile(saving,97.5):,.0f}). The cost rule costs {tot[CR]-tot['probability >= 0.5']:+,.0f} against the 0.5 policy; whether that gap is real is shown by the interval bars above.")
rep.result("cost_assumptions", "missed fraud costs its Amount; each alert costs 5 to review; both are examples, not facts"); rep.result("cost_test", {k: float(v) for k, v in tot.items()})

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.9)); th_grid = np.unique(np.quantile(pt, np.linspace(.9, .99999, 300)))
ct = np.array([cost(yte, amt, pt >= t, rc) for t in th_grid]); cb = np.array([cost(yb, amt_b, pb >= t, rc) for t in th_grid])
ax[0].plot(th_grid, ct, color=BLUE, label="sealed test"); ax[0].plot(th_grid, cb * (len(yte) / len(yb)), color=GREY, label="training slice (scaled to test size)"); ax[0].axvline(thr_b, color=RED, ls="--", label=f"chosen {thr_b:.3f}")
ax[0].set_xscale("log"); ax[0].set_xlabel("alert threshold on calibrated probability"); ax[0].set_ylabel("total cost (assumed units)"); ax[0].legend(fontsize=8); ax[0].set_title("Cost against threshold")
ax[1].plot([int((pt >= t).sum()) for t in th_grid], [int(((pt >= t) & (yte == 1)).sum()) for t in th_grid], color=BLUE); ax[1].set_xscale("log"); ax[1].set_xlabel("alerts raised"); ax[1].set_ylabel("frauds caught"); ax[1].set_title("Workload against catch")
ax[1].axvline(int((pt >= thr_b).sum()), color=RED, ls="--")
best_test_thr = th_grid[ct.argmin()]
rep.fig(fig, "cost_vs_threshold", f"The threshold picked on the training slice ({thr_b:.3f}) costs {tot[TH]:,.0f} on the test; the best threshold in hindsight ({best_test_thr:.3f}) would cost {ct.min():,.0f}, so choosing on earlier data left {tot[TH]-ct.min():,.0f} on the table (assumed units).", "3. Sealed test, uncertainty and cost")

# %%
fig, ax = plt.subplots(figsize=(9, 3.9)); revs = [1, 5, 20, 50, 100]; rows_ = []
for r_ in revs:
    gridb = np.unique(np.quantile(pb, np.linspace(.9, .99999, 300))); tb = gridb[np.argmin([cost(yb, amt_b, pb >= t, r_) for t in gridb])]
    rows_.append({"review cost": r_, "nothing": cost(yte, amt, np.zeros(len(yte), bool), r_), "cost rule": cost(yte, amt, pt * amt >= r_, r_), "slice threshold": cost(yte, amt, pt >= tb, r_), "alerts (rule)": int((pt * amt >= r_).sum())})
sens = pd.DataFrame(rows_); print(sens.round(0).to_string(index=False))
ax.plot(sens["review cost"], sens.nothing, "o-", color=GREY, label="flag nothing"); ax.plot(sens["review cost"], sens["cost rule"], "o-", color=GREEN, label="cost rule"); ax.plot(sens["review cost"], sens["slice threshold"], "o-", color=BLUE, label="threshold from training slice")
ax.set_xscale("log"); ax.set_xlabel("assumed cost of one review (log scale)"); ax.set_ylabel("total cost on the test"); ax.legend(); ax.set_title("What if reviews were cheaper or dearer than 5?")
cross = sens[sens["cost rule"] >= sens.nothing]
rep.fig(fig, "cost_sensitivity", f"At review cost {revs[0]} the cost rule raises {sens['alerts (rule)'].iloc[0]} alerts and costs {sens['cost rule'].iloc[0]:,.0f}; at {revs[-1]} it raises {sens['alerts (rule)'].iloc[-1]} and costs {sens['cost rule'].iloc[-1]:,.0f}, against {sens.nothing.iloc[-1]:,.0f} for doing nothing; {'the model stops paying off at review cost ' + str(int(cross['review cost'].iloc[0])) if len(cross) else 'the model beats doing nothing at every review cost tried'}.", "3. Sealed test, uncertainty and cost")

# %% [markdown]
# ## F. Errors: which frauds does the chosen policy miss?
# **Why look:** one summary number hides the pattern. If the misses are all tiny amounts, that is a design consequence of the cost rule (cheap frauds are not worth a review at 5 each), and the bank should know it.

# %%
flag = flags[CR]; cm = confusion_matrix(yte, flag)
t = te.assign(p=pt, flag=flag)[["Time", "Amount", "hour", "p", "flag", "Class"]]
miss = t[(t.Class == 1) & ~t.flag]; hit = t[(t.Class == 1) & t.flag]
print("confusion (rows: real 0/1, columns: flagged 0/1):\n", cm); print(f"\nmissed frauds {len(miss)}: median Amount {miss.Amount.median():.2f}, median p {miss.p.median():.3f}; caught {len(hit)}: median Amount {hit.Amount.median():.2f}, median p {hit.p.median():.3f}")
print("\nlargest missed frauds:\n", miss.sort_values("Amount").tail(5).round(3).to_string())
fig, ax = plt.subplots(1, 2, figsize=(12, 4.3))
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax[0], xticklabels=["not flagged", "flagged"], yticklabels=["normal", "fraud"]); ax[0].set_title("Confusion matrix of the cost rule on the test")
nn = t[t.Class == 0].sample(min(4000, int((t.Class == 0).sum())), random_state=0)
ax[1].scatter(nn.Amount + .01, nn.p, s=4, color=GREY, alpha=.3, label="normal (sample)"); ax[1].scatter(hit.Amount + .01, hit.p, s=28, color=GREEN, label="fraud caught"); ax[1].scatter(miss.Amount + .01, miss.p, s=28, color=RED, label="fraud missed")
xs = np.logspace(-2, 4, 50); ax[1].plot(xs, np.minimum(rc / xs, 1), "k--", lw=1, label="cost-rule boundary"); ax[1].set_xscale("log"); ax[1].set_yscale("log"); ax[1].set_ylim(1e-5, 1.5); ax[1].set_xlabel("Amount (log scale, +0.01)"); ax[1].set_ylabel("calibrated probability"); ax[1].legend(fontsize=7, loc="lower left"); ax[1].set_title("Caught and missed frauds")
rep.fig(fig, "errors_confusion_scatter", f"The cost rule raises {int(flag.sum())} alerts, {len(hit)} real (precision {len(hit)/max(flag.sum(),1):.0%}) and misses {len(miss)} of {int(yte.sum())} frauds; the median missed fraud is {miss.Amount.median():.2f} against {hit.Amount.median():.2f} for caught ones.", "3. Sealed test, uncertainty and cost")
loss_missed = miss.Amount.sum(); loss_all = amt[yte == 1].sum()
md(f"**What the misses look like.** Missed frauds hold {loss_missed:,.0f} of the {loss_all:,.0f} total fraud Amount ({loss_missed/loss_all:.0%}) while being {len(miss)/int(yte.sum()):.0%} of the fraud rows. Under the stated assumption, cheap frauds are not worth chasing. **A caution on that assumption:** part 0 saw many tiny Amount-1.00 frauds that look like card testing, where a tiny charge may be a probe before a big one. If so, the true cost of a small fraud is higher than its Amount and the cost rule would be too relaxed. I cannot test that here because the file has no card id.")

# %% [markdown]
# ## G. What the winning model looks at
# **Reminder:** V1..V28 are anonymised PCA blends, so I can name the columns that matter but never say what they stand for. Three tools, each answers a slightly different question. Permutation importance asks "how much does the test score fall if this column is scrambled". SHAP asks "how much did this column push each row's score". Partial dependence asks "what happens to the average risk as this column moves".
# **Guess H4:** the three tools will broadly agree on the top few columns, and part 1's strongest single columns (V17, V14, V12, V10) will appear among them.

# %%
Xs = Xte
with stage("permutation", 900):
    pi = permutation_importance(models[CHAMP], Xs, yte, scoring="average_precision", n_repeats=5, random_state=SEED, n_jobs=1)
pim = pd.DataFrame({"mean": pi.importances_mean, "sd": pi.importances_std}, index=FEATS).sort_values("mean", ascending=False); print(pim.head(12).round(4).to_string())
fig, ax = plt.subplots(figsize=(8, 6)); tp = pim.head(15)[::-1]; ax.barh(tp.index, tp["mean"], xerr=tp.sd, color=[BLUE if c.startswith("V") else RED for c in tp.index], capsize=3)
ax.set_xlabel("fall in test PR-AUC when the column is scrambled (5 repeats, bar = sd)"); ax.set_title("Permutation importance, top 15 (blue = anonymised V, red = readable)")
rep.fig(fig, "permutation_importance", f"Scrambling {pim.index[0]} costs {pim['mean'].iloc[0]:.3f} PR-AUC, {pim.index[1]} costs {pim['mean'].iloc[1]:.3f}, {pim.index[2]} costs {pim['mean'].iloc[2]:.3f}; {int((pim['mean'] > 0.001).sum())} of {len(FEATS)} columns cost more than 0.001 and {int((pim['mean'] <= 0).sum())} cost nothing or help when scrambled.", "3. Sealed test, uncertainty and cost")

# %%
rng = np.random.default_rng(0); idx = np.r_[np.where(yte == 1)[0], rng.choice(np.where(yte == 0)[0], min(4000, int((yte == 0).sum())), replace=False)]
contrib = models[CHAMP].booster_.predict(Xte.iloc[idx], pred_contrib=True)[:, :-1]     # last column is the bias term; values are log-odds pushes (SHAP values from LightGBM itself)
shap_df = pd.DataFrame(contrib, columns=FEATS); mabs = shap_df.abs().mean().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 6)); tp = mabs.head(15)[::-1]; ax.barh(tp.index, tp.values, color=[BLUE if c.startswith("V") else RED for c in tp.index]); ax.set_xlabel(f"average absolute push on the log-odds ({int(yte.sum())} frauds + {len(idx)-int(yte.sum()):,} normal rows)"); ax.set_title("SHAP importance, top 15")
common = set(pim.head(8).index) & set(mabs.head(8).index)
rep.fig(fig, "shap_importance", f"SHAP puts {', '.join(mabs.index[:3])} on top; {len(common)} of the top 8 columns by permutation importance are also in the top 8 by SHAP ({', '.join(sorted(common))}).", "3. Sealed test, uncertainty and cost")

# %%
top3 = list(mabs.index[:3]); fig, ax = plt.subplots(1, 3, figsize=(13, 3.8)); Xi = Xte.iloc[idx]; yi = yte[idx]
for a_, c in zip(ax, top3):
    a_.scatter(Xi[c][yi == 0], shap_df[c][yi == 0], s=4, color=BLUE, alpha=.3, label="normal"); a_.scatter(Xi[c][yi == 1], shap_df[c][yi == 1], s=14, color=RED, label="fraud"); a_.axhline(0, color="k", lw=.8)
    a_.set_xlabel(f"{c} (anonymised)" if c.startswith("V") else c); a_.set_ylabel("push on log-odds"); a_.set_title(c)
ax[0].legend(fontsize=8)
c0 = top3[0]; fm = Xi[c0][yi == 1].median(); nm = Xi[c0][yi == 0].median()
rep.fig(fig, "shap_dependence", f"For {c0} the middle fraud value is {fm:.2f} against {nm:.2f} for normal rows; fraud rows push the score up by {shap_df[c0][yi==1].mean():+.2f} on average and normal rows by {shap_df[c0][yi==0].mean():+.2f}.", "3. Sealed test, uncertainty and cost")

# %%
Xp = Xte.sample(min(6000, len(Xte)), random_state=0); fig, ax = plt.subplots(figsize=(13, 3.8))
PartialDependenceDisplay.from_estimator(models[CHAMP], Xp, top3, kind="average", grid_resolution=30, ax=ax, line_kw={"color": BLUE}); fig.suptitle(f"Partial dependence: average predicted risk as one column moves ({len(Xp):,} random test rows)", y=1.02, fontweight="bold")
pdv = [models[CHAMP].predict_proba(Xp.assign(**{c: v}))[:, 1].mean() for c, v in [(top3[0], Xp[top3[0]].quantile(.02)), (top3[0], Xp[top3[0]].quantile(.98))]]
rep.fig(fig, "partial_dependence", f"Moving {top3[0]} from its 2nd to its 98th percentile changes the average raw predicted risk from {pdv[0]:.4f} to {pdv[1]:.4f}; the curves for {top3[1]} and {top3[2]} are shown next to it. The plotted range covers ordinary rows only, while most frauds sit far outside it (the middle fraud value of {top3[0]} is about -6), so these curves are flat and tiny and show direction only.", "3. Sealed test, uncertainty and cost")
agree = set(top3) & set(pim.head(5).index); strong = {"V17", "V14", "V12", "V10"} & (set(pim.head(10).index) | set(mabs.head(10).index))
md(f"**Verdict H4: {'right' if len(agree) >= 2 and len(strong) >= 2 else 'partly right'}.** Top 3 by SHAP: {', '.join(top3)}. {len(agree)} of them are also in the permutation top 5. Of part 1's strongest single columns, {', '.join(sorted(strong)) or 'none'} are in the top 10 of at least one tool here. All three tools point at anonymised columns, so the plain-language finding is: fraud leaves its mark mainly in a few hidden PCA parts, and the readable columns (Amount, hour) matter less. Importance shows what the model uses, and says nothing about cause.")

# %% [markdown]
# ## H. Alerts per hour: what a reviewer team would see
# **Why:** a policy that is cheap on average can still swamp a team in a single hour. I count alerts per block of the test period.

# %%
tt = te.assign(flag=flag, hit=flag & (yte == 1)); tt["block"] = ((tt.Time - tt.Time.min()) // 3600).astype(int)
wk = tt.groupby("block").agg(alerts=("flag", "sum"), caught=("hit", "sum"), rows=("flag", "size"), frauds=("Class", "sum"))
fig, ax = plt.subplots(figsize=(11, 3.8)); ax.bar(wk.index, wk.alerts, color=BLUE, label="alerts raised"); ax.bar(wk.index, wk.caught, color=GREEN, label="of which real fraud"); ax.plot(wk.index, wk.frauds, "o", color=RED, ms=4, label="all frauds that hour")
ax.set_xlabel("hours since the start of the test period"); ax.set_ylabel("count per hour"); ax.legend(); ax.set_title("Alerts per hour under the cost rule")
rep.fig(fig, "alerts_per_hour", f"The busiest hour has {int(wk.alerts.max())} alerts ({int(wk.caught[wk.alerts.idxmax()])} real) and the typical hour {wk.alerts.median():.0f}; {int((wk.alerts==0).sum())} of {len(wk)} hours have no alerts.", "3. Sealed test, uncertainty and cost")

# %% [markdown]
# ## I. Limits I can state
# * **74 test frauds.** Intervals above are the honest size of the doubt; the fine ranking among strong models is not settled by this data.
# * **Two days of data from September 2013.** No claim about other months, other banks or today's fraud tactics.
# * **No card id.** I cannot group transactions by card, so I cannot test the card-testing story, and a few cards could be driving many rows.
# * **Cost numbers are examples.** The method is the point: change the two assumptions in `models.py` (`REVIEW_COST`) and the cost views follow.
# * **V1..V28 are anonymised.** Importance can be ranked; it cannot be explained.
# * **Duplicates were dropped on a guess** (see part 1); part 2 showed how much shuffling and copies would have flattered scores.

# %%
rep.result("test_rows", len(te)); rep.result("test_frauds", int(yte.sum())); rep.result("figures", rep.count())
intro = "Credit card fraud on the ULB two-day file (284,807 rows, 492 frauds). Time split, PR-AUC as the main score, bootstrap intervals on 74 test frauds, class weights versus oversampling, calibration, assumed-cost threshold and explanation tools."
rep.html("Credit card fraud: case study", intro); rep.pdf("Credit card fraud: case study", "ULB / Worldline credit card data, September 2013", intro)
print("figures:", rep.count()); print(json.dumps(rep.res, indent=1, default=float)[:3000])
