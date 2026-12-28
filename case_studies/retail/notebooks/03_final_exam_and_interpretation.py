# %% [markdown]
# # Online Retail II, part 3: the final exam, the mistakes, and what the model learned
#
# Part 2 chose a model using only cutoffs up to 9 June 2011. Now I open the final exam: the cutoff of **9 September 2011**, with the answer window running to 8 December 2011. Nobody has looked at it so far, it was never used in the exploring or in the tuning.
#
# **Why one shot.** If I looked at the exam score, tweaked something and looked again, the exam would turn into one more practice set and the score would be optimistic. So the exam is computed once, in one cell, and every later cell reuses those same predictions.
#
# **After the score I ask four more questions**
# 1. Is the model's *percentage* believable? (calibration)
# 2. Where does it go wrong, and for whom? (subgroups and worst misses)
# 3. What does it rely on? (permutation importance, SHAP, partial dependence)
# 4. Is the gain over "bought recently" real or luck? (bootstrap)
#
# **Words used here**
# * **Calibration**: if the model says "70% chance" for 100 customers, about 70 of them should actually return. A model can rank well and still give wrong percentages.
# * **Permutation importance**: shuffle one feature's values among customers and see how much the score drops. A big drop means the model leans on that feature.
# * **SHAP**: for each customer, how much each feature pushed the prediction up or down from the average. Summing over customers shows which features matter and in which direction.
# * **Partial dependence (PDP)**: the model's average prediction as I sweep one feature from low to high while leaving everyone else as they are.
# * **Bootstrap**: re-draw the exam customers with replacement many times and recompute the score. The spread tells me how much luck is in the number.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, shap
from IPython.display import display, Markdown
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import partial_dependence, permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve, average_precision_score, brier_score_loss, confusion_matrix
from reportkit import Report, stage
from data import load_clean, SMOKE
from features import stack, build, DEV_CUTOFFS, FEATS, HORIZON, EXAM_CUTOFF
from models import zoo, score, baselines, time_folds, SEED
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report("/tmp/retail_smoke" if SMOKE else PROJ); cfg = rep.res
sales, ret, anon = load_clean()
final_name = cfg["final model"]; rule = cfg["baseline best rule"]
def make_model():
    if final_name.startswith("Gradient boosting (tuned"):
        return HistGradientBoostingClassifier(max_depth=int(cfg["tuned HGB max_depth"]), learning_rate=float(cfg["tuned HGB learning_rate"]), min_samples_leaf=int(cfg["tuned HGB min_samples_leaf"]), max_iter=200, random_state=SEED)
    return zoo()[final_name]
print("final model from part 2:", final_name, "| baseline rule:", rule, "| CV AUC:", cfg["final model CV AUC"])
with stage("build", 900):
    dev = stack(sales, ret, DEV_CUTOFFS); dev["cutoff"] = pd.to_datetime(dev.cutoff)
    exam = build(sales, ret, EXAM_CUTOFF)
assert dev.cutoff.max() + pd.Timedelta(days=HORIZON) <= EXAM_CUTOFF
assert (sales[sales.date < EXAM_CUTOFF].groupby("cust").date.min().reindex(exam.cust) < EXAM_CUTOFF).all()
print(f"development rows {len(dev):,} (labels end before {EXAM_CUTOFF.date()}); exam rows {len(exam):,}, exam base rate {exam.y.mean():.1%}")

# %% [markdown]
# ## 1. The final exam (opened once)
# Fit on every development row, predict the exam customers, write the numbers down.

# %%
with stage("final fit", 900):
    model = make_model().fit(dev[FEATS], dev.y)
p = model.predict_proba(exam[FEATS])[:, 1]; y = exam.y.values            # the exam predictions: reused everywhere below
bl = baselines(exam)
ex = score(y, p)
b_auc = {k: roc_auc_score(y, v) for k, v in bl.items()}
table = pd.DataFrame({"AUC": {final_name: ex["auc"], **b_auc}, "average precision": {final_name: ex["avg_precision"], **{k: average_precision_score(y, v) for k, v in bl.items()}}})
display(table.round(3))
rep.result("EXAM AUC", round(ex["auc"], 4)); rep.result("EXAM average precision", round(ex["avg_precision"], 4)); rep.result("EXAM Brier", round(ex["brier"], 4)); rep.result("EXAM base rate", round(ex["base_rate"], 4))
rep.result("EXAM AUC best baseline rule", round(b_auc[rule], 4)); rep.result("EXAM customers", len(exam))

# %%
cv_auc = float(cfg["final model CV AUC"]); bsl_cv = float(cfg["baseline best mean AUC"])
rng = np.random.default_rng(SEED); n = len(y); B = 500 if not SMOKE else 100
boot = []
sb = bl[rule]
for _ in range(B):
    i = rng.integers(0, n, n)
    if y[i].min() == y[i].max(): continue
    boot.append((roc_auc_score(y[i], p[i]), roc_auc_score(y[i], sb[i])))
boot = np.array(boot); lo, hi = np.percentile(boot[:, 0], [2.5, 97.5]); d = boot[:, 0] - boot[:, 1]
dlo, dhi = np.percentile(d, [2.5, 97.5]); share_pos = float((d > 0).mean())
fig, ax = plt.subplots(figsize=(8, 4.2))
labs = ["development CV\n(part 2)", "exam"]
ax.bar([0, 1], [cv_auc, ex["auc"]], color=["#9ecae1", "#4c78a8"], width=.55, yerr=[[0, ex["auc"] - lo], [0, hi - ex["auc"]]], capsize=6)
ax.bar([2.1, 3.1], [bsl_cv, b_auc[rule]], color=["#c9c9c9", "#7f7f7f"], width=.55)
ax.set_xticks([0, 1, 2.1, 3.1]); ax.set_xticklabels(["model: dev CV", "model: exam", f"'{rule[:18]}':\ndev CV", f"'{rule[:18]}':\nexam"], fontsize=8)
for x_, v, up_ in zip([0, 1, 2.1, 3.1], [cv_auc, ex["auc"], bsl_cv, b_auc[rule]], [0, hi - ex["auc"], 0, 0]): ax.text(x_, v + up_ + .006, f"{v:.3f}", ha="center")  # above the whisker
ax.set_ylim(.5, 1); ax.set_ylabel("AUC")
rep.fig(fig, "exam_vs_cv", f"On the final exam the model scores AUC {ex['auc']:.3f} (95% range {lo:.3f} to {hi:.3f} from {len(boot)} bootstrap redraws) against {cv_auc:.3f} in development. The best simple rule scores {b_auc[rule]:.3f} on the exam and {bsl_cv:.3f} in development.", "9. Final exam")
rep.result("EXAM AUC 95% low", round(float(lo), 4)); rep.result("EXAM AUC 95% high", round(float(hi), 4))

# %% [markdown]
# **How to read this.** If the exam score is close to the development score, the development estimate was honest. If it is lower, some of the earlier number was luck or seasonality. The bar chart shows both so the reader decides.

# %%
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.hist(d, bins=40, color="#4c78a8"); ax.axvline(0, color="k", lw=1); ax.axvline(d.mean(), color="C3", label=f"average gain {d.mean():+.3f}")
ax.set_xlabel(f"AUC of model minus AUC of '{rule[:30]}' (bootstrap draws)"); ax.set_ylabel("draws"); ax.legend()
rep.fig(fig, "bootstrap_gain", f"The model beats '{rule}' in {100*share_pos:.0f}% of bootstrap redraws. The 95% range of the AUC gain is {dlo:+.3f} to {dhi:+.3f}, so the gain is {'larger than luck' if dlo > 0 else 'negative by more than luck: the simple rule is better on these customers' if dhi < 0 else 'within the range of luck on these customers'}.", "9. Final exam")
rep.result("EXAM AUC gain over best baseline (mean)", round(float(d.mean()), 4)); rep.result("EXAM gain 95% low", round(float(dlo), 4)); rep.result("EXAM gain 95% high", round(float(dhi), 4))

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
f_, t_, _ = roc_curve(y, p); ax[0].plot(f_, t_, lw=2.2, label=f"{final_name} ({ex['auc']:.3f})")
for k, v in bl.items():
    if k.startswith("Everyone"): continue
    f2, t2, _ = roc_curve(y, v); ax[0].plot(f2, t2, lw=1, label=f"{k.split(' (')[0]} ({b_auc[k]:.3f})")
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].set_xlabel("share of non-returners wrongly flagged as returners"); ax[0].set_ylabel("share of returners correctly found"); ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_title("ROC curves")
# gains: contact the customers least likely to return (the ones the shop would try to save)
order_ = np.argsort(p); lapse = 1 - y; gains = np.cumsum(lapse[order_]) / max(lapse.sum(), 1); xs = np.arange(1, n + 1) / n
order_b = np.argsort(bl[rule], kind='stable'); gains_b = np.cumsum(lapse[order_b]) / max(lapse.sum(), 1)
ax[1].plot(xs * 100, gains * 100, lw=2.2, label="model"); ax[1].plot(xs * 100, gains_b * 100, lw=1.2, label=rule[:30]); ax[1].plot([0, 100], [0, 100], "k:", lw=1)
ax[1].set_xlabel("% of customers contacted (least likely to return first)"); ax[1].set_ylabel("% of customers who really lapse, reached"); ax[1].legend(fontsize=8); ax[1].set_title("Gains: who to contact first")
k20 = int(.2 * n) - 1
rep.fig(fig, "roc_and_gains", f"Contacting the 20% of customers the model rates least likely to return reaches {100*gains[k20]:.0f}% of the customers who really lapse; the '{rule[:22]}' rule reaches {100*gains_b[k20]:.0f}%. With no model, a random 20% would reach 20%.", "9. Final exam")
rep.result("EXAM share of lapsing customers reached by contacting bottom 20% (model)", round(float(gains[k20]), 4)); rep.result("EXAM same, best baseline", round(float(gains_b[k20]), 4))

# %% [markdown]
# ## 2. Calibration: are the percentages believable?
# I sort exam customers by predicted chance, cut them into 10 equal groups, and in each group compare the average predicted chance with the share who really returned. Perfect calibration lies on the diagonal.
#
# **If it is off:** I fix it with a monotone mapping learned **only from the development data's own time-ordered test predictions** (never from the exam). That mapping is applied to the exam without peeking.

# %%
oof_p, oof_y = [], []
folds = time_folds(DEV_CUTOFFS, DEV_CUTOFFS[5:])
with stage("oof", 900):
    for tr, v in folds:
        a, b = dev[dev.cutoff.isin(tr)], dev[dev.cutoff == v]
        if a.y.nunique() < 2 or b.y.nunique() < 2: continue
        oof_p.append(clone(make_model()).fit(a[FEATS], a.y).predict_proba(b[FEATS])[:, 1]); oof_y.append(b.y.values)
oof_p, oof_y = np.concatenate(oof_p), np.concatenate(oof_y)
iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(oof_p, oof_y)
p_cal = iso.predict(p)
def reliability(pp, yy, bins=10):
    q = pd.qcut(pd.Series(pp).rank(method="first"), bins, labels=False)
    g = pd.DataFrame({"pred": pp, "obs": yy, "q": q}).groupby("q").agg(pred=("pred", "mean"), obs=("obs", "mean"), n=("obs", "size"))
    return g, float((g.n * (g.pred - g.obs).abs()).sum() / g.n.sum())
g_raw, ece_raw = reliability(p, y); g_cal, ece_cal = reliability(p_cal, y)
b_raw, b_cal = brier_score_loss(y, p), brier_score_loss(y, p_cal)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
ax[0].plot([0, 1], [0, 1], "k:", lw=1); ax[0].plot(g_raw.pred, g_raw.obs, "o-", label=f"as predicted (error {ece_raw:.3f})"); ax[0].plot(g_cal.pred, g_cal.obs, "s-", color="C3", label=f"after recalibration (error {ece_cal:.3f})")
ax[0].set_xlabel("average predicted chance of returning"); ax[0].set_ylabel("share who really returned"); ax[0].legend(); ax[0].set_title("Reliability on the exam")
ax[1].hist(p, bins=30, color="#4c78a8", alpha=.8); ax[1].set_xlabel("predicted chance of returning"); ax[1].set_ylabel("exam customers"); ax[1].set_title("How confident is the model?")
rep.fig(fig, "calibration", (f"The average gap between predicted and real return rate (calibration error) is {ece_raw:.3f} as predicted and {ece_cal:.3f} after the development-only recalibration. Brier score moves from {b_raw:.3f} to {b_cal:.3f}. The exam base rate is {y.mean():.1%} against {oof_y.mean():.1%} in development. " + ("The recalibration made the gap larger: it learned the development base rate, and the exam season differs." if ece_cal > ece_raw else "The recalibration helped.")), "10. Calibration")
rep.result("EXAM calibration error raw", round(ece_raw, 4)); rep.result("EXAM calibration error recalibrated", round(ece_cal, 4)); rep.result("EXAM Brier recalibrated", round(float(b_cal), 4))

# %% [markdown]
# **Reading it.** The calibration error is the customer-weighted average gap across the 10 groups, in probability points. The exam base rate also differs from development, which alone shifts calibration: a model trained on a season where fewer customers returned will say too little in a season where more return. That is a limit of any single-season exam, and I note it in `NOTES.md`.

# %%
fig, ax = plt.subplots(figsize=(7, 4)); ax.plot([0, 1], [0, 1], "k:", lw=1)
cb = pd.DataFrame({"p": p, "y": y}); cb["bin"] = pd.cut(cb.p, np.linspace(0, 1, 11)); gb = cb.groupby("bin").agg(pred=("p", "mean"), obs=("y", "mean"), n=("y", "size")).dropna()
ax.scatter(gb.pred, gb.obs, s=gb.n / gb.n.max() * 400 + 20, alpha=.7); ax.set_xlabel("predicted chance (equal-width bins)"); ax.set_ylabel("share who really returned"); ax.set_title("Same check, equal-width bins (dot size = customers)")
sparse = int((gb.n < 20).sum())
rep.fig(fig, "calibration_equal_width", (f"Equal-width bins put {gb.n.iloc[0]:,} customers in the lowest bin and {gb.n.iloc[-1]:,} in the highest. {sparse} of the {len(gb)} bins hold fewer than 20 customers" + (", so read the small dots loosely." if sparse else ", so every dot rests on a fair number of customers.")), "10. Calibration")

# %% [markdown]
# ## 3. Where does the model go wrong?
# **Why:** one overall score hides who suffers. I split the exam customers into groups the shop can recognise and score each one.

# %%
def subgroup(col, labels=None):
    g = pd.DataFrame({"grp": col.values, "y": y, "p": p}).dropna()
    rows = []
    for k, s in g.groupby("grp", observed=True):
        r = {"group": str(k), "customers": len(s), "base_rate": s.y.mean(), "avg_predicted": s.p.mean(), "brier": brier_score_loss(s.y, s.p)}
        r["auc"] = roc_auc_score(s.y, s.p) if s.y.nunique() > 1 and len(s) >= 30 else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
sg_r = subgroup(pd.cut(exam.recency, [-1, 30, 60, 90, 180, 10_000], labels=["0-30", "31-60", "61-90", "91-180", "180+"]))
sg_f = subgroup(pd.cut(exam.frequency, [0, 1, 2, 4, 8, 10_000], labels=["1", "2", "3-4", "5-8", "9+"]))
sg_m = subgroup(pd.qcut(exam.monetary.rank(method="first"), 5, labels=["lowest 20%", "2nd", "3rd", "4th", "top 20%"]))
sg_u = subgroup(exam.is_uk.map({1: "UK", 0: "overseas"}))
display(sg_r.round(3)); display(sg_f.round(3))

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
for a_, s, t in zip(ax, (sg_r, sg_f), ("days since last order", "orders so far")):
    x = np.arange(len(s)); a_.bar(x - .2, s.base_rate * 100, .4, label="really returned"); a_.bar(x + .2, s.avg_predicted * 100, .4, label="model's average", color="C3")
    a_.set_xticks(x); a_.set_xticklabels([f"{g}\nn={n}" for g, n in zip(s.group, s.customers)], fontsize=8); a_.set_xlabel(t); a_.set_ylabel("% returning within 90 days"); a_.legend()
worst_r = sg_r.loc[(sg_r.avg_predicted - sg_r.base_rate).abs().idxmax()]
rep.fig(fig, "subgroup_calibration", f"The biggest gap between real and predicted return rate by recency is in '{worst_r.group}' days: {100*worst_r.base_rate:.0f}% really returned and the model averaged {100*worst_r.avg_predicted:.0f}% ({int(worst_r.customers)} customers).", "11. Mistakes")

# %%
allsg = pd.concat([sg_r.assign(by="recency"), sg_f.assign(by="frequency"), sg_m.assign(by="spend"), sg_u.assign(by="country")], ignore_index=True)
fig, ax = plt.subplots(figsize=(10, 4.4)); a2 = allsg.dropna(subset=["auc"])
ax.barh(a2.by + ": " + a2.group, a2.auc, color=np.where(a2.auc < ex["auc"], "#c0504d", "#4c78a8")); ax.axvline(ex["auc"], color="k", ls="--", label=f"overall {ex['auc']:.3f}"); ax.set_xlim(.4, 1); ax.set_xlabel("AUC inside the group (groups with 30+ customers and both outcomes)"); ax.legend(); ax.invert_yaxis(); ax.tick_params(axis="y", labelsize=7)
w = a2.loc[a2.auc.idxmin()]; bst = a2.loc[a2.auc.idxmax()]
rep.fig(fig, "subgroup_auc", f"Ranking is hardest inside '{w.by}: {w.group}' (AUC {w.auc:.3f}, {int(w.customers)} customers) and easiest inside '{bst.by}: {bst.group}' ({bst.auc:.3f}). Within a narrow group every customer looks alike, so some drop against the overall {ex['auc']:.3f} is expected.", "11. Mistakes")

# %%
thr_grid = np.linspace(.05, .95, 91)
f1 = [(2 * ((oof_p >= t) & (oof_y == 1)).sum() / max(((oof_p >= t).sum() + (oof_y == 1).sum()), 1)) for t in thr_grid]; thr = float(thr_grid[int(np.argmax(f1))])
cmx = confusion_matrix(y, p >= thr)
fig, ax = plt.subplots(figsize=(5.8, 4.4)); sns.heatmap(cmx, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax, xticklabels=["predicted: lapse", "predicted: return"], yticklabels=["really lapsed", "really returned"])
tn, fp, fn, tp = cmx.ravel()
rep.fig(fig, "confusion_matrix", f"At the cut-off {thr:.2f} (chosen on development data only), the model correctly flags {tn} of {tn+fp} lapsing customers and wrongly flags {fn} of {fn+tp} returners as lapsing. A different cut-off trades one mistake for the other.", "11. Mistakes")
rep.result("EXAM threshold (from development)", round(thr, 2))

# %%
wr = exam.assign(p=p).assign(err=np.abs(y - p)).sort_values("err", ascending=False)
fig, ax = plt.subplots(figsize=(8, 5)); sc = ax.scatter(exam.recency + 1, p, c=y, cmap="coolwarm_r", s=14, alpha=.6); ax.set_xscale("log")
bad = wr.head(12); ax.scatter(bad.recency + 1, bad.p, s=80, facecolors="none", edgecolors="k", label="12 worst misses"); ax.legend()
ax.set_xlabel("days since last order (log scale)"); ax.set_ylabel("predicted chance of returning"); plt.colorbar(sc, label="really returned (1) or not (0)")
rep.fig(fig, "mistake_map", f"The 12 worst misses (circled) include {int((bad.y == 1).sum())} customers the model gave a low chance who then returned and {int((bad.y == 0).sum())} given a high chance who did not. The largest miss was customer {int(bad.cust.iloc[0])} at predicted {bad.p.iloc[0]:.2f} (outcome {int(bad.y.iloc[0])}).", "11. Mistakes")
wr.head(12)[["cust", "p", "y", "recency", "frequency", "monetary", "orders_90", "since_gap"]].round(2)

# %% [markdown]
# **What the worst misses show.** Read the table of worst misses and the circled dots above: these are the first rows to study when improving the model. Some big surprises are the price of predicting human behaviour, and I show every one of them.
#
# ## 4. What did the model learn?
# ### Permutation importance
# **Why this and not the model's own importance:** it measures how much the score on the exam *customers* drops when a column is scrambled, so it reflects real use and is not biased towards numbers with many distinct values.

# %%
with stage("permutation", 900):
    pi = permutation_importance(model, exam[FEATS], y, scoring="roc_auc", n_repeats=10 if not SMOKE else 3, random_state=SEED, n_jobs=1)
imp = pd.DataFrame({"mean": pi.importances_mean, "std": pi.importances_std}, index=FEATS).sort_values("mean")
NICE = {"recency": "days since last order", "frequency": "number of orders", "monetary": "total spend", "aov": "average order value", "lines": "product lines bought", "products": "distinct products", "tenure": "days since first order", "gap_mean": "average gap between orders", "since_gap": "overdue ratio", "orders_30": "orders in last 30 days", "orders_90": "orders in last 90 days", "orders_180": "orders in last 180 days", "rev_90": "spend in last 90 days", "return_lines": "return lines", "is_uk": "UK customer", "qty_per_line": "items per line"}
fig, ax = plt.subplots(figsize=(8.5, 5.2)); ax.barh([NICE[i] for i in imp.index], imp["mean"], xerr=imp["std"], color="#4c78a8", capsize=3); ax.set_xlabel("drop in exam AUC when this column is shuffled"); ax.axvline(0, color="k", lw=.8)
t3 = imp.index[::-1][:3]
rep.fig(fig, "permutation_importance", f"Shuffling '{NICE[t3[0]]}' costs {imp.loc[t3[0],'mean']:.3f} AUC, '{NICE[t3[1]]}' {imp.loc[t3[1],'mean']:.3f} and '{NICE[t3[2]]}' {imp.loc[t3[2],'mean']:.3f}. {int((imp['mean'] <= 0.001).sum())} of {len(imp)} features cost almost nothing on their own because other columns carry the same information.", "12. What the model learned")
top4 = list(imp.index[::-1][:4])
rep.result("top feature by permutation importance", top4[0]); rep.result("2nd feature", top4[1]); rep.result("3rd feature", top4[2])

# %% [markdown]
# ### SHAP: which way does each feature push?
# Permutation importance says how much a feature matters. SHAP adds the direction. Each dot is one customer: the horizontal position is how much that feature pushed this customer's chance up (right) or down (left), the colour is the feature's value (red = high).
# **Cost note:** SHAP is slow, so I explain a random sample of 300 exam customers and use 100 others as the "average customer" reference.

# %%
rs = np.random.default_rng(SEED)
bg = exam[FEATS].sample(min(100, len(exam)), random_state=SEED)
Xs = exam[FEATS].sample(min(300, len(exam)), random_state=SEED + 1)
f_pred = lambda X: model.predict_proba(pd.DataFrame(X, columns=FEATS))[:, 1]
with stage("shap", 1200):
    expl = shap.Explainer(f_pred, shap.maskers.Independent(bg.values, max_samples=100), algorithm="permutation", feature_names=FEATS)
    sv = expl(Xs.values, max_evals=2 * len(FEATS) + 1)
sv.feature_names = [NICE[c] for c in FEATS]
plt.figure(figsize=(8.5, 5.5)); shap.plots.beeswarm(sv, max_display=12, show=False, plot_size=None)
fig = plt.gcf(); fig.set_size_inches(8.5, 5.5)
ms = pd.Series(np.abs(sv.values).mean(0), index=FEATS).sort_values(ascending=False)
rho = pd.Series({c: pd.Series(Xs[c].values).rank().corr(pd.Series(sv.values[:, i]).rank()) for i, c in enumerate(FEATS)})
rep.fig(fig, "shap_beeswarm", f"By average push on the prediction the top features are '{NICE[ms.index[0]]}' ({ms.iloc[0]:.3f}), '{NICE[ms.index[1]]}' ({ms.iloc[1]:.3f}) and '{NICE[ms.index[2]]}' ({ms.iloc[2]:.3f}). Higher values of '{NICE[ms.index[0]]}' {'raise' if rho[ms.index[0]] > 0 else 'lower'} the chance of returning (rank correlation {rho[ms.index[0]]:+.2f}).", "12. What the model learned")
rep.result("top feature by mean |SHAP|", ms.index[0])

# %%
c0 = ms.index[0]; i0 = FEATS.index(c0)
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].scatter(Xs[c0], sv.values[:, i0], s=10, alpha=.5); ax[0].axhline(0, color="k", lw=.8); ax[0].set_xlabel(NICE[c0]); ax[0].set_ylabel("push on predicted chance"); ax[0].set_title(f"SHAP dependence: {NICE[c0]}")
if c0 in ("recency", "tenure", "monetary", "rev_90", "frequency"): ax[0].set_xscale("log" if Xs[c0].min() > 0 else "symlog", **({} if Xs[c0].min() > 0 else {"linthresh": 1}))  # a symlog axis drew an empty negative half
c1 = ms.index[1]; i1 = FEATS.index(c1)
ax[1].scatter(Xs[c1], sv.values[:, i1], s=10, alpha=.5, color="C1"); ax[1].axhline(0, color="k", lw=.8); ax[1].set_xlabel(NICE[c1]); ax[1].set_title(f"SHAP dependence: {NICE[c1]}")
if c1 in ("recency", "tenure", "monetary", "rev_90", "frequency"): ax[1].set_xscale("log" if Xs[c1].min() > 0 else "symlog", **({} if Xs[c1].min() > 0 else {"linthresh": 1}))
lowv, highv = Xs[c0].quantile(.1), Xs[c0].quantile(.9)
sl = sv.values[Xs[c0].values <= lowv, i0].mean(); sh = sv.values[Xs[c0].values >= highv, i0].mean()
rep.fig(fig, "shap_dependence", f"For '{NICE[c0]}', customers in the lowest 10% of values (at most {lowv:,.0f}) get an average push of {sl:+.3f} and those in the top 10% (at least {highv:,.0f}) get {sh:+.3f}. Wide vertical spread at one value means other features change the effect.", "12. What the model learned")

# %% [markdown]
# ### Partial dependence: the model's average answer as one feature moves
# **Why also this:** SHAP describes a sample of customers. Partial dependence sweeps one feature across its range for *everyone* and averages the model's output, which gives a smooth curve a business reader can follow.

# %%
Xp = exam[FEATS].astype(float).sample(min(1500, len(exam)), random_state=SEED)
fig, ax = plt.subplots(1, 4, figsize=(16, 3.8)); ends = {}
for a_, c in zip(ax, top4):
    r = partial_dependence(model, Xp, [c], grid_resolution=30, kind="average")
    gv, av = r["grid_values"][0], r["average"][0]; a_.plot(gv, av * 100, lw=2); a_.set_xlabel(NICE[c]); a_.set_ylabel("average predicted chance (%)")
    sns.rugplot(Xp[c], ax=a_, height=.04, alpha=.2, color="k"); a_.set_xlim(gv[0], gv[-1]); ends[c] = (gv[0], av[0], gv[-1], av[-1])
c = top4[0]
rep.fig(fig, "partial_dependence", f"Sweeping '{NICE[c]}' from {ends[c][0]:,.0f} to {ends[c][2]:,.0f} moves the average predicted chance of returning from {100*ends[c][1]:.0f}% to {100*ends[c][3]:.0f}%. The small ticks at the bottom show where customers actually are, so ignore the parts of a curve with no ticks.", "12. What the model learned")

# %% [markdown]
# **Do the three views agree?** Permutation importance, SHAP and partial dependence are three different questions asked of the same model. When their top features agree (see the result lines), I trust the story more than any one chart. Where they disagree, the likely cause is features that carry the same information, so shuffling one costs little because another one covers for it.
#
# ## What this means for the shop
# * The model finds returning customers better than the best simple rule only by the amount shown in the first chart, and the bootstrap tells how sure that is. If the gain is small, the cheap rule "contact people who have not ordered for a while" is nearly as good and far simpler to run.
# * The exam covers one 90-day window that includes the Christmas run-up, so it does not tell how the model does in January or July.
# * Customers with no Customer ID were excluded from the start. Nothing here says anything about them.

# %%
print("figures:", rep.count()); print({k: v for k, v in rep.res.items() if k.startswith("EXAM")})
