# %% [markdown]
# # Phishing, part 2: the cost of being wrong
#
# A filter makes two kinds of mistakes and they do not cost the same. In this study a **false alarm** (a safe page sent for review) costs **1 unit** and a **missed phish** (a bad page let through) costs **10 units**. The 10 is my assumption, since the real figure depends on the business, so the cost curves below also show 1, 3, 30 and 100. Every result is priced as **cost per 1,000 pages**: lower is better.
#
# What this notebook does, in order:
# 1. Price the dumb answers first (flag nothing, flag everything, one-line rules).
# 2. Show how much a random split flatters a model compared with a grouped split (part 1 explained why).
# 3. Compare models with 3-fold grouped cross-validation (CV): fit on two thirds of the domains, score the other third, repeat.
# 4. Draw the **cost curve**: cost against the flag threshold, for several miss costs. Choose the threshold from it.
# 5. Ask what happens at realistic phishing shares (1 in 100 pages), not the file's 1 in 2.
# 6. **Feature-family ablations**: which family of columns can the model not live without?
# 7. A very small readable model against a boosted one, and what each costs in speed and size.
#
# The locked exam (20% of domains) is cut off in the first code cell and never touched here.
#
# Glossary: **Threshold** = the score above which a page is flagged. **TPR / recall** = share of phishing pages that get flagged. **FPR** = share of safe pages that get flagged. **Ablation** = remove or isolate a group of columns and see what the score does. **Iso-cost line** = a line on the ROC plot where every point has the same total cost.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.base import clone
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, wilson, NJOBS, Results
from data import load, FEATS, FAMILIES, FAMILY_OF, SEED
from models import *
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
LEG, PHI, FAMC = "#5c7c8a", "#c0504d", {"URL text": "#5c7c8a", "Host name": "#7fa6a0", "Page content": "#c9a45c", "Outside lookups": "#c0504d"}
d = load()
dev_i, exam_i = split_exam(d)
dev = d.iloc[dev_i].reset_index(drop=True)          # the exam rows are never read in this notebook
assert not (set(dev.domain) & set(d.iloc[exam_i].domain))
X, y = dev[FEATS], dev.y
fl = folds(dev, 3); PI = float(y.mean())
FAST = lgbm(NJOBS, n_estimators=100, learning_rate=0.1)
R["exam share of domains"] = 0.2; R["dev rows"] = len(dev)
print("smoke run" if SMOKE else "full run", "| dev rows", len(dev), "| exam rows locked", len(exam_i), "| cost: false alarm", C_FP, "missed phish", C_FN)

# %% [markdown]
# ## 1. Price the dumb answers first
# **Guess 1:** with a miss costing 10 times a false alarm and half the file being phishing, "flag everything" beats every one-line rule. If it does, a model has to clear a high bar, because flagging everything is useless in real life (nothing gets through).

# %%
flag_none = cost_per_1000(y, np.zeros(len(y)), 2, c_fn=C_FN)           # nobody flagged
flag_all = cost_per_1000(y, np.ones(len(y)), 0, c_fn=C_FN)             # everybody flagged
rules = {"no 'www' in the address": (dev.nb_www == 0), "address has no https": (dev.scheme == "http"), "page_rank 1 or lower": (dev.page_rank <= 1),
         "zero web traffic": (dev.web_traffic == 0), "not indexed by the search engine": (dev.google_index == 1), "address over 75 characters": (dev.length_url > 75),
         "domain younger than 1 year": (dev.domain_age < 365), "has a scam word": (dev.phish_hints > 0)}
rows = [{"rule": "flag nothing", "tpr": 0., "fpr": 0., "cost": flag_none}, {"rule": "flag everything", "tpr": 1., "fpr": 1., "cost": flag_all}]
for k, m in rules.items():
    tp, fp, fn, tn = confusion(y, m.astype(float), .5)
    rows.append({"rule": k, "tpr": tp / (tp + fn), "fpr": fp / (fp + tn), "cost": cost_per_1000(y, m.astype(float), .5)})
bt = pd.DataFrame(rows).set_index("rule").sort_values("cost")
best_rule = bt.drop(["flag nothing", "flag everything"]).cost.idxmin()
verdict("flag-everything beats every one-line rule on cost", flag_all <= bt.drop(["flag nothing", "flag everything"]).cost.min(), f"flag everything costs {flag_all:.0f} per 1,000; flag nothing {flag_none:.0f}; the best one-line rule is '{best_rule}' at {bt.cost[best_rule]:.0f}.")
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.barh(bt.index, bt.cost, color=[PHI if i in ("flag nothing", "flag everything") else LEG for i in bt.index]); ax.invert_yaxis(); ax.set_xlabel("cost per 1,000 pages (miss = 10, false alarm = 1)")
for i, v in enumerate(bt.cost): ax.text(v, i, f" {v:.0f}", va="center", fontsize=8)
rep.fig(fig, "dumb_rule_costs", f"Cost per 1,000 pages for the dumb answers. Flag nothing: {flag_none:.0f}. Flag everything: {flag_all:.0f}. Best one-line rule: '{best_rule}' at {bt.cost[best_rule]:.0f}. A model has to beat the cheapest of these.", "2. Pricing the mistakes")
R["cost: flag nothing"] = float(flag_none); R["cost: flag everything"] = float(flag_all); R["cost: best one-line rule"] = float(bt.cost[best_rule]); R["best one-line rule"] = best_rule
BASE_COST = float(min(flag_all, bt.cost[best_rule]))

# %% [markdown]
# ## 2. Does a random split flatter the model?
# **Guess 2:** the same model scores clearly higher with random folds than with domain-grouped folds, because it can lean on repeated websites (part 1 measured that overlap).

# %%
rk = list(StratifiedKFold(3, shuffle=True, random_state=SEED).split(X, y))
t0 = time.time(); er = cv_eval(FAST, X, y, rk); eg = cv_eval(FAST, X, y, fl); print(f"two CV runs {time.time()-t0:.1f}s")
gap_auc = er["auc"] - eg["auc"]; gap_cost = eg["cost"] - er["cost"]
verdict("random folds score higher than grouped folds", gap_auc > 0, f"AUC {er['auc']:.4f} (random) against {eg['auc']:.4f} (grouped); cost per 1,000 {er['cost']:.0f} against {eg['cost']:.0f}. The random-fold model looks {100*gap_cost/er['cost']:.0f}% cheaper to run than it is.")
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, key, lab in ((axs[0], "aucs", "AUC per fold"), (axs[1], "costs", "cost per 1,000 per fold")):
    for j, (nm, e, c) in enumerate((("random folds", er, PHI), ("grouped folds", eg, LEG))):
        ax.scatter([j] * 3, e[key], color=c, s=40); ax.plot([j - .15, j + .15], [e[key].mean()] * 2, c="k")
    ax.set_xticks([0, 1], ["random folds", "grouped folds"]); ax.set_title(lab, fontsize=10)
rep.fig(fig, "random_vs_grouped_cv", f"Same model, same rows, different folds. Random folds give mean AUC {er['aucs'].mean():.4f} and grouped folds {eg['aucs'].mean():.4f}; cost {er['costs'].mean():.0f} against {eg['costs'].mean():.0f} per 1,000. Each dot is one fold, the bar is the mean.", "2. Pricing the mistakes")
R["CV AUC random folds"] = float(er["auc"]); R["CV AUC grouped folds"] = float(eg["auc"])

# %% [markdown]
# ## 3. Model line-up with grouped CV
# **Guess 3:** boosted trees beat logistic regression by more than the fold-to-fold spread. **Why I ask:** if they only tie, a simpler model is the better pick.

# %%
Z = zoo(NJOBS); res = {}
for k, m in Z.items():
    with stage(k, 300): res[k] = cv_eval(m, X, y, fl)
tab = pd.DataFrame({k: {"auc mean": v["aucs"].mean(), "auc std": v["aucs"].std(), "cost mean": v["costs"].mean(), "cost std": v["costs"].std(), "threshold": v["t"]} for k, v in res.items()}).T
bestm = tab["cost mean"].idxmin(); gap = (tab.loc["Logistic regression", "auc mean"] - tab.loc["LightGBM", "auc mean"])
verdict("boosted trees beat logistic regression by more than the fold spread", tab.loc["LightGBM", "auc mean"] - tab.loc["Logistic regression", "auc mean"] > tab.loc[["LightGBM", "Logistic regression"], "auc std"].max(), f"AUC LightGBM {tab.loc['LightGBM','auc mean']:.4f} +/- {tab.loc['LightGBM','auc std']:.4f} against logistic {tab.loc['Logistic regression','auc mean']:.4f} +/- {tab.loc['Logistic regression','auc std']:.4f}.")
tab.round(4)

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True, layout="constrained")
order = tab.sort_values("auc mean").index
for ax, key, lab in ((axs[0], "aucs", "AUC (higher is better)"), (axs[1], "costs", "cost per 1,000 (lower is better)")):
    for j, nm in enumerate(order):
        v = res[nm][key]; ax.scatter(v, [j] * len(v), color=LEG, s=30, zorder=3); ax.plot([v.mean()] * 2, [j - .3, j + .3], c=PHI, lw=2)
    ax.set_yticks(range(len(order)), order); ax.set_xlabel(lab)
axs[1].axvline(BASE_COST, ls="--", c="k", lw=1); axs[1].text(BASE_COST, len(order) - .6, " cheapest dumb answer", fontsize=8)
rep.fig(fig, "model_lineup", f"Five models on three domain-grouped folds (dots = folds, red = mean). Lowest mean cost: {bestm} at {tab.loc[bestm,'cost mean']:.0f} per 1,000, against {BASE_COST:.0f} for the cheapest dumb answer. Highest AUC: {tab['auc mean'].idxmax()} ({tab['auc mean'].max():.4f}).", "3. Models and the cost curve")
for k in tab.index: R[f"CV cost: {k}"] = float(tab.loc[k, "cost mean"]); R[f"CV AUC: {k}"] = float(tab.loc[k, "auc mean"])

# %%
fpr_g = np.linspace(0, 1, 201)
fig, ax = plt.subplots(figsize=(6.2, 5.2))
for nm, c in zip(["Logistic regression", "Random forest", "LightGBM"], ["#9db4c0", "#c9a45c", PHI]):
    f_, t_, _ = roc_curve(y, res[nm]["p"]); ax.plot(f_, t_, color=c, label=f"{nm} (AUC {res[nm]['auc']:.3f})")
slope = C_FP * (1 - PI) / (C_FN * PI)
for k_ in (0.0, 0.08, 0.2):
    ax.plot(fpr_g, np.clip(k_ + slope * fpr_g, 0, 1), ls=":", c="k", lw=1)
ax.text(.04, .24, "dotted: equal-cost lines", fontsize=8)
for nm, r_ in bt.iterrows():
    if nm not in ("flag nothing", "flag everything"): ax.scatter(r_.fpr, r_.tpr, color="k", s=14)
ax.set_xlabel("false alarm rate (FPR)"); ax.set_ylabel("share of phishing caught (TPR)"); ax.legend(loc="lower right", fontsize=8); ax.set_xlim(0, 1); ax.set_ylim(0, 1.01)
rep.fig(fig, "roc_isocost", f"ROC curves with equal-cost lines. With a miss costing {C_FN/C_FP:.0f} times a false alarm and {PI:.0%} phishing, the equal-cost lines have slope {slope:.2f}: the best point on each curve is where it first touches the lowest such line. Black dots are the one-line rules.", "3. Models and the cost curve")

# %% [markdown]
# ## 4. The cost curve and the choice of threshold
# **Guess 4:** the more a miss costs, the lower the best threshold (flag more pages), and the curve is flat near its minimum, so the exact threshold is not delicate.

# %%
p = res["LightGBM"]["p"]; grid = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(7.5, 4.2)); best_t = {}
cmap = plt.cm.viridis(np.linspace(0, .85, len(RATIOS)))
for r_, c in zip(RATIOS, cmap):
    g, cc = cost_curve(y, p, c_fn=r_); t_, m_ = best_threshold(y, p, c_fn=r_); best_t[r_] = t_
    ax.plot(g, cc, color=c, label=f"miss costs {r_}x"); ax.scatter([t_], [m_], color=c, zorder=3)
ax.set_yscale("log"); ax.set_xlabel("flag a page when its score is at least this"); ax.set_ylabel("cost per 1,000 pages (log scale)"); ax.legend(fontsize=8)
mono = all(best_t[a] >= best_t[b] for a, b in zip(RATIOS[:-1], RATIOS[1:]))
verdict("a higher miss cost gives a lower best threshold", mono, "best thresholds: " + ", ".join(f"{r_}x -> {best_t[r_]:.2f}" for r_ in RATIOS) + ".")
rep.fig(fig, "cost_curves", f"Cost against threshold for LightGBM out-of-fold scores. Best thresholds by miss cost: " + ", ".join(f"{r_}x {best_t[r_]:.2f}" for r_ in RATIOS) + ". Dots mark each minimum.", "3. Models and the cost curve")
T10, C10 = best_threshold(y, p, c_fn=C_FN)
R["chosen threshold (miss costs 10x)"] = float(T10)

# %%
flat = [(t_, c_) for t_, c_ in zip(*cost_curve(y, p, c_fn=C_FN)) if c_ <= C10 * 1.1]
fig, ax = plt.subplots(figsize=(7.5, 4))
g, cc = cost_curve(y, p, c_fn=C_FN); ax.plot(g, cc, color=PHI); ax.axvspan(min(a for a, _ in flat), max(a for a, _ in flat), alpha=.15, color=LEG)
ax.axhline(BASE_COST, ls="--", c="k", lw=1); ax.text(.02, BASE_COST * 1.03, "cheapest dumb answer", fontsize=8)
ax.scatter([T10], [C10], color="k", zorder=3); ax.set_xlabel("threshold"); ax.set_ylabel("cost per 1,000 pages"); ax.set_ylim(0, min(cc.max(), BASE_COST * 3))
w_ = max(a for a, _ in flat) - min(a for a, _ in flat)
rep.fig(fig, "threshold_flatness", f"The chosen threshold is {T10:.2f}, with cost {C10:.0f} per 1,000, which is {100*(1-C10/BASE_COST):.0f}% below the cheapest dumb answer. Any threshold in the shaded band (width {w_:.2f}) stays within 10% of the minimum.", "3. Models and the cost curve")
R["CV cost at chosen threshold"] = float(C10); R["CV cost saving vs dumb answer %"] = float(100 * (1 - C10 / BASE_COST))

# %%
rows = []
for r_ in RATIOS:
    t_ = best_t[r_]; tp, fp, fn, tn = confusion(y, p, t_)
    rows.append({"miss cost": r_, "flagged share": (tp + fp) / len(y), "recall": tp / (tp + fn), "false alarm rate": fp / (fp + tn), "precision": tp / max(tp + fp, 1)})
op = pd.DataFrame(rows).set_index("miss cost")
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for c_, col in zip(["recall", "false alarm rate", "precision", "flagged share"], [PHI, LEG, "#c9a45c", "#9db4c0"]): ax.plot(op.index.astype(str), 100 * op[c_], marker="o", color=col, label=c_)
ax.set_xlabel("how many times a miss costs a false alarm"); ax.set_ylabel("%"); ax.legend(fontsize=8)
rep.fig(fig, "operating_points", f"What each miss cost buys. Going from 1x to {RATIOS[-1]}x moves recall from {100*op.recall.iloc[0]:.1f}% to {100*op.recall.iloc[-1]:.1f}% and the false alarm rate from {100*op['false alarm rate'].iloc[0]:.1f}% to {100*op['false alarm rate'].iloc[-1]:.1f}%.", "3. Models and the cost curve")

# %%
tp, fp, fn, tn = confusion(y, p, T10)
fig, ax = plt.subplots(figsize=(4.6, 3.8))
cmx = np.array([[tn, fp], [fn, tp]]); sns.heatmap(cmx, annot=True, fmt=",", cmap="Blues", cbar=False, ax=ax, xticklabels=["not flagged", "flagged"], yticklabels=["safe", "phishing"])
rep.fig(fig, "confusion_dev", f"At threshold {T10:.2f} on practice folds: {tp:,} phishing pages caught, {fn:,} missed, {fp:,} safe pages flagged and {tn:,} passed. Missed phish carry {C_FN*fn:,.0f} of the {C_FN*fn+fp:,.0f} total cost units.", "3. Models and the cost curve")

# %% [markdown]
# ## 5. A realistic mix of pages
# **Why:** the file is half phishing. On a real feed maybe 1 page in 100 is phishing. The same model then raises many more false alarms per real catch, and the best threshold moves. I re-weight the out-of-fold results to other phishing shares by rescaling the two classes (an exact change for a fixed model and threshold). I keep a 10x miss cost.

# %%
prevs = [0.5, 0.2, 0.1, 0.05, 0.01]
rows = []
for pv in prevs:
    t_, c_ = best_threshold(y, p, c_fn=C_FN, prev=pv); tp, fp, fn, tn = confusion(y, p, t_)
    rows.append({"prev": pv, "threshold": t_, "cost": c_, "flag_all": 1000 * (1 - pv), "flag_none": 1000 * pv * C_FN, "precision": precision_at_prev(tp / (tp + fn), fp / (fp + tn), pv), "recall": tp / (tp + fn)})
pvt = pd.DataFrame(rows).set_index("prev")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].plot(pvt.index.astype(str), pvt.cost, marker="o", color=PHI, label="model at its best threshold"); axs[0].plot(pvt.index.astype(str), pvt.flag_all, ls="--", color=LEG, label="flag everything"); axs[0].plot(pvt.index.astype(str), pvt.flag_none, ls=":", color="k", label="flag nothing")
axs[0].set_xlabel("share of pages that are phishing"); axs[0].set_ylabel("cost per 1,000 pages"); axs[0].legend(fontsize=8)
axs[1].plot(pvt.index.astype(str), 100 * pvt.precision, marker="o", color=PHI, label="precision (flagged pages that are phishing)"); axs[1].plot(pvt.index.astype(str), 100 * pvt.recall, marker="o", color=LEG, label="recall"); axs[1].set_xlabel("share of pages that are phishing"); axs[1].set_ylabel("%"); axs[1].legend(fontsize=8)
rep.fig(fig, "prevalence_shift", f"At 1 phishing page in 100 the best threshold gives precision {100*pvt.precision.iloc[-1]:.0f}% (about {1/pvt.precision.iloc[-1]:.1f} flags per real phish) against {100*pvt.precision.iloc[0]:.0f}% on the file's 50% mix. The best threshold moves from {pvt.threshold.iloc[0]:.2f} to {pvt.threshold.iloc[-1]:.2f}.", "3. Models and the cost curve")
R["precision at 1% phishing share"] = float(pvt.precision.iloc[-1]); R["recall at 1% phishing share"] = float(pvt.recall.iloc[-1]); R["threshold at 1% phishing share"] = float(pvt.threshold.iloc[-1])

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for pv, c in zip(prevs, plt.cm.magma(np.linspace(.1, .75, len(prevs)))):
    g, cc = cost_curve(y, p, c_fn=C_FN, prev=pv); ax.plot(g, cc / cc.max(), color=c, label=f"{pv:.0%} phishing")
ax.set_xlabel("threshold"); ax.set_ylabel("cost, scaled to each curve's own maximum"); ax.legend(fontsize=8)
rep.fig(fig, "cost_curves_by_prevalence", f"Cost curves for five phishing shares, each scaled to its own maximum so the minima can be compared. The minimum sits at {pvt.threshold.iloc[0]:.2f} for {prevs[0]:.0%} and at {pvt.threshold.iloc[-1]:.2f} for {prevs[-1]:.0%}.", "3. Models and the cost curve")

# %% [markdown]
# ## 6. Feature-family ablations
# **Guess 5:** dropping the outside lookups hurts the most of the four families, since they hold the strongest single columns (part 1). **Guess 6:** a model that sees only the address text still beats the dumb answers by a wide margin.
# I use the 100-tree fast LightGBM and the same 3 grouped folds for all of these.

# %%
def run(cols, model=FAST):
    return cv_eval(model, dev[cols], y, fl)
t0 = time.time()
full = run(FEATS); only = {f: run(FAMILIES[f]) for f in FAMILIES}; drop = {f: run([c for c in FEATS if FAMILY_OF[c] != f]) for f in FAMILIES}
print(f"ablations {time.time()-t0:.1f}s")
ab = pd.DataFrame({"only": {f: only[f]["cost"] for f in FAMILIES}, "dropped": {f: drop[f]["cost"] for f in FAMILIES}, "only_auc": {f: only[f]["auc"] for f in FAMILIES}, "dropped_auc": {f: drop[f]["auc"] for f in FAMILIES}})
worst_drop = ab.dropped.idxmax()
verdict("dropping the lookups hurts the most", worst_drop == "Outside lookups", f"cost with everything {full['cost']:.0f}; dropping each family gives " + ", ".join(f"{f} {ab.dropped[f]:.0f}" for f in FAMILIES) + f". Largest rise: {worst_drop}.")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, layout="constrained")
axs[0].barh(list(FAMILIES), [only[f]["cost"] for f in FAMILIES], color=[FAMC[f] for f in FAMILIES]); axs[0].axvline(full["cost"], c="k", lw=1); axs[0].axvline(BASE_COST, c="k", ls="--", lw=1); axs[0].set_title("only this family", fontsize=10); axs[0].invert_yaxis(); axs[0].set_xlabel("cost per 1,000 (solid line: all columns, dashed: dumb answer)")
axs[1].barh(list(FAMILIES), [drop[f]["cost"] for f in FAMILIES], color=[FAMC[f] for f in FAMILIES]); axs[1].axvline(full["cost"], c="k", lw=1); axs[1].set_title("everything except this family", fontsize=10); axs[1].set_xlabel("cost per 1,000")
rep.fig(fig, "family_ablation_cost", f"Cost per 1,000 with one family alone (left) and with one family removed (right). All columns: {full['cost']:.0f}. The family whose removal raises cost most is {worst_drop} ({ab.dropped[worst_drop]:.0f}); the best single family alone is {ab.only.idxmin()} ({ab.only.min():.0f}).", "4. Which columns carry it")
for f in FAMILIES: R[f"ablation cost, only {f}"] = float(ab.only[f]); R[f"ablation cost, without {f}"] = float(ab.dropped[f])
R["CV cost, all columns (fast model)"] = float(full["cost"])

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
x = np.arange(4); ax.bar(x - .2, ab.only_auc, .4, color=[FAMC[f] for f in FAMILIES], label="only this family"); ax.bar(x + .2, ab.dropped_auc, .4, color=[FAMC[f] for f in FAMILIES], alpha=.45, label="without this family")
ax.axhline(full["auc"], c="k", lw=1); ax.set_xticks(x, list(FAMILIES)); ax.set_ylim(.8, 1); ax.set_ylabel("AUC"); ax.legend(fontsize=8, ncol=2, loc="lower center", bbox_to_anchor=(.5, 1.01), frameon=False)
rep.fig(fig, "family_ablation_auc", f"The same ablations in AUC. All columns: {full['auc']:.4f}. Lowest 'only' family: {ab.only_auc.idxmin()} at {ab.only_auc.min():.4f}; lowest 'without' family: {ab.dropped_auc.idxmin()} at {ab.dropped_auc.min():.4f}.", "4. Which columns carry it")

# %% [markdown]
# **Deployment ladders.** A real filter might have to answer before the page loads (address only), or after a page download, or after outside lookups. Each step adds time and a new way to be fooled. I stack the families in that order.

# %%
ladder = {"address text": FAMILIES["URL text"] + FAMILIES["Host name"], "+ page content": FAMILIES["URL text"] + FAMILIES["Host name"] + FAMILIES["Page content"], "+ outside lookups": FEATS}
lad = {k: run(v) for k, v in ladder.items()}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), layout="constrained")
axs[0].bar(["address text", "+ page\ncontent", "+ outside\nlookups"], [v["cost"] for v in lad.values()], color=["#5c7c8a", "#c9a45c", PHI]); axs[0].axhline(BASE_COST, c="k", ls="--", lw=1); axs[0].set_ylabel("cost per 1,000")
for i, v in enumerate(lad.values()): axs[0].text(i, v["cost"], f"{v['cost']:.0f}", ha="center", va="bottom")
fp_ = [roc_curve(y, v["p"]) for v in lad.values()]
for (f_, t_, _), nm, c in zip(fp_, lad, ["#5c7c8a", "#c9a45c", PHI]): axs[1].plot(f_, t_, color=c, label=nm)
axs[1].set_xlabel("FPR"); axs[1].set_ylabel("TPR"); axs[1].legend(fontsize=8)
rep.fig(fig, "deployment_ladder", f"Cost as information is added: address only {lad['address text']['cost']:.0f}, plus page content {lad['+ page content']['cost']:.0f}, plus outside lookups {lad['+ outside lookups']['cost']:.0f} per 1,000 (dashed: cheapest dumb answer {BASE_COST:.0f}).", "4. Which columns carry it")
verdict("the address text alone still beats the dumb answers by a wide margin", lad["address text"]["cost"] < .6 * BASE_COST, f"address-only cost {lad['address text']['cost']:.0f} against the dumb answer {BASE_COST:.0f} ({100*(1-lad['address text']['cost']/BASE_COST):.0f}% cheaper).")
R["CV cost, address text only"] = float(lad["address text"]["cost"]); R["CV AUC, address text only"] = float(lad["address text"]["auc"])

# %%
no_sus = [c for c in FEATS if c not in ("google_index", "page_rank", "web_traffic", "statistical_report")]
rem = {"all columns": full, "without google_index, page_rank, web_traffic, statistical_report": run(no_sus), "without all 8 lookups": drop["Outside lookups"]}
fig, ax = plt.subplots(figsize=(8.5, 2.8))
ax.barh(list(rem), [v["cost"] for v in rem.values()], color=[LEG, "#c9a45c", PHI]); ax.invert_yaxis(); ax.set_xlabel("cost per 1,000")
for i, v in enumerate(rem.values()): ax.text(v["cost"], i, f" {v['cost']:.0f}  (AUC {v['auc']:.3f})", va="center", fontsize=8)
rep.fig(fig, "suspect_columns_removed", f"Removing the four suspect lookup columns from part 1 moves cost from {full['cost']:.0f} to {rem['without google_index, page_rank, web_traffic, statistical_report']['cost']:.0f}; removing all eight lookups gives {drop['Outside lookups']['cost']:.0f}.", "4. Which columns carry it")

# %% [markdown]
# ## 7. Tuning, kept small
# A small grid on the 3 grouped folds: tree size (leaves) against learning speed. Tree count is picked by early reading of the grid, with no search beyond this.

# %%
grid_l, grid_r = [4, 8, 16, 31], [0.03, 0.1]
tn_ = {}
t0 = time.time()
for nl in grid_l:
    for lr in grid_r:
        n_est = 300 if lr < .05 else 120
        tn_[(nl, lr)] = cv_eval(lgbm(NJOBS, num_leaves=nl, learning_rate=lr, n_estimators=n_est), X, y, fl)
print(f"grid {time.time()-t0:.1f}s")
hm = pd.DataFrame({lr: {nl: tn_[(nl, lr)]["cost"] for nl in grid_l} for lr in grid_r}); hm_a = pd.DataFrame({lr: {nl: tn_[(nl, lr)]["auc"] for nl in grid_l} for lr in grid_r})
bk = min(tn_, key=lambda k: tn_[k]["cost"]); worst = max(v["cost"] for v in tn_.values()); bestc = tn_[bk]["cost"]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
sns.heatmap(hm, annot=True, fmt=".0f", cmap="Blues_r", ax=axs[0], cbar=False); axs[0].set_title("cost per 1,000", fontsize=10); axs[0].set_xlabel("learning rate"); axs[0].set_ylabel("leaves per tree")
sns.heatmap(hm_a, annot=True, fmt=".4f", cmap="Blues", ax=axs[1], cbar=False); axs[1].set_title("AUC", fontsize=10); axs[1].set_xlabel("learning rate"); axs[1].set_ylabel("")
rep.fig(fig, "tuning_grid", f"Eight settings. Best by cost: {bk[0]} leaves, learning rate {bk[1]} at {bestc:.0f} per 1,000; the worst setting costs {worst:.0f}. The spread of {worst-bestc:.0f} is {'small' if (worst-bestc) < 0.1*bestc else 'sizeable'} next to the {BASE_COST-bestc:.0f} saved against the dumb answer.", "5. Tuning and size")
R["tuned leaves"] = int(bk[0]); R["tuned learning rate"] = float(bk[1]); R["tuned trees"] = 300 if bk[1] < .05 else 120
pt = tn_[bk]["p"]                                   # out-of-fold scores of the tuned model: the exam threshold is read from these
R["final threshold, tuned model (miss costs 10x)"] = float(tn_[bk]["t"]); R["CV cost, tuned LightGBM"] = float(tn_[bk]["cost"]); R["CV AUC, tuned LightGBM"] = float(tn_[bk]["auc"])
R["final threshold, tuned model, 1% phishing share"] = float(best_threshold(y, pt, c_fn=C_FN, prev=0.01)[0])
R["address-only threshold (miss costs 10x)"] = float(lad["address text"]["t"])

# %%
sizes = [0.1, 0.25, 0.5, 1.0]; lc = []
rng = np.random.RandomState(SEED)
for fr in sizes:
    cs, as_ = [], []
    for a, b in fl:
        doms = dev.domain.iloc[a].unique(); keep = rng.choice(doms, max(2, int(fr * len(doms))), replace=False); aa = a[dev.domain.iloc[a].isin(keep)]
        m = clone(FAST).fit(X.iloc[aa], y.iloc[aa]); pb = m.predict_proba(X.iloc[b])[:, 1]
        cs.append(min(cost_per_1000(y.iloc[b], pb, t) for t in np.linspace(0, 1, 51))); as_.append(roc_auc_score(y.iloc[b], pb))
    lc.append((fr, np.mean(cs), np.std(cs), np.mean(as_)))
lc = pd.DataFrame(lc, columns=["frac", "cost", "std", "auc"])
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.errorbar(lc.frac * 100, lc.cost, yerr=lc["std"], marker="o", color=PHI); ax.set_xlabel("share of training domains used (%)"); ax.set_ylabel("cost per 1,000 on the held-out fold")
rep.fig(fig, "learning_curve", f"With {lc.frac.iloc[0]:.0%} of the training domains the cost is {lc.cost.iloc[0]:.0f}; with all of them {lc.cost.iloc[-1]:.0f}. The last step (from {lc.frac.iloc[-2]:.0%} to {lc.frac.iloc[-1]:.0%}) changes it by {lc.cost.iloc[-2]-lc.cost.iloc[-1]:.0f}. Each fold picks its own best threshold here, so these costs sit slightly below the pooled figures.", "5. Tuning and size")

# %% [markdown]
# ## 8. A very small model against a boosted one
# **Guess 7:** a model that uses 8 columns or fewer gets within 20% of the boosted model's cost. If so, the small one is easier to read, audit and ship. I pick the columns inside each training fold (ranked by a boosted model's gain), so the fold's held-out part never decides which columns are used.

# %%
ks = [2, 3, 5, 8, 12, 20, 40]
imp = []
for a, b in fl:
    m = lgbm(NJOBS, n_estimators=100, learning_rate=0.1, importance_type="gain").fit(X.iloc[a], y.iloc[a]); imp.append(pd.Series(m.feature_importances_, index=FEATS).sort_values(ascending=False))
def small_logit(): return make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(signed_log), StandardScaler(), LogisticRegression(max_iter=500, C=0.3))
def small_tree(): return DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=SEED)
out = {"Logistic, top-k columns": [], "Depth-3 tree, top-k columns": [], "LightGBM, top-k columns": []}
for k in ks:
    for nm, mk in (("Logistic, top-k columns", small_logit), ("Depth-3 tree, top-k columns", small_tree), ("LightGBM, top-k columns", lambda: clone(FAST))):
        pp = np.zeros(len(y))
        for (a, b), im in zip(fl, imp):
            cols = list(im.index[:k]); pp[b] = mk().fit(X.iloc[a][cols], y.iloc[a]).predict_proba(X.iloc[b][cols])[:, 1]
        t_, c_ = best_threshold(y, pp); out[nm].append((k, c_, roc_auc_score(y, pp)))
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for nm, c in zip(out, ["#c9a45c", "#7fa6a0", PHI]):
    o = np.array(out[nm]); axs[0].plot(o[:, 0], o[:, 1], marker="o", color=c, label=nm); axs[1].plot(o[:, 0], o[:, 2], marker="o", color=c)
axs[0].axhline(res["LightGBM"]["cost"], c="k", lw=1, ls="--"); axs[0].text(ks[0], res["LightGBM"]["cost"], "all 87 columns", ha="left", va="bottom", fontsize=8)
for ax_, lab in zip(axs, ["cost per 1,000", "AUC"]): ax_.set_xscale("log"); ax_.set_xticks(ks, ks); ax_.minorticks_off(); ax_.set_xlabel("number of columns used"); ax_.set_ylabel(lab)
axs[0].legend(fontsize=8)
sm = np.array(out["Logistic, top-k columns"]); c8 = [r_[1] for r_ in out["Logistic, top-k columns"] if r_[0] == 8][0]; t8 = [r_[1] for r_ in out["Depth-3 tree, top-k columns"] if r_[0] == 8][0]; g8 = [r_[1] for r_ in out["LightGBM, top-k columns"] if r_[0] == 8][0]
rep.fig(fig, "small_model_curve", f"Cost against the number of columns. With 8 columns the logistic model costs {c8:.0f}, the depth-3 tree {t8:.0f} and LightGBM {g8:.0f} per 1,000; with all 87 columns LightGBM costs {res['LightGBM']['cost']:.0f}.", "5. Tuning and size")
verdict("8 columns get within 20% of the boosted cost", min(c8, g8) <= 1.2 * res["LightGBM"]["cost"], f"best 8-column cost {min(c8, g8):.0f} against {res['LightGBM']['cost']:.0f} for 87 columns ({100*(min(c8, g8)/res['LightGBM']['cost']-1):+.0f}%); logistic with 8 columns: {c8:.0f}.")
R["cost, logistic with 8 columns"] = float(c8); R["cost, LightGBM with 8 columns"] = float(g8)

# %%
im_all = pd.concat(imp, axis=1).rank(ascending=False).mean(axis=1).sort_values()
tiny_cols = list(im_all.index[:8]); R["tiny model columns"] = ", ".join(tiny_cols)
tiny = make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(signed_log), StandardScaler(), LogisticRegression(max_iter=500, C=0.3)).fit(X[tiny_cols], y)
coef = pd.Series(tiny[-1].coef_[0], index=tiny_cols).sort_values()
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.barh(coef.index, coef.values, color=[PHI if v > 0 else LEG for v in coef.values]); ax.axvline(0, c="k", lw=1); ax.set_xlabel("weight in the 8-column logistic model (positive = pushes toward phishing)")
rep.fig(fig, "tiny_model_weights", f"The 8 columns chosen by average gain rank are {', '.join(tiny_cols)}. The largest weight is {coef.abs().idxmax()} ({coef[coef.abs().idxmax()]:+.2f} per standard deviation on a log scale).", "5. Tuning and size")

# %%
t3 = DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=SEED).fit(X[tiny_cols], y)
fig, ax = plt.subplots(figsize=(12, 5))
plot_tree(t3, feature_names=tiny_cols, class_names=["safe", "phishing"], filled=True, impurity=False, proportion=False, ax=ax, fontsize=8, rounded=True)
rep.fig(fig, "tiny_tree", f"A depth-3 decision tree on the same 8 columns, small enough to read. It splits first on {tiny_cols[int(t3.tree_.feature[0])]} at {t3.tree_.threshold[0]:.2f}. In-sample accuracy {t3.score(X[tiny_cols], y):.3f}.", "5. Tuning and size")

# %%
mods = {"Depth-3 tree (8 columns)": (DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=SEED), tiny_cols), "Logistic (8 columns)": (small_logit(), tiny_cols),
        "Logistic (87 columns)": (Z["Logistic regression"], FEATS), "Random forest": (Z["Random forest"], FEATS), "Hist gradient boosting": (Z["Hist gradient boosting"], FEATS), "LightGBM": (lgbm(NJOBS, num_leaves=int(bk[0]), learning_rate=bk[1], n_estimators=R["tuned trees"]), FEATS)}
sp = []
for nm, (m, cols) in mods.items():
    m = clone(m).fit(X[cols], y); s_, kb = latency(m, X[cols]); c_ = {"Depth-3 tree (8 columns)": t8, "Logistic (8 columns)": c8}.get(nm, res.get(nm.replace("Logistic (87 columns)", "Logistic regression"), {}).get("cost", np.nan))
    sp.append({"model": nm, "ms per 1,000 pages": 1000 * s_, "size KB": kb, "columns needed": len(cols), "cost": c_})
sp = pd.DataFrame(sp).set_index("model")
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, c, lab in zip(axs, ["ms per 1,000 pages", "size KB", "cost"], ["scoring time per 1,000 pages (ms, this machine)", "model size when saved (KB)", "cost per 1,000 pages (grouped CV, 8-column rows use top-k)"]):
    ax.barh(sp.index, sp[c], color=[PHI if "LightGBM" in i else LEG for i in sp.index]); ax.set_xlabel(lab, fontsize=8); ax.invert_yaxis()
    if c != "ms per 1,000 pages": ax.set_yticklabels([])
    if c != "cost": ax.set_xscale("log")
rep.fig(fig, "latency_size_cost", f"Speed, size and cost side by side. Scoring 1,000 pages takes {sp['ms per 1,000 pages'].min():.1f} ms for the fastest model ({sp['ms per 1,000 pages'].idxmin()}) and {sp['ms per 1,000 pages'].max():.0f} ms for the slowest ({sp['ms per 1,000 pages'].idxmax()}); sizes run from {sp['size KB'].min():.0f} KB to {sp['size KB'].max():.0f} KB. Times depend on the machine and are for comparison only.", "5. Tuning and size")
R["scoring ms per 1,000, LightGBM"] = float(sp.loc["LightGBM", "ms per 1,000 pages"]); R["scoring ms per 1,000, depth-3 tree"] = float(sp.loc["Depth-3 tree (8 columns)", "ms per 1,000 pages"]); R["size KB, LightGBM"] = float(sp.loc["LightGBM", "size KB"])
sp.round(2)

# %% [markdown]
# ## 9. Is the model's probability trustworthy before the exam?

# %%
fr, mp = calibration_curve(y, p, n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.plot(mp, fr, marker="o", color=PHI); ax.set_xlabel("predicted probability"); ax.set_ylabel("share that is phishing")
ece = float(np.mean(np.abs(fr - mp)))
rep.fig(fig, "calibration_dev", f"On practice folds the average gap between predicted and observed phishing share is {ece:.3f} across ten equal-size bins. The threshold depends on the scores being comparable across folds, so this check matters.", "5. Tuning and size")
R["calibration gap on practice folds"] = ece

# %%
seeds = range(5) if not SMOKE else range(3)
sd = []
for s in seeds:
    pe = np.zeros(len(y))
    for a, b in fl: pe[b] = clone(FAST).set_params(random_state=s).fit(X.iloc[a], y.iloc[a]).predict_proba(X.iloc[b])[:, 1]
    sd.append((roc_auc_score(y, pe), best_threshold(y, pe)[1], best_threshold(y, pe)[0]))
sd = pd.DataFrame(sd, columns=["auc", "cost", "thr"])
fig, axs = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained")
axs[0].scatter(range(len(sd)), sd.cost, color=PHI); axs[0].set_xlabel("random seed"); axs[0].set_ylabel("cost per 1,000"); axs[1].scatter(range(len(sd)), sd.thr, color=LEG); axs[1].set_xlabel("random seed"); axs[1].set_ylabel("best threshold")
rep.fig(fig, "seed_variation", f"Five seeds, same folds: cost ranges from {sd.cost.min():.0f} to {sd.cost.max():.0f} and the best threshold from {sd.thr.min():.2f} to {sd.thr.max():.2f}. This is the part of the spread that comes from the training randomness alone.", "5. Tuning and size")
R["seed spread of cost"] = float(sd.cost.max() - sd.cost.min())

# %% [markdown]
# ## What this part decided for the exam
# * **Model:** LightGBM with the tuned settings stored in the results table; the 8-column logistic model and depth-3 tree ride along as the small, readable comparison.
# * **Threshold:** chosen here, from practice folds only, from the tuned model's out-of-fold scores at a miss cost of 10 (`final threshold, tuned model (miss costs 10x)`). The exam will use that number without change.
# * **Splits:** grouped by registered domain everywhere.
# * The exam also gets the address-only model, because it is the one that can answer before a page loads.
rep.result("nb02 figures cumulative", rep.count())
