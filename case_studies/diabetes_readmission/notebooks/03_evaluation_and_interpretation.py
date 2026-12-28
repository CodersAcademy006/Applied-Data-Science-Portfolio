# %% [markdown]
# # Diabetes readmissions, part 3: the exam, calibration, fairness checks, and what the model learned
#
# Part 2 picked the model using only the practice patients. Now the locked 20% of patients is opened **once**. After that:
# 1. Is the exam score close to the practice score? (If not, I over-tuned.)
# 2. When the model says "20% risk", do about 20 in 100 such patients return? (**Calibration**.)
# 3. Does it work equally well for different ages, races and genders? (**Subgroup checks**.)
# 4. Where does it go wrong, and what does it rely on? (**Permutation importance, SHAP, partial dependence**.)
#
# **Why this order:** the exam number is only honest if nothing was tuned on those rows. Then I check whether the numbers can be trusted for all kinds of patients, and last I look inside the model to see if it learned sensible rules.
#
# Plain-word glossary for this part: **bootstrap range** = I redo the score on 200 random re-draws of the test patients, and the middle 95% of those scores is the range (a way to see how much the score could move by luck). **Permutation importance** = shuffle one column and see how much the score drops; a big drop means the model leans on that column. **SHAP** = for each patient, how many log-odds points each column pushed the risk up or down compared with the average patient. **Partial dependence** = how the average predicted risk changes as one column is moved across its range with everything else left alone.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, shap
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_curve, roc_auc_score, average_precision_score, brier_score_loss
from reportkit import Report, stage
from nbutil import SMOKE, paths, load, say, verdict, wilson
from features import make_X, GROUPS
from models import lgbm, onehot_lr, cv_oof, scores, split, recall_at_precision, recall_at_topk, PREC, TOPK, SEED
PROJ, OUT = paths(HERE)
rep = Report(OUT); cfg = rep.res
K, B = (3, 100) if SMOKE else (5, 200)
raw, df, log, f = load(PROJ)
X = make_X(f); y = f.y; tr, te = split(f)
Xtr, ytr, gtr = X.iloc[tr].reset_index(drop=True), y.iloc[tr].reset_index(drop=True), f.patient_nbr.iloc[tr].reset_index(drop=True)
Xte, yte, gte, fte = X.iloc[te].reset_index(drop=True), y.iloc[te].reset_index(drop=True), f.patient_nbr.iloc[te].reset_index(drop=True), f.iloc[te].reset_index(drop=True)
assert not (set(gtr) & set(gte))
nl, nt, w, thr = int(cfg["tuned LightGBM: leaves"]), int(cfg["tuned LightGBM: trees"]), float(cfg["class weight used"]), float(cfg["flag threshold (precision 0.20 on practice predictions)"])
base_tr, base_te = ytr.mean(), yte.mean()
C1, C2, RED = "#5c7c8a", "#9db4c0", "#c0504d"
print("smoke run" if SMOKE else "full run", "| settings from part 2: leaves", nl, "trees", nt, "weight", w, "threshold", round(thr, 4))

# %% [markdown]
# ## 1. The final exam (opened once)
# **Why one shot:** if I looked at the score, changed something and looked again, the test set would turn into another practice set. So: fit on the practice patients with the settings stored in part 2, predict the test patients, write the numbers down.

# %%
final = lgbm(num_leaves=nl, n_estimators=nt, scale_pos_weight=w)
with stage("final fit", 600): final.fit(Xtr, ytr)
pte = final.predict_proba(Xte)[:, 1]; ex = scores(yte, pte)
pd.Series(ex, name="final exam").round(4).to_frame()

# %%
idx = pd.Series(np.arange(len(yte))).groupby(gte.values).apply(np.array).tolist(); yv = yte.values
def boot(fn, p, n=B, seed=0, ids=None):
    """Patient-level bootstrap: re-draw whole patients with replacement, return the 2.5%, 97.5% points of fn."""
    ids = idx if ids is None else ids; rng = np.random.RandomState(seed); out = []
    for _ in range(n):
        ii = np.concatenate([ids[i] for i in rng.randint(0, len(ids), len(ids))]); out.append(fn(yv[ii], p[ii]))
    return np.nanpercentile(out, [2.5, 97.5])
ci = {k: boot(fn, pte) for k, fn in [("pr_auc", average_precision_score), ("roc_auc", roc_auc_score), ("recall_at_prec20", recall_at_precision), ("recall_top10", recall_at_topk)]}
cvv = {"pr_auc": cfg["CV PR-AUC, tuned LightGBM"], "recall_at_prec20": cfg["CV recall at precision 0.20, tuned"]}
for k in ("pr_auc", "roc_auc", "recall_at_prec20", "recall_top10"): rep.result(f"EXAM {k}", ex[k]); rep.result(f"EXAM {k} 95% low", float(ci[k][0])); rep.result(f"EXAM {k} 95% high", float(ci[k][1]))
rep.result("EXAM brier", ex["brier"])
lab = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "recall_at_prec20": "recall at\nprecision 0.20", "recall_top10": "recall in\nriskiest 10%"}
fig, ax = plt.subplots(1, 4, figsize=(13, 3.6))
for a, k in zip(ax, lab):
    lo, hi = ci[k]; a.bar(["exam"], [ex[k]], yerr=[[ex[k] - lo], [hi - ex[k]]], color=RED, capsize=4, width=.5)
    if k in cvv: a.bar(["practice\n(CV)"], [cvv[k]], color=C1, width=.5)
    a.set_title(lab[k], fontsize=10); a.text(0, hi, f"{ex[k]:.3f}", ha="center", va="bottom", fontsize=9)
rep.fig(fig, "exam_scores", f"On {len(yte):,} stays of {gte.nunique():,} patients the model never saw: PR-AUC {ex['pr_auc']:.3f} (95% range {ci['pr_auc'][0]:.3f} to {ci['pr_auc'][1]:.3f}) against the base rate {base_te:.3f}; ROC-AUC {ex['roc_auc']:.3f}; recall in the riskiest 10% is {ex['recall_top10']:.3f}. Practice PR-AUC was {cvv['pr_auc']:.3f}.", "6. Final exam")
verdict("the exam PR-AUC is close to the practice (cross-validation) estimate.", abs(ex["pr_auc"] - cvv["pr_auc"]) < max(cfg["CV PR-AUC sd, tuned LightGBM"], (ci["pr_auc"][1] - ci["pr_auc"][0]) / 2), f"Exam {ex['pr_auc']:.4f} vs practice {cvv['pr_auc']:.4f} (difference {ex['pr_auc']-cvv['pr_auc']:+.4f}).")

# %% [markdown]
# **Reading it.** A model with no skill would score a PR-AUC near the base rate. The exam score is the one to quote, with its range. For this problem the score is modest, and the reason is in part 1: the clues are weak.

# %% [markdown]
# ## 2. The model against simpler ones, on the same exam
# **Why:** a number alone says little. The comparison with a logistic regression and with the one-line rule from part 1 tells me whether the extra machinery earns its keep. These two were chosen before the exam was opened.

# %%
lrm = onehot_lr().fit(Xtr, ytr); plr = lrm.predict_proba(Xte)[:, 1]; prule = (fte.number_inpatient.values >= 1).astype(float)
cmp = {"One-line rule\n(earlier inpatient)": prule, "Logistic\nregression": plr, "LightGBM\n(final)": pte}
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6)); res3 = {}
for a, (k, fn) in zip(ax, [("PR-AUC", average_precision_score), ("recall at precision 0.20", recall_at_precision), ("recall in riskiest 10%", recall_at_topk)]):
    v = [fn(yv, p) for p in cmp.values()]; res3[k] = v; a.bar(list(cmp), v, color=[C2, C1, RED]); a.set_title(k, fontsize=10); plt.setp(a.get_xticklabels(), fontsize=8)
    for i, x in enumerate(v): a.text(i, x, f"{x:.3f}", ha="center", va="bottom", fontsize=9)
rep.fig(fig, "exam_vs_baselines", f"On the exam, PR-AUC is {res3['PR-AUC'][0]:.3f} for the one-line rule, {res3['PR-AUC'][1]:.3f} for logistic regression and {res3['PR-AUC'][2]:.3f} for LightGBM. Recall in the riskiest 10%: {res3['recall in riskiest 10%'][0]:.3f}, {res3['recall in riskiest 10%'][1]:.3f}, {res3['recall in riskiest 10%'][2]:.3f}. (The rule has only two distinct scores, so it has no 10% cut and its recall there is whatever the ties give.)", "6. Final exam")
rep.result("EXAM PR-AUC, logistic", res3["PR-AUC"][1]); rep.result("EXAM PR-AUC, one-line rule", res3["PR-AUC"][0])
verdict("LightGBM beats logistic regression on the exam by more than the bootstrap noise.", res3["PR-AUC"][2] - res3["PR-AUC"][1] > (ci["pr_auc"][1] - ci["pr_auc"][0]) / 2, f"Gap {res3['PR-AUC'][2]-res3['PR-AUC'][1]:+.4f} against a half-range of {(ci['pr_auc'][1]-ci['pr_auc'][0])/2:.4f}.")

# %%
p_, r_, _ = precision_recall_curve(yv, pte); pl_, rl_, _ = precision_recall_curve(yv, plr)
fl = pte >= thr; prec_t, rec_t, share_t = yv[fl].mean() if fl.any() else np.nan, yv[fl].sum() / yv.sum(), fl.mean(); rule_prec, rule_rec = yv[prule == 1].mean(), yv[prule == 1].sum() / yv.sum()
fig, ax = plt.subplots(figsize=(7, 5)); ax.plot(r_, p_, c=RED, label=f"LightGBM (PR-AUC {ex['pr_auc']:.3f})"); ax.plot(rl_, pl_, c=C1, label=f"logistic (PR-AUC {res3['PR-AUC'][1]:.3f})")
ax.axhline(base_te, c="k", ls="--", lw=1, label=f"base rate {base_te:.3f}"); ax.scatter([rec_t], [prec_t], c="k", zorder=5, label=f"threshold from part 2: precision {prec_t:.2f}, recall {rec_t:.2f}"); ax.scatter([rule_rec], [rule_prec], marker="s", c=C2, edgecolor="k", zorder=5, label="one-line rule")
ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_ylim(0, .7); ax.legend(fontsize=8)
rep.fig(fig, "exam_pr_curve", f"The precision-recall curve on the exam. At the threshold fixed on practice data ({thr:.3f}) the exam precision is {prec_t:.3f} (target {PREC:.2f}) and recall {rec_t:.3f}, flagging {100*share_t:.1f}% of discharges. The one-line rule sits at precision {rule_prec:.3f}, recall {rule_rec:.3f}.", "6. Final exam")
rep.result("EXAM precision at fixed threshold", float(prec_t)); rep.result("EXAM recall at fixed threshold", float(rec_t)); rep.result("EXAM flagged share at fixed threshold (%)", 100 * share_t)

# %%
o = np.argsort(-pte); cum = np.cumsum(yv[o]) / yv.sum(); fr = np.arange(1, len(yv) + 1) / len(yv); orr = np.argsort(-prule, kind="stable"); cumr = np.cumsum(yv[orr]) / yv.sum()
k10 = int(.1 * len(yv))
fig, ax = plt.subplots(figsize=(6.5, 5)); ax.plot(fr, cum, c=RED, label="LightGBM"); ax.plot(fr, cumr, c=C2, label="one-line rule"); ax.plot([0, 1], [0, 1], "k--", lw=1, label="random order"); ax.axvline(.1, c="gray", ls=":")
ax.set_xlabel("share of discharges flagged, riskiest first"); ax.set_ylabel("share of all returners caught"); ax.legend(); ax.set_xlim(0, 1)
rep.fig(fig, "gain_curve", f"Flagging the riskiest 10% of discharges catches {cum[k10-1]:.1%} of all returners (random order: 10%, so a lift of {cum[k10-1]/.1:.2f}). Flagging 30% catches {cum[int(.3*len(yv))-1]:.1%}.", "6. Final exam")
rep.result("EXAM lift in riskiest 10%", float(cum[k10 - 1] / .1))

# %% [markdown]
# ## 3. Calibration: can the risk numbers be taken at face value?
# **Why:** a care team may read "30% risk" as a probability. A model can rank patients well and still give numbers that are too high or too low. I fit a correction (called **Platt scaling**: a small logistic regression on the model's score, two numbers) using only the practice predictions, then check on the exam. I also try **isotonic** (a staircase fit) for comparison.

# %%
with stage("oof for calibration", 1500): _, ooff = cv_oof(lgbm(num_leaves=nl, n_estimators=nt, scale_pos_weight=w), Xtr, ytr, gtr, k=K)
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
platt = LogisticRegression(C=1e6).fit(lg(ooff).reshape(-1, 1), ytr); iso = IsotonicRegression(out_of_bounds="clip").fit(ooff, ytr)
pp = platt.predict_proba(lg(pte).reshape(-1, 1))[:, 1]; pi = iso.predict(pte)
def ece(p, n=10):
    q = pd.qcut(pd.Series(p).rank(method="first"), n, labels=False); g = pd.DataFrame({"p": p, "y": yv, "q": q}).groupby("q").agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size")); return float((g.n * (g.p - g.y).abs()).sum() / g.n.sum()), g
cal = {"raw model": pte, "Platt": pp, "isotonic": pi}; E = {k: ece(v) for k, v in cal.items()}; br = {k: brier_score_loss(yv, v) for k, v in cal.items()}
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
g = E["raw model"][1]; ax[0].plot([0, g.p.max() * 1.1], [0, g.p.max() * 1.1], "k--", lw=1, label="perfect"); ax[0].plot(g.p, g.y, "o-", c=RED, label=f"raw (ECE {E['raw model'][0]:.3f})")
for k, c in [("Platt", C1), ("isotonic", C2)]: gg = E[k][1]; ax[0].plot(gg.p, gg.y, "o-", c=c, label=f"{k} (ECE {E[k][0]:.3f})")
ax[0].set_xlabel("mean predicted risk in the bin (10 equal-sized bins)"); ax[0].set_ylabel("share that really returned"); ax[0].legend(fontsize=8)
ax[1].hist(pte, bins=40, color=RED, alpha=.7, label="raw"); ax[1].hist(pp, bins=40, color=C1, alpha=.6, label="Platt"); ax[1].set_xlabel("predicted risk"); ax[1].set_ylabel("stays"); ax[1].legend(fontsize=8)
rep.fig(fig, "calibration", f"Raw model: average predicted risk {pte.mean():.3f} vs observed rate {base_te:.3f}. Calibration error (ECE, the average gap between predicted and observed per bin) is {E['raw model'][0]:.3f} raw, {E['Platt'][0]:.3f} after Platt and {E['isotonic'][0]:.3f} after isotonic. Brier: {br['raw model']:.4f}, {br['Platt']:.4f}, {br['isotonic']:.4f}.", "7. Calibration")
rep.result("EXAM ECE raw", E["raw model"][0]); rep.result("EXAM ECE Platt", E["Platt"][0]); rep.result("EXAM Brier Platt", br["Platt"])
verdict("the raw model is already well calibrated.", E["raw model"][0] < .02, f"ECE {E['raw model'][0]:.3f} raw, {E['Platt'][0]:.3f} with Platt scaling (class weight used: x{w:.1f}).")
say(f"**Note.** Platt scaling only rescales scores, so the ranking and the PR-AUC are unchanged: {average_precision_score(yv, pp):.4f} vs {ex['pr_auc']:.4f}. For group checks of 'predicted vs observed' below I use the Platt-scaled risk.")

# %%
fig, ax = plt.subplots(figsize=(7.5, 4)); bins = np.linspace(0, max(pte.max(), .6), 40)
ax.hist(pte[yv == 0], bins=bins, density=True, alpha=.6, color=C2, label=f"did not return (n={int((yv==0).sum()):,})"); ax.hist(pte[yv == 1], bins=bins, density=True, alpha=.6, color=RED, label=f"returned within 30 days (n={int(yv.sum()):,})"); ax.axvline(thr, ls=":", c="k"); ax.set_xlabel("predicted risk (raw)"); ax.set_ylabel("density"); ax.legend()
rep.fig(fig, "risk_distribution", f"Returners have a median predicted risk of {np.median(pte[yv==1]):.3f} and non-returners {np.median(pte[yv==0]):.3f}. The two curves overlap heavily, which is why PR-AUC and ROC-AUC are modest. Dotted line: the flag threshold.", "7. Calibration")

# %% [markdown]
# ## 4. Subgroup checks: age, race, gender
# **Why:** a model can look fine overall and work much worse for one group. For each group I show three things: (A) the observed return rate against the average predicted risk (does the model over- or under-predict for them?), (B) how well it ranks within the group (PR-AUC and ROC-AUC with bootstrap ranges) and (C) at the fixed flag threshold, what share of the group is flagged and what share of that group's returners are caught (recall). Groups with fewer than 100 test stays are left out of the charts and listed in the caption. These are descriptive checks and tell nothing about causes.

# %%
fte["age_grp"] = pd.cut(fte.age_mid, [0, 40, 50, 60, 70, 80, 100], labels=["under 40", "40-49", "50-59", "60-69", "70-79", "80+"], right=False).astype(str)
def subgroup(col, order=None, min_n=100):
    rows, skipped = [], []
    cats = order or sorted(fte[col].unique())
    for c in cats:
        m = (fte[col] == c).values
        if m.sum() < min_n or yv[m].sum() < 5: skipped.append(f"{c} (n={int(m.sum())})"); continue
        ids = pd.Series(np.arange(m.sum())).groupby(gte.values[m]).apply(np.array).tolist(); ym, pm, ppm = yv[m], pte[m], pp[m]; fl = pm >= thr
        # ids index the subset arrays, so bootstrap on subset copies
        def bt(fn, seed=1):
            rng = np.random.RandomState(seed); out = []
            for _ in range(B):
                ii = np.concatenate([ids[i] for i in rng.randint(0, len(ids), len(ids))]); out.append(fn(ym[ii], pm[ii]))
            return np.nanpercentile(out, [2.5, 97.5])
        pa, ra = bt(average_precision_score), bt(roc_auc_score); lo, hi = wilson(ym[fl].sum(), ym.sum()) if ym.sum() else (0, 0)
        rows.append(dict(group=c, n=int(m.sum()), returners=int(ym.sum()), obs=ym.mean(), pred=ppm.mean(), pr=average_precision_score(ym, pm), pr_lo=pa[0], pr_hi=pa[1], roc=roc_auc_score(ym, pm), roc_lo=ra[0], roc_hi=ra[1],
                         flagged=fl.mean(), recall=ym[fl].sum() / ym.sum(), rec_lo=float(lo), rec_hi=float(hi)))
    return pd.DataFrame(rows).set_index("group"), skipped
def sub_fig(t, title):
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.9)); x = np.arange(len(t)); w_ = .38
    ax[0].bar(x - w_ / 2, 100 * t.obs, w_, color=C1, label="observed"); ax[0].bar(x + w_ / 2, 100 * t.pred, w_, color=RED, label="predicted (Platt)"); ax[0].set_ylabel("return rate (%)"); ax[0].set_ylim(0, ax[0].get_ylim()[1] * 1.25); ax[0].legend(fontsize=7, ncol=2, loc="upper center"); ax[0].set_title("A. observed vs predicted", fontsize=10)
    ax[1].errorbar(x - .1, t.pr, yerr=[t.pr - t.pr_lo, t.pr_hi - t.pr], fmt="o", c=RED, capsize=3, label="PR-AUC"); ax[1].errorbar(x + .1, t.roc, yerr=[t.roc - t.roc_lo, t.roc_hi - t.roc], fmt="s", c=C1, capsize=3, label="ROC-AUC"); ax[1].axhline(.5, c="gray", ls=":"); ax[1].set_title("B. ranking quality (95% range)", fontsize=10); ax[1].legend(fontsize=8)
    ax[2].bar(x - w_ / 2, 100 * t.flagged, w_, color=C2, label="share of group flagged"); ax[2].bar(x + w_ / 2, 100 * t.recall, w_, yerr=[100 * (t.recall - t.rec_lo), 100 * (t.rec_hi - t.recall)], color=RED, capsize=3, label="recall (returners caught)"); ax[2].set_ylabel("%"); ax[2].set_ylim(0, 135 * max(t.rec_hi.max(), t.flagged.max())); ax[2].legend(fontsize=8, loc="upper left"); ax[2].set_title("C. at the fixed threshold", fontsize=10)
    for a in ax: a.set_xticks(x); a.set_xticklabels([f"{i}\n(n={n:,})" for i, n in zip(t.index, t.n)], fontsize=8, rotation=35, ha="right")  # long group names (race) overlapped when flat
    return fig
ta, sa = subgroup("age_grp", ["under 40", "40-49", "50-59", "60-69", "70-79", "80+"]); ta.round(3)

# %%
rep.fig(sub_fig(ta, "age"), "subgroup_age", f"By age group, observed return rate runs from {100*ta.obs.min():.1f}% to {100*ta.obs.max():.1f}% and the mean predicted rate from {100*ta.pred.min():.1f}% to {100*ta.pred.max():.1f}%. PR-AUC runs from {ta.pr.min():.3f} ({ta.pr.idxmin()}) to {ta.pr.max():.3f} ({ta.pr.idxmax()}); recall at the threshold from {ta.recall.min():.2f} ({ta.recall.idxmin()}) to {ta.recall.max():.2f} ({ta.recall.idxmax()}). Left out: {', '.join(sa) or 'none'}.", "8. Subgroups")
rep.result("age groups: recall gap at threshold (max-min)", float(ta.recall.max() - ta.recall.min()))

# %%
tr_, sr_ = subgroup("race"); tr_ = tr_.sort_values("n", ascending=False)
rep.fig(sub_fig(tr_, "race"), "subgroup_race", f"By race (as recorded), observed rates run from {100*tr_.obs.min():.1f}% ({tr_.obs.idxmin()}) to {100*tr_.obs.max():.1f}% ({tr_.obs.idxmax()}). PR-AUC runs from {tr_.pr.min():.3f} ({tr_.pr.idxmin()}) to {tr_.pr.max():.3f} ({tr_.pr.idxmax()}); recall at the threshold from {tr_.recall.min():.2f} to {tr_.recall.max():.2f}. Smaller groups have wide ranges. Left out: {', '.join(sr_) or 'none'}.", "8. Subgroups")
rep.result("race groups: recall gap at threshold (max-min)", float(tr_.recall.max() - tr_.recall.min()))

# %%
tg, sg = subgroup("gender")
rep.fig(sub_fig(tg, "gender"), "subgroup_gender", f"Gender: observed {', '.join(f'{i} {100*r:.1f}%' for i, r in tg.obs.items())}; predicted {', '.join(f'{i} {100*r:.1f}%' for i, r in tg.pred.items())}. PR-AUC {', '.join(f'{i} {r:.3f}' for i, r in tg.pr.items())}; recall at threshold {', '.join(f'{i} {r:.2f}' for i, r in tg.recall.items())}.", "8. Subgroups")
gap = tg.recall.max() - tg.recall.min(); wide = max(tg.rec_hi.max() - tg.rec_lo.min(), 0)
verdict("the model catches returners about equally often for men and women.", gap < .05, f"Recall at the threshold differs by {gap:.3f}; the 95% ranges are {', '.join(f'{i} {l:.2f} to {h:.2f}' for i, l, h in zip(tg.index, tg.rec_lo, tg.rec_hi))}.")

# %%
al = pd.concat([ta.assign(kind="age"), tr_.assign(kind="race"), tg.assign(kind="gender")]).reset_index().assign(lab=lambda d: d.kind + ": " + d.group.astype(str))
fig, ax = plt.subplots(figsize=(8, 6.5)); sc = ax.scatter(100 * al.flagged, 100 * al.recall, s=np.clip(al.n / 15, 20, 500), c=al.kind.map({"age": C1, "race": RED, "gender": "#7a9e5b"}), alpha=.75, edgecolor="k")
# most groups sit in one tight cluster, so only the groups furthest from the middle (plus the highest and lowest flag share) get a name; the colours say the kind
far = (((al.flagged - al.flagged.median()) / al.flagged.std()) ** 2 + ((al.recall - al.recall.median()) / al.recall.std()) ** 2).nlargest(7).index.union([al.flagged.idxmax(), al.flagged.idxmin()])
for j_, (k_, r) in enumerate(al.loc[far].sort_values("recall", ascending=False).iterrows()): ax.annotate(r.lab, (100 * r.flagged, 100 * r.recall), fontsize=8, xytext=(3, 96 - 5.5 * j_), textcoords="data", va="center", arrowprops=dict(arrowstyle="-", lw=.5, color="#888"))  # names in a column in the empty top-left corner, highest recall first so the thin lines do not cross, joined to their bubble by a thin line
for kd, cl in {"age": C1, "race": RED, "gender": "#7a9e5b"}.items(): ax.scatter([], [], c=cl, label=kd, edgecolor="k", alpha=.75)
ax.legend(loc="lower right", fontsize=8, title="kind of group")
ax.plot([0, 100], [0, 100], "k--", lw=1); ax.set_xlabel("share of the group flagged (%)"); ax.set_ylabel("share of the group's returners caught (%)")
rep.fig(fig, "subgroup_flag_vs_recall", f"Every group (bubble size is its test size) with the share flagged against the share of its returners caught. The dashed line is a random flag list. Overall {100*share_t:.1f}% are flagged and {100*rec_t:.1f}% of returners are caught. The highest flag share is {al.loc[al.flagged.idxmax(),'lab']} at {100*al.flagged.max():.1f}%, the lowest {al.loc[al.flagged.idxmin(),'lab']} at {100*al.flagged.min():.1f}%.", "8. Subgroups")

# %% [markdown]
# ## 5. Where does it go wrong?

# %%
d = fte.assign(p=pte, flag=pte >= thr, y=yv); d["prior"] = d.number_inpatient.clip(upper=3).map({0: "0", 1: "1", 2: "2", 3: "3+"})
def rec_by(col):
    t = d[d.y == 1].groupby(col).flag.agg(["size", "sum"]).rename(columns={"size": "n", "sum": "k"}); t = t[t.n >= 20]; t["rate"] = t.k / t.n; t["lo"], t["hi"] = wilson(t.k, t.n); return t
t1, t2 = rec_by("prior"), rec_by("disp_group")
fig, ax = plt.subplots(1, 2, figsize=(13, 3.9), sharey=True)
for a, t, x in zip(ax, [t1, t2], ["inpatient stays last year", "discharged to"]):
    a.bar([str(i) for i in t.index], 100 * t.rate, yerr=[100 * (t.rate - t.lo), 100 * (t.hi - t.rate)], color=C1, capsize=3); a.set_xlabel(x); a.axhline(100 * rec_t, c="k", ls="--", lw=1); plt.setp(a.get_xticklabels(), rotation=12, ha="right", fontsize=8)
    for i, (v, n) in enumerate(zip(100 * t.rate, t.n)): a.text(i, 100 * t.hi.iloc[i], f"n={n}", ha="center", va="bottom", fontsize=8)
ax[0].set_ylabel("recall at the threshold (%)")
rep.fig(fig, "missed_returners", f"Share of returners the model flags, split by two clues. With no inpatient stay last year it catches {100*t1.rate['0']:.1f}% of returners, with 3 or more {100*t1.rate.iloc[-1]:.1f}%. Overall it catches {100*rec_t:.1f}% (dashed). {'Returners without an earlier inpatient stay are the hardest to catch, since the model has little to go on.' if t1.rate['0'] < rec_t else 'Returners without an earlier inpatient stay are caught at least as often as average.'}", "9. Errors")
miss = d[(d.y == 1) & ~d.flag]; say(f"Of {int(d.y.sum())} returners in the exam, the model misses {len(miss)} ({100*len(miss)/d.y.sum():.0f}%) at the fixed threshold. {100*(miss.number_inpatient==0).mean():.0f}% of the missed ones had no inpatient stay in the previous year, against {100*(d[(d.y==1)&d.flag].number_inpatient==0).mean():.0f}% of the caught ones.")

# %%
top = d[d.p >= d.p.quantile(.95)]; num = ["age_mid", "time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient", "number_emergency", "number_inpatient", "number_diagnoses", "n_drugs_on", "n_drugs_changed"]
a_, b_ = top[top.y == 1], top[top.y == 0]; smd = ((a_[num].mean() - b_[num].mean()) / top[num].std()).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.4)); ax.barh(smd.index, smd.values, color=[RED if v > 0 else C1 for v in smd.values]); ax.axvline(0, c="k", lw=1); ax.set_xlabel("difference in means between true hits and false alarms, in standard deviations")
rep.fig(fig, "hits_vs_false_alarms", f"Among the {len(top):,} stays in the top 5% of predicted risk, {len(a_)} really returned (true hits) and {len(b_)} did not (false alarms). The largest difference between them is {smd.abs().idxmax()} ({smd[smd.abs().idxmax()]:+.2f} sd) and every difference is below {smd.abs().max()+.01:.2f} sd, {'so the two groups look alike on these columns.' if smd.abs().max() < .5 else 'so the columns do separate the two groups somewhat.'}", "9. Errors")
say("The 8 highest-risk stays that did not return:"); display_cols = ["age", "number_inpatient", "number_emergency", "time_in_hospital", "disp_group", "dx1_group", "p"]
d[d.y == 0].nlargest(8, "p")[display_cols].round(3)

# %% [markdown]
# ## 6. What did the model learn?

# %% [markdown]
# ### 6.1 Permutation importance
# **How:** take the exam table, shuffle one column (breaking its link to the answer), and measure how much the PR-AUC drops. Repeat 5 times. **Why exam data:** importance measured on rows the model has seen mostly shows what it memorised.

# %%
rs = np.random.RandomState(SEED); base_pr = average_precision_score(yv, pte); imp = {}
with stage("permutation", 1500):
    for c in Xte.columns:
        drops = []
        for _ in range(5):
            Xp = Xte.copy(); Xp[c] = Xp[c].values[rs.permutation(len(Xp))]; drops.append(base_pr - average_precision_score(yv, final.predict_proba(Xp)[:, 1]))
        imp[c] = (np.mean(drops), np.std(drops))
imp = pd.DataFrame(imp, index=["mean", "sd"]).T.sort_values("mean", ascending=False); t = imp.head(18)[::-1]
fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(t.index, t["mean"], xerr=t["sd"], color=C1, capsize=2); ax.axvline(0, c="k", lw=1); ax.set_xlabel(f"drop in exam PR-AUC when the column is shuffled (top {len(t)} of {len(imp)} columns shown)")
nz = int((imp["mean"] > 2 * imp["sd"]).sum())
rep.fig(fig, "perm_importance", f"Shuffling {imp.index[0]} costs {imp['mean'].iloc[0]:.4f} PR-AUC, the most of any column; {imp.index[1]} costs {imp['mean'].iloc[1]:.4f}. Only {nz} of {len(imp)} columns cost more than twice their own shuffle-to-shuffle sd. The columns are correlated, so a column can look unimportant because another one carries the same clue.", "10. Inside the model")
rep.result("top permutation-importance column", imp.index[0])

# %%
gi = {}
with stage("group permutation", 900):
    for g, cols in GROUPS.items():
        cols = [c for c in cols if c in Xte.columns]; drops = []
        for _ in range(5):
            Xp = Xte.copy(); pm = rs.permutation(len(Xp)); Xp[cols] = Xp[cols].iloc[pm].reset_index(drop=True); drops.append(base_pr - average_precision_score(yv, final.predict_proba(Xp)[:, 1]))
        gi[g] = (np.mean(drops), np.std(drops))
gi = pd.DataFrame(gi, index=["mean", "sd"]).T.sort_values("mean")
fig, ax = plt.subplots(figsize=(8.5, 4)); ax.barh(gi.index, gi["mean"], xerr=gi["sd"], color=C1, capsize=3); ax.axvline(0, c="k", lw=1); ax.set_xlabel("drop in exam PR-AUC when the whole group is shuffled together")
rep.fig(fig, "perm_importance_groups", f"Shuffling a whole group together costs {gi['mean'].iloc[-1]:.4f} for {gi.index[-1]} and {gi['mean'].iloc[-2]:.4f} for {gi.index[-2]}; the smallest cost is {gi['mean'].iloc[0]:.4f} for {gi.index[0]}. Groups are shuffled as a block so correlated columns cannot hide each other.", "10. Inside the model")

# %% [markdown]
# ### 6.2 SHAP
# **How:** LightGBM can return exact TreeSHAP values (`pred_contrib=True`). For each patient, each column gets a number (in log-odds) saying how far it pushed this patient's risk away from the average. I check that the parts add up to the model's own output, then use the `shap` library only to draw. A random 3,000 of the exam rows keeps it fast.

# %%
ns = min(3000, len(Xte)); sel = np.random.RandomState(SEED).choice(len(Xte), ns, replace=False); Xs = Xte.iloc[sel].reset_index(drop=True)
with stage("shap", 900): contrib = final.booster_.predict(Xs, pred_contrib=True)
sv, ev = contrib[:, :-1], contrib[0, -1]; raw_margin = final.booster_.predict(Xs, raw_score=True); err = float(np.abs(sv.sum(1) + ev - raw_margin).max())
Xp = Xs.copy()
for c in Xp.columns:
    if str(Xp[c].dtype) == "category": Xp[c] = Xp[c].cat.codes
msh = pd.Series(np.abs(sv).mean(0), index=Xs.columns).sort_values(ascending=False); t = msh.head(18)[::-1]
fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(t.index, t.values, color=C1); ax.set_xlabel("mean |SHAP| (log-odds)")
rep.fig(fig, "shap_importance", f"Mean absolute SHAP: {msh.index[0]} {msh.iloc[0]:.3f}, {msh.index[1]} {msh.iloc[1]:.3f}, {msh.index[2]} {msh.iloc[2]:.3f}. The SHAP parts add up to the model's output to within {err:.1e} on {ns:,} rows (a check that the values are exact).", "10. Inside the model")
rho = pd.concat([imp["mean"], msh], axis=1).corr(method="spearman").iloc[0, 1]; rep.result("rank correlation, permutation vs SHAP importance", float(rho))
verdict("permutation importance and SHAP rank the columns in a similar order.", rho > .6, f"Rank correlation {rho:.2f} over {len(msh)} columns; {('Both put ' + imp.index[0] + ' first.') if imp.index[0]==msh.index[0] else ('Permutation puts ' + imp.index[0] + ' first and SHAP puts ' + msh.index[0] + ' first.')}")

# %%
top15 = msh.head(15).index.tolist(); plt.figure(figsize=(9, 6.5)); shap.summary_plot(sv[:, [Xs.columns.get_loc(c) for c in top15]], Xp[top15], show=False, plot_size=None, max_display=15)
fig = plt.gcf(); neg = float((sv[:, Xs.columns.get_loc("number_inpatient")][Xs.number_inpatient.values >= 1] > 0).mean())
rep.fig(fig, "shap_beeswarm", f"Each dot is one exam stay. Right of zero raises the risk, left lowers it; colour is the column's value (for category columns the colour is only the order of the category codes, so read those rows by position). Stays with an earlier inpatient stay get a positive SHAP for number_inpatient in {100*neg:.0f}% of cases.", "10. Inside the model")

# %%
nums = [c for c in msh.index if str(Xs[c].dtype) != "category"][:4]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8))
for a, c in zip(ax, nums): shap.dependence_plot(Xs.columns.get_loc(c), sv, Xp, ax=a, show=False, interaction_index=None); a.set_title(c, fontsize=10)
fig.subplots_adjust(wspace=.5)  # the y labels sat on the next panel
rep.fig(fig, "shap_dependence", f"SHAP value against column value for the four most important number columns: {', '.join(nums)}. The cloud of dots at one x value shows that the same value pushes different patients differently, which is the model using other columns together with this one.", "10. Inside the model")

# %% [markdown]
# ### 6.3 Partial dependence
# **How:** for one column, set every exam patient (a 2,000-row sample) to a series of values and average the predicted risk. Thin lines are 40 single patients (individual conditional expectation, ICE) so I can see if the average hides different shapes.

# %%
pn = min(2000, len(Xte)); Xq = Xte.sample(pn, random_state=SEED).reset_index(drop=True); cols = nums[:3] + [c for c in msh.index if str(Xs[c].dtype) != "category" and c not in nums[:3]][:3]
fig, ax = plt.subplots(2, 3, figsize=(14, 7)); pd_out = {}
for a, c in zip(ax.ravel(), cols):
    grid = np.unique(np.quantile(Xq[c], np.linspace(.02, .98, 15))); curves = []
    for v in grid:
        X2 = Xq.copy(); X2[c] = v; curves.append(final.predict_proba(X2)[:, 1])
    curves = np.array(curves); pd_out[c] = (grid, curves.mean(1), float((np.sign(curves[-1] - curves[0]) == np.sign(curves.mean(1)[-1] - curves.mean(1)[0])).mean()))
    for j in range(40): a.plot(grid, curves[:, j], c=C2, lw=.5, alpha=.6)
    a.plot(grid, curves.mean(1), c=RED, lw=2.5); a.set_xlabel(c); a.set_ylabel("predicted risk")
c0 = cols[0]; g0, m0, _ = pd_out[c0]; agree = ", ".join(c + " " + format(100 * v[2], ".0f") + "%" for c, v in pd_out.items())
rep.fig(fig, "partial_dependence", f"Average predicted risk (red) as one column moves across its range; thin lines are single patients. For {c0} the average goes from {m0[0]:.3f} at {g0[0]:.0f} to {m0[-1]:.3f} at {g0[-1]:.0f}. Share of single patients whose own curve moves the same direction as the average, first to last grid point: {agree}.", "10. Inside the model")

# %% [markdown]
# ## 7. Stability: do other random seeds give the same exam?
# **Why:** LightGBM uses random sampling inside. If a different seed moved the exam PR-AUC a lot, the quoted number would be partly luck. I refit with the same settings and four other seeds. Nothing is changed or chosen from this; it only measures noise.

# %%
sd_pr = []
with stage("seeds", 900):
    for s in [1, 2, 3, 4]: m = lgbm(num_leaves=nl, n_estimators=nt, scale_pos_weight=w, random_state=s).fit(Xtr, ytr); sd_pr.append(average_precision_score(yv, m.predict_proba(Xte)[:, 1]))
allv = [ex["pr_auc"]] + sd_pr
fig, ax = plt.subplots(figsize=(6, 3.6)); ax.bar(["final", "seed 1", "seed 2", "seed 3", "seed 4"], allv, color=[RED] + [C1] * 4); ax.set_ylim(min(allv) * .98, max(allv) * 1.01); ax.set_ylabel("exam PR-AUC")
for i, v in enumerate(allv): ax.text(i, v, f"{v:.4f}", ha="center", va="bottom", fontsize=8)
rep.fig(fig, "seed_exam_stability", f"Five fits with different internal seeds give exam PR-AUC from {min(allv):.4f} to {max(allv):.4f} (range {max(allv)-min(allv):.4f}), against a bootstrap half-range of {(ci['pr_auc'][1]-ci['pr_auc'][0])/2:.4f}. (Axis starts above zero.)", "11. Stability")
rep.result("EXAM PR-AUC range across seeds", max(allv) - min(allv))

# %% [markdown]
# ## 8. Report files
# All figures from parts 0 to 3 with their takeaways go into one HTML page and one PDF.

# %%
rep.result("figures in report", rep.count())
intro = ("30-day readmission of diabetes patients, UCI dataset 296 (130 US hospitals, 1999 to 2008). Split by patient, died and hospice stays removed, '?' values audited, "
         "ICD-9 grouped. Judged by PR-AUC, recall at a stated precision, calibration and subgroup checks.")
if not SMOKE:
    rep.html("Diabetes readmission case study", intro); rep.pdf("Diabetes 130-US Hospitals: 30-day readmission", "UCI dataset 296, patient-grouped split", intro)
else: print("smoke run: report files skipped")
print("figures:", rep.count())
