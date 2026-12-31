# %% [markdown]
# # Census-Income (KDD), part 3: the exam, who the model fails, and why it answers as it does
#
# Part 2 froze every decision: the encoding, the settings, whether `sex`, `race` and `Hispanic origin` stay in, and the threshold. This part opens the **official test file** once and asks five questions.
#
# 1. **How good is the model on people it has never seen**, and how much of that score is luck? (bootstrap ranges)
# 2. **Is it honest about probabilities?** (calibration, one-vote and weighted)
# 3. **Who does it fail?** Error rates by sex, race and age, and the same checks with and without the sensitive columns.
# 4. **What are its mistakes like?** Who gets missed, who gets flagged by error.
# 5. **Why does it answer as it does?** Two independent methods (permutation importance and SHAP), plus partial dependence and a what-if that flips sex.
#
# **One shot.** The exam predictions are computed in one cell. Every later cell reuses them. Nothing in parts 0 to 2 looked at the test labels.
#
# **Words used here**
# * **Bootstrap**: re-draw the exam people with replacement many times and recompute the score. The spread of the results shows how much luck is in the number.
# * **Calibration**: among people given a 30% chance, about 30 in 100 should really earn above 50k.
# * **Demographic parity**: groups are flagged at the same rate.
# * **Equal opportunity / equalised odds**: groups have the same TPR (share of true high earners found), and for equalised odds also the same FPR (share of others flagged by mistake).
# * **Predictive parity**: a flag means the same thing in each group (equal precision).
# * **Permutation importance**: shuffle one column's values and see how much the score drops.
# * **SHAP value**: how much one column pushed one person's score up or down from the average person's score.
# * **Partial dependence**: the model's average score when one column is set to each value in a sweep.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, joblib
from scipy.stats import spearmanr
from sklearn.calibration import calibration_curve
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from reportkit import Report, stage
from data import SMOKE, load_raw, clean, SENSITIVE, AGE_LABELS
from models import make, score, at_thr, best_thr, group_table, ALL, CAT, NUM, SEED
from nbutil import paths, say, verdict, wilson, CFG, N_JOBS
pd.set_option("display.width", 170, "display.max_columns", 50)
sns.set_palette("deep")
proj, OUT, CACHE = paths(HERE)
rep = Report(OUT); cfg = rep.res
FINAL = cfg["final settings"]; BEST = FINAL["params"]
train = clean(load_raw("train")); test = clean(load_raw("test"))
test["edu_group"] = pd.cut(test.edu_rank, [-1, 0, 8, 9, 11, 12, 14], labels=["Child", "Below high school", "High school", "Some college or associate", "Bachelors", "Masters+"]).astype(str)
SEC1, SEC2, SEC3, SEC4, SEC5 = "9. The exam, opened once", "10. Calibration", "11. Error rates by sex, race and age", "12. The mistakes", "13. Why the model answers as it does"
MIN_N = 20 if SMOKE else 100
models = {}
for k, dropc in [("with", ()), ("without", tuple(SENSITIVE))]:
    f = CACHE / f"final_{k}.joblib"
    models[k] = joblib.load(f) if f.exists() else make("boosted", FINAL["encoding"], drop=dropc, n_trees=CFG["n_trees"], n_jobs=N_JOBS, **BEST).fit(train[ALL], train.y)
key = "without" if FINAL["drop_sensitive"] else "with"; THR = FINAL["threshold_" + key]
print(f"final model: {key} sex/race/Hispanic columns, encoding {FINAL['encoding']}, threshold {THR:.3f}; test rows {len(test):,}")

# %% [markdown]
# ## 9. The exam
# The cell below is the only place where test labels are scored for the first time. It also scores the simpler rungs of the ladder (fitted on the training file) so the exam repeats the part 2 comparison on fresh people.

# %%
with stage("exam", 900):
    yt, wt = test.y.values, test.weight.values
    P = {nm: m.predict_proba(test[ALL])[:, 1] for nm, m in models.items()}
    pe = P[key]
    lg_f = CACHE / "exam_logit.joblib"; lg = joblib.load(lg_f) if lg_f.exists() else make("logit").fit(train[ALL], train.y); joblib.dump(lg, lg_f)
    tr3 = make("tree", depth=3).fit(train[ALL], train.y)
    pts = (test.full_year + (test.edu_rank >= 12) + ((test.has_gain + test.has_div) > 0) + test.age.between(35, 64) + (test.major_occupation == "Executive admin and managerial")).values.astype(float)
    LADDER = {"nobody": np.zeros(len(test)), "one rule: 52 weeks": test.full_year.values.astype(float), "points rule": pts, "tree, depth 3": tr3.predict_proba(test[ALL])[:, 1],
              "logistic regression": lg.predict_proba(test[ALL])[:, 1], "final boosted model": pe}
    ex = pd.DataFrame({k: {**score(yt, v), **{f"w_{a}": b for a, b in score(yt, v, wt).items()}} for k, v in LADDER.items()}).T
display(ex.round(4))
e_final = at_thr(yt, pe, THR); e_final_w = at_thr(yt, pe, THR, wt)
for k in ("auc", "ap", "brier"): rep.result(f"EXAM {k} (final)", float(ex.loc["final boosted model", k]))
rep.result("EXAM threshold metrics (final)", {k: float(v) for k, v in e_final.items()})
rep.result("EXAM weighted threshold metrics (final)", {k: float(v) for k, v in e_final_w.items()})
rep.result("EXAM AUC best baseline rule", float(ex.loc[["one rule: 52 weeks", "points rule"], "auc"].max()))

# %% [markdown]
# **Bootstrap.** 200 redraws of the 99,762 exam people (20 in a smoke run) give a range for each score. The paired difference between two models uses the same redraws, so luck cancels where it should.

# %%
rng = np.random.RandomState(SEED); N = len(yt); B = CFG["n_boot"]; cmp_ = ["points rule", "logistic regression", "final boosted model"]
bs = {k: np.zeros(B) for k in cmp_}; bap = np.zeros(B)
with stage("bootstrap", 900):
    for i in range(B):
        ix = rng.randint(0, N, N)
        for k in cmp_: bs[k][i] = roc_auc_score(yt[ix], LADDER[k][ix])      # ties get half credit; the old row-number nudge broke ties by file order and pulled the range off the bar
        bap[i] = average_precision_score(yt[ix], pe[ix])
ci = {k: np.percentile(v, [2.5, 97.5]) for k, v in bs.items()}; diff = bs["final boosted model"] - bs["logistic regression"]; dci = np.percentile(diff, [2.5, 97.5])
fig, ax = plt.subplots(figsize=(9, 4.4)); names = list(LADDER); a_ = ex.auc.values
ci_all = {k: ci[k] if k in ci else None for k in names}
yy = np.arange(len(names)); ax.barh(yy, a_, color="#4c78a8"); ax.set_yticks(yy); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(.45, 1)
for i, k in enumerate(names):
    if ci_all[k] is not None: ax.plot(ci_all[k], [i, i], c="k", lw=2)
    ax.text(max(a_[i], ci_all[k][1] if ci_all[k] is not None else 0) + .005, i, f"{a_[i]:.3f}", va="center", fontsize=8)      # label sits right of the range line
ax.set_xlabel("exam AUC (black line: 95% range from bootstrap)"); ax.set_title("The ladder again, on the official test file")
rep.fig(fig, "exam_ladder", f"On the exam the final model scores AUC {ex.auc['final boosted model']:.4f} (95% range {ci['final boosted model'][0]:.4f} to {ci['final boosted model'][1]:.4f}); logistic regression {ex.auc['logistic regression']:.4f}, the points rule {ex.auc['points rule']:.4f}, the depth-3 tree {ex.auc['tree, depth 3']:.4f}. The points rule ({ex.auc['points rule']:.4f}) {'scores below' if ex.auc['points rule'] < ex.auc['one rule: 52 weeks'] else 'scores above'} the single 52-week rule ({ex.auc['one rule: 52 weeks']:.4f}).", SEC1)
rep.result("EXAM AUC 95% range", [float(ci["final boosted model"][0]), float(ci["final boosted model"][1])])
rep.result("EXAM AUC gain over logistic, 95% range", [float(dci[0]), float(dci[1])])

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
ax[0].hist(bs["final boosted model"], bins=20, color="#4c78a8"); ax[0].set_xlabel("AUC in a bootstrap redraw"); ax[0].set_ylabel("redraws"); ax[0].set_title("Final model")
ax[1].hist(diff, bins=20, color="#f0a03c"); ax[1].axvline(0, c="k", lw=1); ax[1].set_xlabel("AUC gain over logistic regression"); ax[1].set_title("Paired difference")
ax[2].hist(bap, bins=20, color="#59a14f"); ax[2].set_xlabel("average precision in a redraw"); ax[2].set_title("Average precision")
rep.fig(fig, "bootstrap_ranges", f"Across {B} redraws the final AUC varies by {np.std(bs['final boosted model']):.4f} (sd). The gain over logistic regression is {diff.mean():+.4f} with a 95% range of {dci[0]:+.4f} to {dci[1]:+.4f}, {'excluding' if dci[0] > 0 or dci[1] < 0 else 'including'} zero. Average precision runs from {np.percentile(bap, 2.5):.3f} to {np.percentile(bap, 97.5):.3f}.", SEC1)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
for k, c in [("one rule: 52 weeks", "#9aa5b1"), ("points rule", "#59a14f"), ("logistic regression", "#4c78a8"), ("final boosted model", "#c0504d")]:
    fpr_, tpr_, _ = roc_curve(yt, LADDER[k]); ax[0].plot(fpr_, tpr_, c=c, label=k)
    pr_, rc_, _ = precision_recall_curve(yt, LADDER[k]); ax[1].plot(rc_, pr_, c=c, label=k)
ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_xlabel("false positive rate"); ax[0].set_ylabel("true positive rate"); ax[0].legend(frameon=False, fontsize=8); ax[0].set_title("ROC")
ax[1].axhline(yt.mean(), ls="--", c="k", lw=1); ax[1].set_xlabel("recall"); ax[1].set_ylabel("precision"); ax[1].set_title("Precision and recall")
rep.fig(fig, "exam_roc_and_pr", f"At a 5% false-alarm rate the final model finds {100*np.interp(0.05, roc_curve(yt, pe)[0], roc_curve(yt, pe)[1]):.0f}% of high earners, against {100*np.interp(0.05, roc_curve(yt, LADDER['logistic regression'])[0], roc_curve(yt, LADDER['logistic regression'])[1]):.0f}% for logistic regression and {100*np.interp(0.05, roc_curve(yt, pts + 1e-9*np.arange(N)/N)[0], roc_curve(yt, pts + 1e-9*np.arange(N)/N)[1]):.0f}% for the points rule.", SEC1)

# %%
dev_auc = cfg.get("ladder AUC: boosted (dev)", float("nan")); dev_lg = cfg.get("ladder AUC: logistic", float("nan"))
fig, ax = plt.subplots(figsize=(6.5, 4)); x = np.arange(2)
ax.bar(x - .2, [dev_lg, dev_auc], .4, label="validation (part 2)", color="#9aa5b1"); ax.bar(x + .2, [ex.auc["logistic regression"], ex.auc["final boosted model"]], .4, label="exam", color="#c0504d")
ax.set_xticks(x); ax.set_xticklabels(["logistic", "boosted"]); ax.set_ylim(.85, 1); ax.set_ylabel("AUC"); ax.legend(frameon=False); ax.set_title("Validation score versus exam score")
rep.fig(fig, "validation_vs_exam", f"Validation AUC in part 2 was {dev_lg:.4f} for logistic regression and {dev_auc:.4f} for boosted trees (on a development sample); the exam gives {ex.auc['logistic regression']:.4f} and {ex.auc['final boosted model']:.4f}. The boosted model moves by {ex.auc['final boosted model']-dev_auc:+.4f}.", SEC1)

# %%
seen = test.group.isin(set(train.group)).values
sc_seen = {"twin in training file": score(yt[seen], pe[seen]) if yt[seen].min() != yt[seen].max() else {"auc": np.nan, "ap": np.nan}, "no twin in training file": score(yt[~seen], pe[~seen])}
fig, ax = plt.subplots(figsize=(7, 4)); vals = [sc_seen[k]["auc"] for k in sc_seen]; ax.bar(list(sc_seen), vals, color=["#9aa5b1", "#4c78a8"]); ax.set_ylim(.8, 1); ax.set_ylabel("exam AUC")
for i, v in enumerate(vals): ax.text(i, v, f"{v:.4f}\n(n={[seen.sum(), (~seen).sum()][i]:,})", ha="center", va="bottom", fontsize=8)
ax.set_title("Exam rows split by whether a twin was in training")
rep.fig(fig, "exam_twins_vs_new", f"{100*seen.mean():.1f}% of exam rows have an identical-answers twin in the training file. The AUC is {vals[0]:.4f} on those rows and {vals[1]:.4f} on the {int((~seen).sum()):,} rows without a twin, so memorising twins {'does' if vals[0] - vals[1] > 0.005 else 'barely'} inflate the headline.", SEC1)
rep.result("EXAM AUC, rows without a training twin", float(vals[1]))

# %%
mets = ["auc", "ap", "brier"]; fig, ax = plt.subplots(1, 2, figsize=(12, 4))
x = np.arange(3); ax[0].bar(x - .2, [ex.loc["final boosted model", m] for m in mets], .4, label="one vote each", color="#4c78a8"); ax[0].bar(x + .2, [ex.loc["final boosted model", "w_" + m] for m in mets], .4, label="weighted", color="#f0a03c")
ax[0].set_xticks(x); ax[0].set_xticklabels(["AUC", "average precision", "Brier (lower is better)"]); ax[0].legend(frameon=False); ax[0].set_title("Scores")
tm_ = ["selected", "tpr", "fpr", "ppv"]; x = np.arange(4); ax[1].bar(x - .2, [100 * e_final[m] for m in tm_], .4, color="#4c78a8"); ax[1].bar(x + .2, [100 * e_final_w[m] for m in tm_], .4, color="#f0a03c")
ax[1].set_xticks(x); ax[1].set_xticklabels(["flagged", "TPR", "FPR", "precision"]); ax[1].set_ylabel("%"); ax[1].set_title(f"At the frozen threshold {THR:.2f}")
rep.fig(fig, "exam_one_vote_vs_weighted", f"Weighted to the US population the exam gives AUC {ex.loc['final boosted model','w_auc']:.4f} and AP {ex.loc['final boosted model','w_ap']:.4f}, against {ex.loc['final boosted model','auc']:.4f} and {ex.loc['final boosted model','ap']:.4f} one vote each. At the frozen threshold {100*e_final_w['selected']:.1f}% of the population is flagged (weighted) against {100*e_final['selected']:.1f}% of the people in the file.", SEC1)

# %%
cm = np.array([[((pe < THR) & (yt == 0)).sum(), ((pe >= THR) & (yt == 0)).sum()], [((pe < THR) & (yt == 1)).sum(), ((pe >= THR) & (yt == 1)).sum()]])
cmw = np.array([[wt[(pe < THR) & (yt == 0)].sum(), wt[(pe >= THR) & (yt == 0)].sum()], [wt[(pe < THR) & (yt == 1)].sum(), wt[(pe >= THR) & (yt == 1)].sum()]]) / 1e6
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", cbar=False, ax=ax[0], xticklabels=["not flagged", "flagged"], yticklabels=["50k or less", "above 50k"]); ax[0].set_title("People in the test file")
sns.heatmap(cmw, annot=True, fmt=".1f", cmap="Oranges", cbar=False, ax=ax[1], xticklabels=["not flagged", "flagged"], yticklabels=["50k or less", "above 50k"]); ax[1].set_title("Millions of people (weighted)")
rep.fig(fig, "exam_confusion", f"Of {int(cm[1].sum()):,} exam people above 50k, {int(cm[1,1]):,} are flagged and {int(cm[1,0]):,} are missed. Of {int(cm[0].sum()):,} others, {int(cm[0,1]):,} are flagged by mistake. Weighted, that is {cmw[1,1]:.1f} million found, {cmw[1,0]:.1f} million missed and {cmw[0,1]:.1f} million falsely flagged.", SEC1)

# %% [markdown]
# ## 10. Calibration
# A model that ranks well can still give wrong percentages. Three views: bins of equal size, bins of equal width on a log scale, and the weighted view for the whole population.

# %%
def calib(p, y, w=None, bins=10, strategy="quantile"):
    if w is None: return calibration_curve(y, p, n_bins=bins, strategy=strategy)[::-1]
    q = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1))); b = np.clip(np.digitize(p, q[1:-1]), 0, len(q) - 2)
    d = pd.DataFrame({"p": p, "y": y, "w": w, "b": b}); g = d.groupby("b").apply(lambda t: pd.Series({"p": np.average(t.p, weights=t.w), "y": np.average(t.y, weights=t.w)}))
    return g.p.values, g.y.values
fig, ax = plt.subplots(1, 3, figsize=(15, 4.4))
mp, fy = calib(pe, yt); ax[0].plot(mp, fy, "o-", color="#4c78a8"); ax[0].plot([0, 1], [0, 1], "k--", lw=1); ax[0].set_title("Equal-size bins"); ax[0].set_xlabel("predicted"); ax[0].set_ylabel("observed")
mp2, fy2 = calibration_curve(yt, pe, n_bins=10, strategy="uniform"); ax[1].plot(mp2, fy2, "s-", color="#f0a03c"); ax[1].plot([0, 1], [0, 1], "k--", lw=1); ax[1].set_title("Equal-width bins"); ax[1].set_xlabel("predicted")
mpw, fyw = calib(pe, yt, wt); ax[2].plot(mp, fy, "o-", color="#4c78a8", label="one vote each", alpha=.6); ax[2].plot(mpw, fyw, "^-", color="#c0504d", label="weighted"); ax[2].plot([0, 1], [0, 1], "k--", lw=1); ax[2].legend(frameon=False); ax[2].set_title("Weighted to the population"); ax[2].set_xlabel("predicted")
hi_ = float(max(np.max(mp), np.max(fy), np.max(mp2), np.max(fy2), np.max(mpw), np.max(fyw))) * 1.05
for a in ax: a.set_xlim(0, hi_); a.set_ylim(0, hi_); a.set_aspect("equal", adjustable="box")      # plain axes, zoomed to where the points are; the dashed line is perfect calibration
ece = float(np.average(np.abs(mp - fy))); br = ex.loc["final boosted model", "brier"]
rep.fig(fig, "calibration_three_views", f"In the equal-size view the average gap between predicted and observed rate is {100*ece:.2f} points, and the Brier score (squared probability error) is {br:.4f} against {yt.mean()*(1-yt.mean()):.4f} for always predicting the base rate. The top bin predicts {100*mp[-1]:.0f}% and observes {100*fy[-1]:.0f}%; weighted it observes {100*fyw[-1]:.0f}%.", SEC2)
rep.result("EXAM calibration gap (points)", 100 * ece)

# %%
fig, ax = plt.subplots(figsize=(8, 4)); bins_ = np.linspace(0, 1, 41)
ax.hist(pe[yt == 0], bins=bins_, alpha=.7, label="50k or less", color="#4c78a8"); ax.hist(pe[yt == 1], bins=bins_, alpha=.7, label="above 50k", color="#c0504d"); ax.set_yscale("log"); ax.axvline(THR, c="k", ls="--", lw=1)
ax.set_xlabel("predicted probability"); ax.set_ylabel("people (log scale)"); ax.legend(frameon=False); ax.set_title("Scores of the two groups on the exam")
rep.fig(fig, "score_distribution", f"The median score is {np.median(pe[yt==0]):.3f} for people at 50k or less and {np.median(pe[yt==1]):.3f} for people above. The dashed line is the frozen threshold at {THR:.2f}; {100*(pe[yt==1] < THR).mean():.0f}% of high earners score under it.", SEC2)

# %% [markdown]
# ## 11. Error rates by sex, race and age
# For each group: how many are flagged (**selection rate**), how many true high earners are found (**TPR**), how many others are flagged by mistake (**FPR**), and how often a flag is right (**precision**). Dots show one vote each with a 95% range; diamonds show the weighted value.

# %%
def counts(d, p, metric):
    f = p >= THR; pos = d.y.values == 1
    return {"selected": (f.sum(), len(d)), "tpr": ((f & pos).sum(), pos.sum()), "fpr": ((f & ~pos).sum(), (~pos).sum()), "ppv": ((f & pos).sum(), f.sum())}[metric]
def dots(ax, col, metric, order=None, p=pe, color="#4c78a8", offset=0.0, label=None):
    rows = []
    for v, d in test.assign(_i=np.arange(len(test))).groupby(col):
        if len(d) < MIN_N: continue
        k, n = counts(d, p[d._i.values], metric); lo, hi = wilson(k, n); r = at_thr(d.y, p[d._i.values], THR, d.weight)[metric]
        rows.append((v, k / max(n, 1), lo, hi, r, n))
    t = pd.DataFrame(rows, columns=["g", "v", "lo", "hi", "w", "n"]).set_index("g")
    if order: t = t.reindex([o for o in order if o in t.index])
    y_ = np.arange(len(t)) + offset
    ax.errorbar(100 * t.v, y_, xerr=[100 * (t.v - t.lo), 100 * (t.hi - t.v)], fmt="o", color=color, capsize=2, label=label); ax.scatter(100 * t.w, y_, marker="D", color=color, alpha=.45, s=22)
    ax.set_yticks(np.arange(len(t))); ax.set_yticklabels([str(i)[:22] for i in t.index]); ax.set_ylim(len(t) - .4, -.6)          # same padding for 2 or 8 groups, top row first
    return t
GR = [("sex", None), ("race", None), ("age_band", AGE_LABELS)]
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); sel_t = {}
for a, (col, order) in zip(ax, GR):
    sel_t[col] = dots(a, col, "selected", order); tr_ = test.groupby(col).apply(lambda d: np.average(d.y, weights=d.weight)).reindex(sel_t[col].index)
    a.scatter(100 * tr_, np.arange(len(tr_)), marker="|", s=200, color="k", label="true rate (weighted)"); a.set_xlabel("flagged (%)"); a.set_title(f"Selection rate by {col.replace('_', ' ')}")
ax[0].legend(frameon=False, fontsize=8)
st = sel_t["sex"]; rep.fig(fig, "exam_selection_rate", f"Men are flagged {100*st.v['Male']:.1f}% of the time and women {100*st.v['Female']:.1f}% (weighted {100*st.w['Male']:.1f}% and {100*st.w['Female']:.1f}%). By race the flagged share runs from {100*sel_t['race'].v.min():.1f}% ({sel_t['race'].v.idxmin()}) to {100*sel_t['race'].v.max():.1f}% ({sel_t['race'].v.idxmax()}). The black ticks are the real high-earner rates.", SEC3)

# %%
fig, ax = plt.subplots(2, 3, figsize=(15, 8.5), constrained_layout=True); tp_t = {}   # constrained layout keeps titles clear of the x labels above
for j, (col, order) in enumerate(GR):
    tp_t[col] = dots(ax[0, j], col, "tpr", order, color="#4c78a8"); ax[0, j].set_xlabel("true high earners found, TPR (%)"); ax[0, j].set_title(f"TPR by {col.replace('_', ' ')}")
    dots(ax[1, j], col, "fpr", order, color="#c0504d"); ax[1, j].set_xlabel("other people flagged by mistake, FPR (%)"); ax[1, j].set_title(f"FPR by {col.replace('_', ' ')}")
sx = tp_t["sex"]; fp_sex = at_thr(test.y[test.sex == "Male"], pe[(test.sex == "Male").values], THR)["fpr"] - at_thr(test.y[test.sex == "Female"], pe[(test.sex == "Female").values], THR)["fpr"]
rep.fig(fig, "exam_tpr_fpr_by_group", f"The model finds {100*sx.v['Male']:.0f}% of high-earning men and {100*sx.v['Female']:.0f}% of high-earning women, a TPR gap of {100*(sx.v['Male']-sx.v['Female']):.1f} points; the false-alarm gap is {100*fp_sex:.2f} points. By race TPR runs from {100*tp_t['race'].v.min():.0f}% to {100*tp_t['race'].v.max():.0f}% and by age band from {100*tp_t['age_band'].v.min():.0f}% to {100*tp_t['age_band'].v.max():.0f}%.", SEC3)
rep.result("EXAM TPR gap men minus women (points)", float(100 * (sx.v["Male"] - sx.v["Female"]))); rep.result("EXAM FPR gap men minus women (points)", float(100 * fp_sex))

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2)); pp_t = {}
for a, (col, order) in zip(ax, GR):
    pp_t[col] = dots(a, col, "ppv", order, color="#59a14f"); a.axvline(100 * at_thr(yt, pe, THR)["ppv"], c="k", ls="--", lw=1); a.set_xlabel("when flagged, share really above 50k (%)"); a.set_title(f"Precision by {col.replace('_', ' ')}")
rep.fig(fig, "exam_precision_by_group", f"A flag is right {100*pp_t['sex'].v['Male']:.0f}% of the time for men and {100*pp_t['sex'].v['Female']:.0f}% for women. By race it runs from {100*pp_t['race'].v.min():.0f}% to {100*pp_t['race'].v.max():.0f}%; the dashed line is the overall {100*at_thr(yt, pe, THR)['ppv']:.0f}%.", SEC3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
for a, (col, vals) in zip(ax, [("sex", ["Male", "Female"]), ("race", ["White", "Black"])]):
    for v, c in zip(vals, ["#4c78a8", "#e07b91" if col == "sex" else "#c0504d"]):
        m = (test[col] == v).values; q = np.unique(np.quantile(pe[m], np.linspace(0, 1, 9))); bb = np.clip(np.digitize(pe[m], q[1:-1]), 0, len(q) - 2)
        t = pd.DataFrame({"p": pe[m], "y": yt[m], "b": bb}).groupby("b").mean(); a.plot(t.p, t.y, "o-", color=c, label=f"{v} (n={int(m.sum()):,})")
    a.plot([0, 1], [0, 1], "k--", lw=1); a.set_xscale("symlog", linthresh=.05); a.set_yscale("symlog", linthresh=.05); a.legend(frameon=False); a.set_xlabel("predicted"); a.set_ylabel("observed"); a.set_title(f"Calibration by {col}")
cs = {v: np.average(np.abs(pd.DataFrame({"p": pe[(test.sex == v).values], "y": yt[(test.sex == v).values]}).assign(b=lambda d: pd.qcut(d.p, 10, duplicates="drop", labels=False)).groupby("b").mean().eval("p-y"))) for v in ["Male", "Female"]}
rep.fig(fig, "exam_calibration_by_group", f"The average calibration gap is {100*cs['Male']:.2f} points for men and {100*cs['Female']:.2f} points for women. Where the curves for two groups sit on top of each other, the same score means the same chance in both.", SEC3)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4.4)); rows = {}
for k, c, l in [("with", "#4c78a8", "with sex/race columns"), ("without", "#f0a03c", "without")]:
    p_ = P[k]; thr_ = FINAL["threshold_" + k]; ms_, fs_ = test.sex.values == "Male", test.sex.values == "Female"
    rows[k] = {"selection gap": at_thr(yt[ms_], p_[ms_], thr_)["selected"] - at_thr(yt[fs_], p_[fs_], thr_)["selected"], "TPR gap": at_thr(yt[ms_], p_[ms_], thr_)["tpr"] - at_thr(yt[fs_], p_[fs_], thr_)["tpr"],
               "FPR gap": at_thr(yt[ms_], p_[ms_], thr_)["fpr"] - at_thr(yt[fs_], p_[fs_], thr_)["fpr"], "AUC": roc_auc_score(yt, p_)}
rr = pd.DataFrame(rows); x = np.arange(3)
ax[0].bar(x - .2, 100 * rr.loc[["selection gap", "TPR gap", "FPR gap"], "with"], .4, label="with columns", color="#4c78a8"); ax[0].bar(x + .2, 100 * rr.loc[["selection gap", "TPR gap", "FPR gap"], "without"], .4, label="without", color="#f0a03c")
ax[0].set_xticks(x); ax[0].set_xticklabels(["flagged", "TPR", "FPR"]); ax[0].set_ylabel("men minus women (points)"); ax[0].legend(frameon=False); ax[0].set_title("Sex gaps on the exam")
rc = {}
for k in ("with", "without"):
    p_ = P[k]; thr_ = FINAL["threshold_" + k]; sel = {r: at_thr(yt[(test.race == r).values], p_[(test.race == r).values], thr_)["selected"] for r in ["White", "Black", "Asian or Pacific Islander"]}; rc[k] = sel
rc = pd.DataFrame(rc); x = np.arange(3); ax[1].bar(x - .2, 100 * rc["with"], .4, color="#4c78a8"); ax[1].bar(x + .2, 100 * rc["without"], .4, color="#f0a03c"); ax[1].set_xticks(x); ax[1].set_xticklabels([r[:14] for r in rc.index]); ax[1].set_ylabel("flagged (%)"); ax[1].set_title("Race selection rates on the exam")
rep.fig(fig, "exam_with_vs_without_sensitive", f"On the exam, dropping sex, race and Hispanic origin moves the man-woman flagged gap from {100*rows['with']['selection gap']:.1f} to {100*rows['without']['selection gap']:.1f} points and the TPR gap from {100*rows['with']['TPR gap']:.1f} to {100*rows['without']['TPR gap']:.1f} points, at AUC {rows['with']['AUC']:.4f} versus {rows['without']['AUC']:.4f}.", SEC3)
rep.result("EXAM sex selection gap with / without (points)", [float(100 * rows["with"]["selection gap"]), float(100 * rows["without"]["selection gap"])])
rep.result("EXAM AUC with / without sensitive columns", [float(rows["with"]["AUC"]), float(rows["without"]["AUC"])])

# %%
grid = np.linspace(np.quantile(pe, .5), np.quantile(pe, .995), 40); ms_, fs_ = test.sex.values == "Male", test.sex.values == "Female"
gg = pd.DataFrame([{"thr": t, "flagged gap": at_thr(yt[ms_], pe[ms_], t)["selected"] - at_thr(yt[fs_], pe[fs_], t)["selected"], "TPR gap": at_thr(yt[ms_], pe[ms_], t)["tpr"] - at_thr(yt[fs_], pe[fs_], t)["tpr"],
                   "F1": at_thr(yt, pe, t)["f1"]} for t in grid])
fig, ax = plt.subplots(figsize=(8, 4.2)); ax.plot(gg.thr, 100 * gg["flagged gap"], label="flagged gap (men minus women)"); ax.plot(gg.thr, 100 * gg["TPR gap"], label="TPR gap"); ax.plot(gg.thr, 100 * gg.F1, label="F1 (all people)", c="k")
ax.axvline(THR, ls="--", c="grey"); ax.set_xlabel("threshold"); ax.set_ylabel("points / %"); ax.legend(frameon=False, fontsize=8); ax.set_title("Sex gaps along the whole threshold range")
rep.fig(fig, "fairness_vs_threshold", f"Moving the threshold changes the TPR gap between {100*gg['TPR gap'].min():.1f} and {100*gg['TPR gap'].max():.1f} points and the flagged gap between {100*gg['flagged gap'].min():.1f} and {100*gg['flagged gap'].max():.1f}. The best F1 along the sweep is {100*gg.F1.max():.0f}%. This sweep is descriptive; the frozen threshold stays at {THR:.2f}.", SEC3)

# %%
def auc_by(col, order=None):
    r = []
    for v, d in test.assign(_i=np.arange(len(test))).groupby(col):
        if len(d) >= MIN_N and d.y.nunique() == 2: r.append((v, roc_auc_score(d.y, pe[d._i.values]), len(d), int(d.y.sum())))
    t = pd.DataFrame(r, columns=["g", "auc", "n", "pos"]).set_index("g")
    return t.reindex([o for o in order if o in t.index]) if order else t.sort_values("auc")
fig, ax = plt.subplots(2, 2, figsize=(13, 7.5), layout="constrained"); at_ = {}
for a, (col, order) in zip(ax.ravel(), [("sex", None), ("race", None), ("age_band", AGE_LABELS), ("edu_group", None)]):
    at_[col] = auc_by(col, order); a.barh([f"{str(i)[:18]} (n={n:,})" for i, n in zip(at_[col].index, at_[col].n)], at_[col].auc, color="#5c7c8a"); a.set_xlim(.6, 1); a.invert_yaxis(); a.set_title(f"AUC by {col.replace('_', ' ')}"); a.set_xlabel("exam AUC")
allg = pd.concat([at_[c].auc for c in at_])
rep.fig(fig, "exam_auc_by_group", f"Ranking quality is best for {allg.idxmax()} (AUC {allg.max():.3f}) and weakest for {allg.idxmin()} ({allg.min():.3f}). Within age band the AUC runs from {at_['age_band'].auc.min():.3f} to {at_['age_band'].auc.max():.3f}; by sex it is {at_['sex'].auc['Male']:.3f} for men and {at_['sex'].auc['Female']:.3f} for women.", SEC3)

# %% [markdown]
# ## 12. The mistakes
# **Why read mistakes:** an average score hides patterns. Here I compare the people the model gets wrong with the people it gets right in the same class.

# %%
fn = (pe < THR) & (yt == 1); tp = (pe >= THR) & (yt == 1); fp = (pe >= THR) & (yt == 0); tn = (pe < THR) & (yt == 0)
prof = {"age": test.age, "weeks worked": test.weeks_worked, "education rank": test.edu_rank, "share women": (test.sex == "Female").astype(float), "capital gain or dividend": ((test.has_gain + test.has_div) > 0).astype(float),
        "worked 52 weeks": test.full_year.astype(float), "share Black": (test.race == "Black").astype(float), "born abroad": (test.own_birth_country.notna() & (test.own_birth_country != "United-States")).astype(float)}
pf = pd.DataFrame({k: {"missed (high earners not flagged)": v[fn].mean(), "found (high earners flagged)": v[tp].mean(), "false alarm (others flagged)": v[fp].mean(), "correct (others not flagged)": v[tn].mean()} for k, v in prof.items()}).T
z = pf.div(pf.abs().max(axis=1), axis=0)
fig, ax = plt.subplots(figsize=(9, 4.6)); sns.heatmap(z, annot=pf.round(2), fmt="", cmap="Blues", cbar=False, ax=ax); ax.set_title("Average profile of each kind of outcome (colour scaled per row)")
rep.fig(fig, "mistake_profiles", f"Missed high earners average {pf.loc['age','missed (high earners not flagged)']:.0f} years and {pf.loc['weeks worked','missed (high earners not flagged)']:.0f} weeks worked, against {pf.loc['age','found (high earners flagged)']:.0f} years and {pf.loc['weeks worked','found (high earners flagged)']:.0f} weeks for those found. {100*pf.loc['share women','missed (high earners not flagged)']:.0f}% of the missed are women, against {100*pf.loc['share women','found (high earners flagged)']:.0f}% of those found.", SEC4)

# %%
rows = []
for col in ["age_band", "edu_group", "major_occupation"]:
    for v, d in test.assign(_i=np.arange(len(test))).groupby(col):
        if len(d) >= MIN_N * 2:
            f = pe[d._i.values] >= THR; rows.append((col, str(v), len(d), ((f) != (d.y.values == 1)).mean(), (d.y.values == 1).mean()))
er = pd.DataFrame(rows, columns=["col", "g", "n", "err", "base"])
fig, ax = plt.subplots(1, 3, figsize=(16, 5))
for a, col in zip(ax, ["age_band", "edu_group", "major_occupation"]):
    t = er[er.col == col]; t = t.set_index("g").reindex(AGE_LABELS).dropna() if col == "age_band" else t.set_index("g").sort_values("err")
    a.barh([i[:24] for i in t.index], 100 * t.err, color="#c0504d"); a.scatter(100 * t.base, range(len(t)), marker="|", color="k", s=150); a.invert_yaxis() if col == "age_band" else None; a.set_xlabel("wrong calls (%)  |  black tick: share above 50k"); a.set_title(col.replace("_", " "))
top = er.sort_values("err").iloc[-1]
rep.fig(fig, "error_rate_by_segment", f"The overall wrong-call rate is {100*(((pe>=THR)!=(yt==1)).mean()):.1f}%. It is highest for {top.g} ({top.col.replace('_', ' ')}) at {100*top.err:.1f}%, which also has {100*top.base:.0f}% high earners; segments with few high earners have few errors simply because there is little to get wrong.", SEC4)

# %%
bad = test.assign(score=pe, flagged=pe >= THR)
worst_fn = bad[fn].sort_values("score").head(8)[["age", "sex", "education", "major_occupation", "weeks_worked", "capital_gains", "dividends", "score"]]
worst_fp = bad[fp].sort_values("score", ascending=False).head(8)[["age", "sex", "education", "major_occupation", "weeks_worked", "capital_gains", "dividends", "score"]]
say("**Most confident misses** (true high earners with the lowest scores):"); display(worst_fn)
say("**Most confident false alarms** (people at 50k or less with the highest scores):"); display(worst_fp)
fig, ax = plt.subplots(figsize=(8, 4)); both = pd.concat([bad[fn].assign(kind="missed"), bad[fp].assign(kind="false alarm")])
tab_ = both.groupby("kind").apply(lambda d: pd.Series({"share with 0 weeks worked": (d.weeks_worked == 0).mean(), "share with 52 weeks": (d.weeks_worked == 52).mean(), "share with capital income": ((d.has_gain + d.has_div) > 0).mean(), "share women": (d.sex == "Female").mean()}))
tab_.T.plot.barh(ax=ax, color=["#c0504d", "#4c78a8"]); ax.set_xlabel("share of the group"); ax.set_title("What the two kinds of error look like"); ax.invert_yaxis(); ax.legend(frameon=False)
rep.fig(fig, "error_kinds", f"Among missed high earners {100*tab_.loc['missed','share with 52 weeks']:.0f}% worked all year and {100*tab_.loc['missed','share with capital income']:.0f}% had capital income; among false alarms {100*tab_.loc['false alarm','share with 52 weeks']:.0f}% worked all year and {100*tab_.loc['false alarm','share with capital income']:.0f}% had capital income. The tables above list the most confident individual mistakes.", SEC4)

# %% [markdown]
# ## 13. Why the model answers as it does
# Two methods that work differently are used so that one method's blind spot is caught by the other. **Permutation importance** treats the model as a black box and measures damage when a column is scrambled. **SHAP** reads the model's trees and splits each person's score among the columns. Both are computed on a sample of exam rows (never used for training).

# %%
S = test.sample(min(len(test), 10000 if not SMOKE else 3000), random_state=2).reset_index(drop=True); Sy = S.y.values
mdl = models[key]; base_auc = roc_auc_score(Sy, mdl.predict_proba(S[ALL])[:, 1]); feats_in = [c for c in ALL if not (key == "without" and c in SENSITIVE)]
pi = {}
with stage("permutation", 900):
    for c in feats_in:
        d = []
        for r in range(2):
            Xp = S[ALL].copy(); Xp[c] = Xp[c].sample(frac=1, random_state=r).values; d.append(base_auc - roc_auc_score(Sy, mdl.predict_proba(Xp)[:, 1]))
        pi[c] = np.mean(d)
pi = pd.Series(pi).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 5.5)); t = pi.head(15); ax.barh([c.replace("_", " ") for c in t.index], t.values, color="#4c78a8"); ax.invert_yaxis(); ax.set_xlabel("AUC lost when the column is shuffled"); ax.set_title("Permutation importance (top 15)")
rep.fig(fig, "permutation_importance", f"Shuffling {pi.index[0].replace('_', ' ')} costs {pi.iloc[0]:.4f} AUC, the most of any column, followed by {pi.index[1].replace('_', ' ')} ({pi.iloc[1]:.4f}) and {pi.index[2].replace('_', ' ')} ({pi.iloc[2]:.4f}). {int((pi > 0.001).sum())} of {len(pi)} columns cost more than 0.001 AUC each.", SEC5)

# %%
import shap
Xs = mdl[:-1].transform(S[ALL].head(CFG["shap_n"])); booster = mdl[-1].booster_
if hasattr(Xs, "toarray"): Xs = Xs.toarray()          # one-hot encoding gives a sparse matrix
if not isinstance(Xs, pd.DataFrame): Xs = pd.DataFrame(Xs, columns=[n.split("__", 1)[-1] for n in mdl[:-1].get_feature_names_out()])
contrib = booster.predict(Xs, pred_contrib=True); sv, ev = contrib[:, :-1], contrib[:, -1].mean()
codes = Xs.copy()
for c in codes.columns:
    if str(codes[c].dtype) == "category": codes[c] = codes[c].cat.codes
sv_df = pd.DataFrame(sv, columns=Xs.columns); ms = sv_df.abs().mean().sort_values(ascending=False)
plt.figure(figsize=(9, 6.5)); shap.summary_plot(sv, codes.values.astype(float), feature_names=[c.replace("_", " ") for c in Xs.columns], max_display=15, show=False)
fig = plt.gcf(); plt.title("SHAP: how each column pushes the score (log-odds)")
rep.fig(fig, "shap_beeswarm", f"Across {len(sv):,} exam people the largest average push on the score comes from {ms.index[0].replace('_', ' ')} (mean absolute SHAP {ms.iloc[0]:.2f}), then {ms.index[1].replace('_', ' ')} ({ms.iloc[1]:.2f}) and {ms.index[2].replace('_', ' ')} ({ms.iloc[2]:.2f}). Colour shows the column's value (category columns use their code order, so only the spread is readable for them).", SEC5)
fig, ax = plt.subplots(figsize=(8, 5.5)); t = ms.head(15); ax.barh([c.replace("_", " ") for c in t.index], t.values, color="#c0504d"); ax.invert_yaxis(); ax.set_xlabel("mean absolute SHAP value (log-odds)"); ax.set_title("SHAP importance (top 15)")
rep.fig(fig, "shap_importance", f"The top five columns by SHAP are {', '.join(c.replace('_', ' ') for c in ms.index[:5])}; together they carry {100*ms.head(5).sum()/ms.sum():.0f}% of all the average push.", SEC5)

# %%
common = pi.index.intersection(ms.index); rk = pd.DataFrame({"perm": pi[common].rank(ascending=False), "shap": ms[common].rank(ascending=False)}); rho = spearmanr(rk.perm, rk.shap).correlation
fig, ax = plt.subplots(figsize=(6.5, 6)); ax.scatter(rk.perm, rk.shap, s=25, color="#5c7c8a"); m_ = rk.max().max(); ax.plot([1, m_], [1, m_], "k--", lw=1)
for c in rk.sort_values("perm").head(6).index: ax.annotate(c.replace("_", " "), (rk.perm[c], rk.shap[c]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("rank by permutation importance"); ax.set_ylabel("rank by SHAP importance"); ax.set_title("Do the two methods agree?")
top5 = set(pi.index[:5]) & set(ms.index[:5])
rep.fig(fig, "permutation_vs_shap", f"The two rankings agree with a rank correlation of {rho:.2f}. {len(top5)} of the top five columns appear in both lists ({', '.join(c.replace('_', ' ') for c in top5) or 'none'}).", SEC5)
rep.result("permutation vs SHAP rank correlation", float(rho)); rep.result("top columns (SHAP)", ms.index[:5].tolist())
verdict("The two interpretation methods agree on the leading columns.", rho > 0.7 and len(top5) >= 3, f"rank correlation {rho:.2f}, {len(top5)} of the top five shared.")

# %%
num_top = [c for c in ms.index if c in ("age", "weeks_worked", "edu_rank", "capital_gains", "dividends", "wage_per_hour", "num_employer")][:3]
fig, ax = plt.subplots(1, len(num_top), figsize=(5 * len(num_top), 3.8))
ax = np.atleast_1d(ax)
for a, c in zip(ax, num_top):
    a.scatter(Xs[c], sv_df[c], s=6, alpha=.4, color="#4c78a8"); a.set_xlabel(c.replace("_", " ")); a.set_ylabel("SHAP value"); a.axhline(0, c="k", lw=.8); a.set_title(f"SHAP dependence: {c.replace('_', ' ')}")
c0 = num_top[0]; lo_, hi_ = Xs[c0].quantile(.1), Xs[c0].quantile(.9)
rep.fig(fig, "shap_dependence", f"For {c0.replace('_', ' ')} the average SHAP value is {sv_df[c0][Xs[c0] <= lo_].mean():+.2f} for the lowest tenth of values and {sv_df[c0][Xs[c0] >= hi_].mean():+.2f} for the highest tenth. Each dot is one person; the vertical spread at one x value shows other columns changing the effect.", SEC5)

# %%
def pdp(model, X, col, grid):
    out = []
    for v in grid:
        Xp = X.copy(); Xp[col] = v; out.append(model.predict_proba(Xp)[:, 1].mean())
    return np.array(out)
Q = S[ALL].head(3000 if not SMOKE else 1000); pcols = ["age", "weeks_worked", "edu_rank", "dividends"]; fig, ax = plt.subplots(1, 4, figsize=(17, 3.8)); eff = {}
for a, c in zip(ax, pcols):
    g = np.unique(np.quantile(Q[c], np.linspace(.02, .98, 18))); y_ = pdp(mdl, Q, c, g); a.plot(g, 100 * y_, "o-", color="#4c78a8"); a.set_xlabel(c.replace("_", " ")); a.set_ylabel("average predicted chance (%)"); a.set_title(f"Average effect of {c.replace('_', ' ')}"); eff[c] = (g[np.argmax(y_)], y_.max(), y_.min(), y_[0], y_[-1], g[0], g[-1])
    if c == "age":
        sub = Q.sample(40, random_state=0)
        for _, r in sub.iterrows():
            Xp = pd.concat([r.to_frame().T] * len(g)).reset_index(drop=True).astype(Q.dtypes.to_dict()); Xp[c] = g; a.plot(g, 100 * mdl.predict_proba(Xp)[:, 1], c="grey", alpha=.15, lw=.8)
        a.set_ylim(0, 100 * y_.max() * 4); a.text(.02, .96, "lines above the axis are cut off", transform=a.transAxes, fontsize=7, va="top", color="grey")   # keeps the average curve readable
rep.fig(fig, "partial_dependence", f"Setting everyone's age to a single value, the average predicted chance peaks at age {eff['age'][0]:.0f} ({100*eff['age'][1]:.1f}%) and is lowest at {100*eff['age'][2]:.1f}%. The grey lines on the age panel are 40 individual people, and they do not all share the average shape. Over the sweep, weeks worked moves the average chance from {100*eff['weeks_worked'][3]:.1f}% to {100*eff['weeks_worked'][4]:.1f}%, education rank from {100*eff['edu_rank'][3]:.1f}% to {100*eff['edu_rank'][4]:.1f}% and dividends from {100*eff['dividends'][3]:.1f}% to {100*eff['dividends'][4]:.1f}%.", SEC5)

# %%
wm = models["with"]; ages = S.age_band.values; Xm, Xf = S[ALL].copy(), S[ALL].copy(); Xm["sex"], Xf["sex"] = "Male", "Female"
pm, pf_ = wm.predict_proba(Xm)[:, 1], wm.predict_proba(Xf)[:, 1]
flip = pd.DataFrame({"band": ages, "all set to Male": pm, "all set to Female": pf_}).groupby("band").mean().reindex([a for a in AGE_LABELS if a in set(ages)])
fig, ax = plt.subplots(figsize=(8.5, 4)); x = np.arange(len(flip)); ax.bar(x - .2, 100 * flip["all set to Male"], .4, color="#4c78a8", label="everyone set to Male"); ax.bar(x + .2, 100 * flip["all set to Female"], .4, color="#e07b91", label="everyone set to Female")
ax.set_xticks(x); ax.set_xticklabels(flip.index); ax.set_ylabel("average predicted chance (%)"); ax.legend(frameon=False); ax.set_title("What-if: flip sex and keep every other answer")
dd = 100 * (flip["all set to Male"] - flip["all set to Female"]); wd = (pm - pf_)
rep.fig(fig, "flip_sex_whatif", f"In the model that sees sex, changing only that answer raises the average predicted chance by {100*wd.mean():.2f} points from female to male overall, and by up to {dd.max():.1f} points in the {dd.idxmax()} band. The model without sex cannot make this change, yet part 2 showed other columns still rebuild sex with AUC {cfg.get('proxy AUC sex = Male', float('nan')):.2f}.", SEC5)
rep.result("what-if flip female to male, average change (points)", float(100 * wd.mean()))

# %%
mw = sv_df.assign(sex=S.sex.head(len(sv_df)).values).groupby("sex").mean().T; gapf = (mw["Male"] - mw["Female"]).sort_values(key=abs, ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.barh([c.replace("_", " ") for c in gapf.index], gapf.values, color=["#4c78a8" if v > 0 else "#e07b91" for v in gapf.values]); ax.invert_yaxis(); ax.axvline(0, c="k", lw=.8); ax.set_xlabel("average SHAP value, men minus women (log-odds)"); ax.set_title("Which columns push men and women apart")
rep.fig(fig, "shap_by_sex", f"The columns that most separate the average push for men and women are {', '.join(c.replace('_', ' ') for c in gapf.index[:3])}. {gapf.index[0].replace('_', ' ')} differs by {gapf.iloc[0]:+.2f} log-odds between men and women on average.", SEC5)

# %% [markdown]
# ## What this exam says, and what it cannot say
# * The exam numbers above are one honest look at 99,762 people from 1994 and 1995. Wages and jobs have changed since, so the model describes those years.
# * The thresholds were chosen on out-of-fold training scores with fewer trees than the final model; they were not retuned on the exam.
# * Flagging people as high earners from census answers is an exercise. Using such a model to make decisions about individuals would need a much closer look at which of the gaps above are acceptable, and who decides.
# * The label is total person income cut at 50k. It is silent on hours, cost of living or household income.

# %%
print("figures so far:", rep.count())
