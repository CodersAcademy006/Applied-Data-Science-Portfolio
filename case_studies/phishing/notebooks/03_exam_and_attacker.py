# %% [markdown]
# # Phishing, part 3: the exam, and what an attacker can do about it
#
# Part 2 chose a model and a flag threshold using only the practice domains (80%). Now the locked 20% of domains is opened **once**. Then the question changes from "how good is it" to "how does it break":
# 1. **The exam**, priced in cost per 1,000 pages, with ranges from a bootstrap that re-draws whole domains.
# 2. **Where it is weak**: groups of pages with worse recall or more false alarms, and the individual mistakes.
# 3. **The attacker test.** A phishing author controls the address and the page, and can change some columns for almost nothing (add `www`, add a scam-free word, pad the address, remove a pop-up). I overwrite those columns on the exam phishing pages with the typical safe value and watch how many get caught. Then I retrain a hardened model on examples like that and see what it costs.
# 4. **Inside the model**: permutation importance and SHAP (two methods, so each can check the other), then partial dependence.
#
# **Why this order:** the exam number is only honest if nothing was tuned on those rows. The attacker test needs a finished model to attack. Interpretation comes last, since it explains the model that survived all of that.
#
# Glossary: **Bootstrap range** = redo the score on 200 random re-draws of the exam domains; the middle 95% of those scores shows how far luck could move it. **Permutation importance** = shuffle one column and see how much the score drops. **SHAP** = for each page, how far each column pushed the model's risk score above or below average. **Partial dependence** = average predicted risk as one column is moved across its range with everything else left alone.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, shap
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score, brier_score_loss
from scipy.stats import spearmanr
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, wilson, NJOBS, Results
from data import load, FEATS, FAMILIES, FAMILY_OF, CHEAP, SEED
from models import *
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
LEG, PHI, FAMC = "#5c7c8a", "#c0504d", {"URL text": "#5c7c8a", "Host name": "#7fa6a0", "Page content": "#c9a45c", "Outside lookups": "#c0504d"}
B = 60 if SMOKE else 200
d = load()
dev_i, exam_i = split_exam(d)
dev = d.iloc[dev_i].reset_index(drop=True); ex = d.iloc[exam_i].reset_index(drop=True)
assert not (set(dev.domain) & set(ex.domain))
Xd, yd, Xe, ye = dev[FEATS], dev.y, ex[FEATS], ex.y
NL, LR, NT = int(R["tuned leaves"]), float(R["tuned learning rate"]), int(R["tuned trees"])
THR = float(R["final threshold, tuned model (miss costs 10x)"]); THR_A = float(R["address-only threshold (miss costs 10x)"])
TINY = R["tiny model columns"].split(", ")
ADDR = FAMILIES["URL text"] + FAMILIES["Host name"]
DUMB = min(R["cost: flag everything"], R["cost: best one-line rule"])
print("smoke run" if SMOKE else "full run", "| dev", len(dev), "| exam", len(ex), "| threshold", round(THR, 3), "| tuned", NL, LR, NT)

# %% [markdown]
# ## 1. The exam (opened once)
# **Why one shot:** if I looked at the score, changed something and looked again, the exam would become another practice set. So: fit on all practice rows with the settings stored in part 2, score the exam rows at the stored threshold, write the numbers down.

# %%
final = lgbm(NJOBS, num_leaves=NL, learning_rate=LR, n_estimators=NT).fit(Xd, yd)
addr = lgbm(NJOBS, n_estimators=100, learning_rate=0.1).fit(Xd[ADDR], yd)
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.linear_model import LogisticRegression
tiny = make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(signed_log), StandardScaler(), LogisticRegression(max_iter=500, C=0.3)).fit(Xd[TINY], yd)
pe, pa, pt = final.predict_proba(Xe)[:, 1], addr.predict_proba(Xe[ADDR])[:, 1], tiny.predict_proba(Xe[TINY])[:, 1]
# the tiny model's threshold comes from practice folds only
fl = folds(dev, 3); p_t, _ = oof(make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(signed_log), StandardScaler(), LogisticRegression(max_iter=500, C=0.3)), Xd[TINY], yd, fl)
THR_T = best_threshold(yd, p_t)[0]
M = {"LightGBM, all 87 columns": (pe, THR), "LightGBM, address only": (pa, THR_A), "Logistic, 8 columns": (pt, THR_T)}
ev = pd.DataFrame({k: {"auc": roc_auc_score(ye, p_), "cost": cost_per_1000(ye, p_, t_), "recall": confusion(ye, p_, t_)[0] / max(ye.sum(), 1), "fpr": confusion(ye, p_, t_)[1] / max((1 - ye).sum(), 1)} for k, (p_, t_) in M.items()}).T
dumb_ex = {"flag everything": cost_per_1000(ye, np.ones(len(ye)), 0), "flag nothing": cost_per_1000(ye, np.zeros(len(ye)), 2)}
ev

# %%
dom_idx = pd.Series(np.arange(len(ex))).groupby(ex.domain.values).apply(np.array).tolist()
def boot(fn, n=B, seed=0):
    """Draw whole exam domains with replacement; return the 2.5% and 97.5% points of fn(rows)."""
    rng = np.random.RandomState(seed); out = []
    for _ in range(n):
        ii = np.concatenate([dom_idx[i] for i in rng.randint(0, len(dom_idx), len(dom_idx))])
        if ye.values[ii].min() == ye.values[ii].max(): continue
        out.append(fn(ii))
    return np.percentile(out, [2.5, 97.5]), np.array(out)
res_b = {}
for k, (p_, t_) in M.items():
    res_b[k] = {"auc": boot(lambda ii: roc_auc_score(ye.values[ii], p_[ii])), "cost": boot(lambda ii: cost_per_1000(ye.values[ii], p_[ii], t_))}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True, layout="constrained"); names = list(M); axs[0].invert_yaxis()
for ax, key, lab in ((axs[0], "auc", "AUC on the exam"), (axs[1], "cost", "cost per 1,000 on the exam")):
    v = ev[key].values; lo = [res_b[k][key][0][0] for k in names]; hi = [res_b[k][key][0][1] for k in names]
    ax.barh(names, v, xerr=[np.maximum(v - lo, 0), np.maximum(np.array(hi) - v, 0)], color=[PHI, "#c9a45c", LEG], capsize=3); ax.set_xlabel(lab)
    if key == "cost": ax.axvline(min(dumb_ex.values()), ls="--", c="k", lw=1); ax.text(min(dumb_ex.values()), 2.4, " flag everything", fontsize=8)
    else: ax.set_xlim(max(.5, min(lo) - .02), 1)
cvc = R["CV cost, tuned LightGBM"]; lo_c, hi_c = res_b["LightGBM, all 87 columns"]["cost"][0]
inside = lo_c <= cvc <= hi_c
verdict("the practice-fold cost lands inside the exam's bootstrap range", inside, f"practice folds said {cvc:.0f} per 1,000; the exam says {ev.cost.iloc[0]:.0f} (range {lo_c:.0f} to {hi_c:.0f}).")
rep.fig(fig, "exam_scores", f"Exam results with 95% bootstrap ranges over domains. The main model scores AUC {ev.auc.iloc[0]:.4f} and costs {ev.cost.iloc[0]:.0f} per 1,000 (range {lo_c:.0f} to {hi_c:.0f}); address-only costs {ev.cost.iloc[1]:.0f}; the 8-column logistic {ev.cost.iloc[2]:.0f}. Flagging everything costs {dumb_ex['flag everything']:.0f}.", "6. The exam")
R["EXAM AUC"] = float(ev.auc.iloc[0]); R["EXAM cost per 1,000"] = float(ev.cost.iloc[0]); R["EXAM cost range low"] = float(lo_c); R["EXAM cost range high"] = float(hi_c)
R["EXAM recall"] = float(ev.recall.iloc[0]); R["EXAM false alarm rate"] = float(ev.fpr.iloc[0]); R["EXAM cost, address only"] = float(ev.cost.iloc[1]); R["EXAM AUC, address only"] = float(ev.auc.iloc[1]); R["EXAM cost, 8-column logistic"] = float(ev.cost.iloc[2])
R["EXAM cost, flag everything"] = float(dumb_ex["flag everything"]); R["EXAM CV cost inside range"] = bool(inside)

# %%
sv = dumb_ex["flag everything"] - res_b["LightGBM, all 87 columns"]["cost"][1]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.hist(sv, bins=30, color=LEG); ax.axvline(0, c="k", lw=1); ax.set_xlabel("cost saved per 1,000 pages versus flagging everything (one bootstrap draw each)"); ax.set_ylabel("draws")
rep.fig(fig, "bootstrap_saving", f"Across {len(sv)} re-draws of the exam domains the saving over flag-everything ranges from {sv.min():.0f} to {sv.max():.0f} per 1,000 (median {np.median(sv):.0f}); it is above zero in {(sv > 0).mean():.0%} of draws.", "6. The exam")

# %%
fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.2))
for k, c in zip(names, [PHI, "#c9a45c", LEG]):
    f_, t_, _ = roc_curve(ye, M[k][0]); axs[0].plot(f_, t_, color=c, label=f"{k} (AUC {ev.loc[k,'auc']:.3f})")
    pr, rc, _ = precision_recall_curve(ye, M[k][0]); axs[1].plot(rc, pr, color=c)
    axs[0].scatter(ev.loc[k, "fpr"], ev.loc[k, "recall"], color=c, edgecolor="k", zorder=3)
axs[0].set_xlabel("false alarm rate"); axs[0].set_ylabel("share of phishing caught"); axs[0].legend(fontsize=7, loc="lower right"); axs[1].set_xlabel("recall"); axs[1].set_ylabel("precision (at the file's 50% mix)")
rep.fig(fig, "exam_roc_pr", f"Exam ROC (left) and precision-recall (right). Dots show the stored threshold of each model. The main model catches {ev.recall.iloc[0]:.1%} of phishing at a false alarm rate of {ev.fpr.iloc[0]:.1%}.", "6. The exam")

# %%
g, cc = cost_curve(ye, pe); t_best = float(g[int(np.argmin(cc))])
fig, ax = plt.subplots(figsize=(7.2, 4))
ax.plot(g, cc, color=PHI); ax.axvline(THR, c=LEG, ls="--", lw=1.5, label=f"threshold from practice folds: {THR:.2f}"); ax.axvline(t_best, c="k", ls=":", lw=1.5, label=f"best on the exam itself: {t_best:.2f}")
ax.set_xlabel("threshold"); ax.set_ylabel("cost per 1,000 pages"); ax.set_ylim(0, min(cc.max(), dumb_ex["flag everything"] * 2.5)); ax.legend(fontsize=8)
regret = cost_per_1000(ye, pe, THR) - cc.min()
rep.fig(fig, "exam_cost_curve", f"On the exam, the practice-chosen threshold {THR:.2f} costs {cost_per_1000(ye, pe, THR):.0f}; the best possible threshold on exam rows ({t_best:.2f}, not usable in real life) would cost {cc.min():.0f}. The regret from choosing on practice folds is {regret:.1f} per 1,000.", "6. The exam")
R["EXAM threshold regret"] = float(regret)

# %%
tp, fp, fn, tn = confusion(ye, pe, THR)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
sns.heatmap(np.array([[tn, fp], [fn, tp]]), annot=True, fmt=",", cmap="Blues", cbar=False, ax=axs[0], xticklabels=["not flagged", "flagged"], yticklabels=["safe", "phishing"])
bins = np.linspace(0, 1, 41)
axs[1].hist(pe[ye == 0], bins=bins, alpha=.65, color=LEG, label="safe"); axs[1].hist(pe[ye == 1], bins=bins, alpha=.65, color=PHI, label="phishing"); axs[1].set_yscale("log"); axs[1].axvline(THR, c="k", ls="--"); axs[1].set_xlabel("model score"); axs[1].legend(fontsize=8)
rep.fig(fig, "exam_confusion_scores", f"Exam at threshold {THR:.2f}: {tp:,} phish caught, {fn:,} missed, {fp:,} safe pages flagged, {tn:,} passed. The score histogram (log counts) shows how many pages sit in the grey zone near the dashed line.", "6. The exam")

# %%
rows = []
for pv in [0.5, 0.1, 0.01, 0.001]:
    tpr, fpr = tp / (tp + fn), fp / (fp + tn); rows.append({"prev": pv, "precision": precision_at_prev(tpr, fpr, pv), "per_1000": 1000 * (pv * tpr)})
pp = pd.DataFrame(rows).set_index("prev")
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar([f"{i:.1%}" for i in pp.index], 100 * pp.precision, color=PHI); ax.set_xlabel("share of pages that are phishing"); ax.set_ylabel("flagged pages that are really phishing (%)")
for i, v in enumerate(pp.precision): ax.text(i, 100 * v, f"{100*v:.0f}%", ha="center", va="bottom")
rep.fig(fig, "exam_precision_by_prevalence", f"Same exam recall ({tp/(tp+fn):.1%}) and false alarm rate ({fp/(fp+tn):.1%}), re-weighted to other phishing shares: precision falls from {100*pp.precision.iloc[0]:.0f}% at 50% to {100*pp.precision.iloc[2]:.0f}% at 1 in 100 and {100*pp.precision.iloc[3]:.0f}% at 1 in 1,000.", "6. The exam")
R["EXAM precision at 1% phishing share"] = float(pp.precision.iloc[2])

# %%
fr, mp = calibration_curve(ye, pe, n_bins=10, strategy="quantile")
fig, ax = plt.subplots(figsize=(4.8, 4.4))
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.plot(mp, fr, marker="o", color=PHI); ax.set_xlabel("predicted probability"); ax.set_ylabel("share that is phishing")
br = brier_score_loss(ye, pe)
rep.fig(fig, "exam_calibration", f"When the model says {mp[-1]:.0%}, {fr[-1]:.0%} of those exam pages are phishing; at {mp[0]:.0%} the share is {fr[0]:.0%}. Scores bunch at the two ends, so only {len(mp)} points could be drawn and the middle ones sit above the line (the model is a little cautious there). Brier score (average squared miss of the probability) is {br:.4f}; always guessing the base rate gives {ye.mean()*(1-ye.mean()):.4f}.", "6. The exam")
R["EXAM Brier"] = float(br)

# %% [markdown]
# ## 2. Where is it weak?
# **Guess 1:** recall drops on pages that look like safe ones: https pages and pages on the common `.com` domain, and on brand-new pages whose lookups are all zero. **Guess 2:** the false alarm rate is highest for small obscure safe sites (part 1 said the safe pages in this file are mostly popular).

# %%
def grp(mask, name):
    m = mask.values; yy = ye.values[m]; ff = pe[m] >= THR
    return {"group": name, "n": int(m.sum()), "phish": int(yy.sum()), "safe": int((1 - yy).sum()), "tp": int((ff & (yy == 1)).sum()), "fp": int((ff & (yy == 0)).sum())}
G = [("https", ex.scheme == "https"), ("http", ex.scheme == "http"), (".com", ex.tld == "com"), ("other TLD", ex.tld != "com"), ("URL under 40 chars", ex.length_url < 40), ("URL 40-80", (ex.length_url >= 40) & (ex.length_url < 80)), ("URL over 80", ex.length_url >= 80),
     ("page_rank 0-1", ex.page_rank <= 1), ("page_rank 2-3", ex.page_rank.between(2, 3)), ("page_rank 4+", ex.page_rank >= 4), ("domain age unknown (<0)", ex.domain_age < 0), ("domain under 1 year", ex.domain_age.between(0, 364)), ("domain 1 year +", ex.domain_age >= 365),
     ("domain seen once", ex.domain.map(ex.domain.value_counts()) == 1), ("domain seen 5+ times", ex.domain.map(ex.domain.value_counts()) >= 5)]
gt = pd.DataFrame([grp(m, n) for n, m in G]).set_index("group")
gt["recall"] = gt.tp / gt.phish.clip(lower=1); gt["fpr"] = gt.fp / gt.safe.clip(lower=1)
lo, hi = wilson(gt.tp, gt.phish); gt["r_lo"], gt["r_hi"] = lo, hi; lo, hi = wilson(gt.fp, gt.safe); gt["f_lo"], gt["f_hi"] = lo, hi
gt = gt[(gt.phish >= 5) | (gt.safe >= 5)]
fig, ax = plt.subplots(figsize=(8, 5.2))
t_ = gt[gt.phish >= 5]
ax.barh([f"{i} (n={int(r)})" for i, r in zip(t_.index, t_.phish)], 100 * t_.recall, xerr=np.clip([100 * (t_.recall - t_.r_lo), 100 * (t_.r_hi - t_.recall)], 0, None), color=PHI, capsize=2); ax.invert_yaxis(); ax.axvline(100 * ev.recall.iloc[0], ls="--", c="k", lw=1); ax.set_xlabel("recall: share of phishing pages caught (%)  (n = phishing pages in group)")
weak = t_.recall.idxmin()
rep.fig(fig, "subgroup_recall", f"Recall by group with 95% ranges (dashed: overall {100*ev.recall.iloc[0]:.1f}%). The weakest group is '{weak}' at {100*t_.recall.min():.0f}% on {int(t_.phish[weak])} phishing pages. Groups with fewer than 5 phishing pages are left out.", "7. Weak spots and mistakes")
R["weakest recall group"] = weak; R["weakest recall group value"] = float(t_.recall.min())

# %%
t_ = gt[gt.safe >= 5]
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.barh([f"{i} (n={int(r)})" for i, r in zip(t_.index, t_.safe)], 100 * t_.fpr, xerr=np.clip([100 * (t_.fpr - t_.f_lo), 100 * (t_.f_hi - t_.fpr)], 0, None), color=LEG, capsize=2); ax.invert_yaxis(); ax.axvline(100 * ev.fpr.iloc[0], ls="--", c="k", lw=1); ax.set_xlabel("false alarm rate: share of safe pages flagged (%)  (n = safe pages in group)")
hot = t_.fpr.idxmax(); obs = t_.loc["page_rank 0-1", "fpr"] if "page_rank 0-1" in t_.index else np.nan
verdict("false alarms concentrate on obscure safe sites", hot in ("page_rank 0-1", "domain age unknown (<0)", "domain under 1 year") or obs > 2 * ev.fpr.iloc[0], f"the highest false alarm rate is '{hot}' at {100*t_.fpr.max():.0f}% (overall {100*ev.fpr.iloc[0]:.1f}%); safe pages with page_rank 0-1: {100*obs:.0f}%.")
rep.fig(fig, "subgroup_fpr", f"False alarm rate by group (dashed: overall {100*ev.fpr.iloc[0]:.1f}%). Highest: '{hot}' at {100*t_.fpr.max():.0f}%. Safe sites that look obscure (page_rank 0-1) are flagged {100*obs:.0f}% of the time.", "7. Weak spots and mistakes")
R["false alarm rate, obscure safe pages"] = float(obs)

# %%
fn_i = np.where((ye.values == 1) & (pe < THR))[0]; fp_i = np.where((ye.values == 0) & (pe >= THR))[0]
show = pd.concat([ex.iloc[fn_i].assign(kind="missed phish", score=pe[fn_i]).sort_values("score").head(6), ex.iloc[fp_i].assign(kind="false alarm", score=pe[fp_i]).sort_values("score", ascending=False).head(6)])
fig, ax = plt.subplots(figsize=(12, 3.6)); ax.axis("off")
tb = ax.table(cellText=[[r.kind, f"{r.score:.2f}", r.url[:70]] for r in show.itertuples()], colLabels=["mistake", "score", "address (first 70 characters)"], loc="center", cellLoc="left", colWidths=[.12, .07, .81])
tb.auto_set_font_size(False); tb.set_fontsize(7.5); tb.scale(1, 1.3)
rep.fig(fig, "worst_mistakes", f"The {min(6, len(fn_i))} lowest-scored missed phish and the {min(6, len(fp_i))} highest-scored false alarms, with their addresses. There are {len(fn_i)} missed phish and {len(fp_i)} false alarms in total on the exam.", "7. Weak spots and mistakes")

# %%
Z_ = (Xe - Xd.mean()) / Xd.std().replace(0, 1)
caught = np.where((ye.values == 1) & (pe >= THR))[0]
diff = (Z_.iloc[fn_i].median() - Z_.iloc[caught].median()) if len(fn_i) and len(caught) else pd.Series(0., index=FEATS)
top = diff.abs().sort_values(ascending=False).head(12).index; diff = diff[top].iloc[::-1]
fig, ax = plt.subplots(figsize=(7.2, 4.4))
ax.barh(diff.index, diff.values, color=[FAMC[FAMILY_OF[c]] for c in diff.index]); ax.axvline(0, c="k", lw=1); ax.set_xlabel("median of missed phish minus median of caught phish (standard deviations)")
rep.fig(fig, "missed_vs_caught_profile", f"How missed phish differ from caught ones. The biggest gap is {diff.abs().idxmax()} ({diff[diff.abs().idxmax()]:+.2f} standard deviations); {sum(FAMILY_OF[c]=='Outside lookups' for c in diff.index)} of the 12 columns shown are lookups.", "7. Weak spots and mistakes")

# %%
dc = ex.domain.value_counts()
if len(fn_i):
    fd = ex.domain.iloc[fn_i].value_counts()
    fig, ax = plt.subplots(figsize=(6.5, 3.6)); t_ = fd.head(10).iloc[::-1]
    ax.barh(t_.index, t_.values, color=PHI); ax.set_xlabel("missed phish")
    rep.fig(fig, "missed_by_domain", f"Missed phish by registered domain: {fd.index[0]} alone accounts for {fd.iloc[0]} of {len(fn_i)} misses ({fd.iloc[0]/len(fn_i):.0%}); {len(fd)} domains share all the misses.", "7. Weak spots and mistakes")
else:
    print("no missed phish on this exam sample")

# %% [markdown]
# ## 3. The attacker test
# **Setting.** An attacker who owns the page and the address can change the columns in `CHEAP` (address shape, a few page tricks) almost for free. Outside lookups (domain age, search-engine index, page rank, traffic) are much harder to fake: they need a real, aged, linked site. For every exam phishing page I overwrite the chosen columns with the median value of safe pages from the practice set, keep the threshold, and count how many are still caught. The other columns are left as they are, so this is an approximation: a real edit would also move related columns.
# **Guess 3:** overwriting all cheap columns together drops recall by a lot more than any single column does. **Guess 4:** faking the lookups would be far more damaging than the cheap edits.

# %%
leg_med = Xd[yd == 0].median()
Pe = Xe[ye == 1]
def attacked(model, cols, cols_model=None, X_=Pe):
    Xa = X_.copy(); Xa[cols] = leg_med[cols].values; c = cols_model or list(Xa.columns)
    return model.predict_proba(Xa[c])[:, 1]
rec0 = (pe[ye.values == 1] >= THR).mean()
single = {c: (attacked(final, [c]) >= THR).mean() for c in CHEAP}
sing = pd.Series(single).sort_values()
fig, ax = plt.subplots(figsize=(7, 5.2)); s_ = sing.iloc[::-1]
ax.barh(s_.index, 100 * (rec0 - s_.values), color=LEG); ax.set_xlabel("drop in recall when only this column is overwritten (points)")
rep.fig(fig, "attack_single_column", f"Overwriting one cheap column at a time. The most damaging is {sing.index[0]}, which takes recall from {100*rec0:.1f}% to {100*sing.iloc[0]:.1f}%; the median column costs {100*(rec0-sing.median()):.2f} points.", "8. The attacker test")

# %%
chosen, order, curve = [], [], [rec0]
left = list(CHEAP)
while left and len(chosen) < (8 if SMOKE else len(CHEAP)):
    best_c = min(left, key=lambda c: (attacked(final, chosen + [c]) >= THR).mean()); chosen.append(best_c); left.remove(best_c)
    curve.append((attacked(final, chosen) >= THR).mean())
all_cheap = (attacked(final, list(CHEAP)) >= THR).mean()
verdict("overwriting all cheap columns together is much worse than the worst single column", rec0 - all_cheap > 2 * (rec0 - sing.iloc[0]), f"worst single column: recall {100*sing.iloc[0]:.1f}%; all {len(CHEAP)} together: {100*all_cheap:.1f}% (from {100*rec0:.1f}% clean).")
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(range(len(curve)), 100 * np.array(curve), marker="o", color=PHI); ax.set_xlabel("number of cheap columns the attacker overwrites (best order first)"); ax.set_ylabel("phishing pages still caught (%)")
for i in (1, 3, 5): 
    if i < len(curve): ax.annotate(chosen[i - 1], (i, 100 * curve[i]), fontsize=7, xytext=(4, 6), textcoords="offset points")
rep.fig(fig, "attack_greedy_curve", f"An attacker who picks the most useful columns first. After 3 columns ({', '.join(chosen[:3])}) recall is {100*curve[3]:.1f}%; after {len(curve)-1} columns {100*curve[-1]:.1f}%. This is the worst case, since the order was chosen with exam labels.", "8. The attacker test")
R["recall clean"] = float(rec0); R["recall after all cheap columns overwritten"] = float(all_cheap); R["recall after worst 3 cheap columns"] = float(curve[3])

# %%
look4 = ["google_index", "page_rank", "web_traffic", "domain_age"]
sc = {"clean": rec0, "all cheap columns": all_cheap, "the 4 lookups google_index, page_rank, web_traffic, domain_age": (attacked(final, look4) >= THR).mean(), "cheap columns + 4 lookups": (attacked(final, list(CHEAP) + look4) >= THR).mean(),
      "page-content columns": (attacked(final, FAMILIES["Page content"]) >= THR).mean()}
verdict("faking the lookups would be far more damaging than the cheap edits", sc["the 4 lookups google_index, page_rank, web_traffic, domain_age"] < all_cheap, f"recall {100*sc['the 4 lookups google_index, page_rank, web_traffic, domain_age']:.1f}% after the four lookups are overwritten, against {100*all_cheap:.1f}% after all cheap columns.")
fig, ax = plt.subplots(figsize=(8, 3.4)); k_ = list(sc)
ax.barh(k_, [100 * v for v in sc.values()], color=[LEG, "#c9a45c", PHI, PHI, "#c9a45c"]); ax.invert_yaxis(); ax.set_xlabel("phishing pages still caught (%)")
for i, v in enumerate(sc.values()): ax.text(100 * v, i, f" {100*v:.1f}%", va="center", fontsize=8)
rep.fig(fig, "attack_scenarios", f"Recall under five attacks. The lookups are costly to fake, so the bars that overwrite them show what a well-resourced attacker could do: four lookup columns alone take recall to {100*sc['the 4 lookups google_index, page_rank, web_traffic, domain_age']:.1f}%.", "8. The attacker test")
R["recall after 4 lookups overwritten"] = float(sc["the 4 lookups google_index, page_rank, web_traffic, domain_age"])

# %%
atk_cols = list(CHEAP)
def recall_under(model, cols_model, att=True, thr=THR):
    return (attacked(model, atk_cols if att else [], cols_model) >= thr).mean()
cmp = {"LightGBM, 87 columns": (final, FEATS, THR), "LightGBM, address only": (addr, ADDR, THR_A), "Logistic, 8 columns": (tiny, TINY, THR_T)}
cr = pd.DataFrame({k: {"clean": (m.predict_proba(Pe[c])[:, 1] >= t_).mean(), "attacked": (attacked(m, [a for a in atk_cols if a in c], c) >= t_).mean()} for k, (m, c, t_) in cmp.items()}).T
fig, ax = plt.subplots(figsize=(7.5, 3.4)); x = np.arange(len(cr))
ax.bar(x - .2, 100 * cr.clean, .4, color=LEG, label="clean pages"); ax.bar(x + .2, 100 * cr.attacked, .4, color=PHI, label="after cheap edits"); ax.set_xticks(x, cr.index, fontsize=8); ax.set_ylabel("recall (%)"); ax.legend(fontsize=8)
rep.fig(fig, "attack_by_model", f"The same cheap edits against three models. Recall falls from {100*cr.clean.iloc[0]:.1f}% to {100*cr.attacked.iloc[0]:.1f}% (all columns), {100*cr.clean.iloc[1]:.1f}% to {100*cr.attacked.iloc[1]:.1f}% (address only) and {100*cr.clean.iloc[2]:.1f}% to {100*cr.attacked.iloc[2]:.1f}% (8-column logistic). Only cheap columns present in each model are changed.", "8. The attacker test")

# %% [markdown]
# **Hardening.** I add attacked copies of the practice phishing rows (each cheap column overwritten with probability one half) to the training set, refit, and pick the threshold again from practice folds. **Guess 5:** this restores much of the recall under attack and costs only a little on clean pages.

# %%
rng = np.random.RandomState(SEED)
def augment(X_, y_):
    Pp = X_[y_ == 1].copy(); mask = rng.rand(len(Pp), len(CHEAP)) < .5
    for j, c in enumerate(CHEAP): Pp.loc[mask[:, j], c] = leg_med[c]
    return pd.concat([X_, Pp], ignore_index=True), pd.concat([y_, pd.Series(np.ones(len(Pp), int))], ignore_index=True)
def mk(): return lgbm(NJOBS, num_leaves=NL, learning_rate=LR, n_estimators=NT)
ph = np.zeros(len(yd))
for a, b in fl:
    Xa_, ya_ = augment(Xd.iloc[a].reset_index(drop=True), yd.iloc[a].reset_index(drop=True)); ph[b] = mk().fit(Xa_, ya_).predict_proba(Xd.iloc[b])[:, 1]
THR_H = best_threshold(yd, ph)[0]
Xa_, ya_ = augment(Xd.reset_index(drop=True), yd.reset_index(drop=True)); hard = mk().fit(Xa_, ya_)
Xe_att = Xe.copy(); Xe_att.loc[ye.values == 1, CHEAP] = leg_med[CHEAP].values
pc, pat = hard.predict_proba(Xe)[:, 1], hard.predict_proba(Xe_att)[:, 1]; po, poa = pe, final.predict_proba(Xe_att)[:, 1]
tab = pd.DataFrame({"original": {"clean cost": cost_per_1000(ye, po, THR), "attacked cost": cost_per_1000(ye, poa, THR), "clean recall": (po[ye.values == 1] >= THR).mean(), "attacked recall": (poa[ye.values == 1] >= THR).mean()},
                    "hardened": {"clean cost": cost_per_1000(ye, pc, THR_H), "attacked cost": cost_per_1000(ye, pat, THR_H), "clean recall": (pc[ye.values == 1] >= THR_H).mean(), "attacked recall": (pat[ye.values == 1] >= THR_H).mean()}})
verdict("hardening restores much of the recall and costs little on clean pages", tab.loc["attacked recall", "hardened"] > tab.loc["attacked recall", "original"] + .5 * (tab.loc["clean recall", "original"] - tab.loc["attacked recall", "original"]) and tab.loc["clean cost", "hardened"] < 1.3 * tab.loc["clean cost", "original"],
        f"attacked recall {100*tab.loc['attacked recall','original']:.1f}% -> {100*tab.loc['attacked recall','hardened']:.1f}%; clean cost {tab.loc['clean cost','original']:.0f} -> {tab.loc['clean cost','hardened']:.0f} per 1,000; attacked cost {tab.loc['attacked cost','original']:.0f} -> {tab.loc['attacked cost','hardened']:.0f}.")
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.6)); x = np.arange(2)
axs[0].bar(x - .2, tab.loc[["clean cost", "attacked cost"], "original"], .4, color=LEG, label="original"); axs[0].bar(x + .2, tab.loc[["clean cost", "attacked cost"], "hardened"], .4, color=PHI, label="hardened"); axs[0].set_xticks(x, ["clean exam", "attacked exam"]); axs[0].set_ylabel("cost per 1,000"); axs[0].legend(fontsize=8)
axs[1].bar(x - .2, 100 * tab.loc[["clean recall", "attacked recall"], "original"], .4, color=LEG); axs[1].bar(x + .2, 100 * tab.loc[["clean recall", "attacked recall"], "hardened"], .4, color=PHI); axs[1].set_xticks(x, ["clean exam", "attacked exam"]); axs[1].set_ylabel("recall (%)")
rep.fig(fig, "hardening_effect", f"Original against hardened model. Under attack, cost goes {tab.loc['attacked cost','original']:.0f} to {tab.loc['attacked cost','hardened']:.0f} and recall {100*tab.loc['attacked recall','original']:.1f}% to {100*tab.loc['attacked recall','hardened']:.1f}%. On clean pages cost goes {tab.loc['clean cost','original']:.0f} to {tab.loc['clean cost','hardened']:.0f}. Read the hardened bars with care: the attack writes the same safe-page median into every edited column, so a model trained on attacked copies can learn that exact fingerprint. A perfect hardened recall shows the model spotted this particular attack. It says little about an attacker who edits with varied values.", "8. The attacker test")
for k in tab.index: R[f"hardening: {k}, original"] = float(tab.loc[k, "original"]); R[f"hardening: {k}, hardened"] = float(tab.loc[k, "hardened"])
tab.round(3)

# %% [markdown]
# ## 4. Inside the model: two methods
# **Guess 6:** permutation importance and SHAP agree on the top five columns, and the lookups lead both lists.

# %%
rs = np.random.RandomState(0); sub = rs.choice(len(ex), min(len(ex), 600 if SMOKE else 2000), replace=False)
with stage("permutation", 300):
    pi = permutation_importance(final, Xe.iloc[sub], ye.iloc[sub], scoring="roc_auc", n_repeats=3 if SMOKE else 5, random_state=0, n_jobs=1)
pim = pd.Series(pi.importances_mean, index=FEATS).sort_values(ascending=False); pis = pd.Series(pi.importances_std, index=FEATS)
t_ = pim.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.2, 5.6))
ax.barh(t_.index, t_.values, xerr=pis[t_.index].values, color=[FAMC[FAMILY_OF[c]] for c in t_.index], capsize=2); ax.set_xlabel("drop in exam AUC when the column is shuffled")
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=v, label=k) for k, v in FAMC.items()], fontsize=8, loc="lower right")
rep.fig(fig, "permutation_importance", f"Shuffling {pim.index[0]} costs {pim.iloc[0]:.4f} AUC, the most of any column; the next are {pim.index[1]} and {pim.index[2]}. {int((pim > 0.001).sum())} columns cost more than 0.001 AUC when shuffled, so most columns carry little on their own (many copy each other, see part 1).", "9. Looking inside")
R["top permutation column"] = pim.index[0]

# %%
fam_drop = {}
for f, cols in FAMILIES.items():
    Xs = Xe.iloc[sub].copy(); Xs[cols] = Xs[cols].sample(frac=1, random_state=1).values; fam_drop[f] = roc_auc_score(ye.iloc[sub], final.predict_proba(Xs)[:, 1])
base_auc = roc_auc_score(ye.iloc[sub], final.predict_proba(Xe.iloc[sub])[:, 1]); fd = pd.Series(fam_drop).rsub(base_auc)
fig, ax = plt.subplots(figsize=(6.5, 3)); ax.barh(fd.index, fd.values, color=[FAMC[f] for f in fd.index]); ax.invert_yaxis(); ax.set_xlabel("drop in exam AUC when the whole family is shuffled together")
rep.fig(fig, "family_permutation", f"Shuffling a whole family at once: {', '.join(f'{k} {v:.3f}' for k, v in fd.items())}. This answers a different question from single columns, because correlated columns hide each other when shuffled one at a time.", "9. Looking inside")

# %%
bg = Xd.sample(min(500, len(Xd)), random_state=0); Xs = Xe.iloc[sub[:600 if SMOKE else 2000]]
with stage("shap", 300):
    ex_ = shap.TreeExplainer(final); sv_ = ex_.shap_values(Xs)
sv_ = sv_[1] if isinstance(sv_, list) else (sv_[..., 1] if np.ndim(sv_) == 3 else sv_)
sa = pd.Series(np.abs(sv_).mean(0), index=FEATS).sort_values(ascending=False)
t_ = sa.head(20).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.2, 5.6)); ax.barh(t_.index, t_.values, color=[FAMC[FAMILY_OF[c]] for c in t_.index]); ax.set_xlabel("average size of the push on the risk score (SHAP, log-odds)")
rep.fig(fig, "shap_bar", f"On {len(Xs):,} exam pages the biggest average push comes from {sa.index[0]} ({sa.iloc[0]:.2f}), then {sa.index[1]} ({sa.iloc[1]:.2f}) and {sa.index[2]} ({sa.iloc[2]:.2f}). Units are log-odds, the scale the boosted model adds up on.", "9. Looking inside")
top5s, top5p = set(sa.index[:5]), set(pim.index[:5]); agree = len(top5s & top5p)
verdict("permutation importance and SHAP agree on the top five", agree >= 4, f"{agree} of the top 5 are shared. SHAP top five: {', '.join(sa.index[:5])}. Permutation top five: {', '.join(pim.index[:5])}. Lookups in the SHAP top 5: {sum(FAMILY_OF[c]=='Outside lookups' for c in sa.index[:5])}.")
R["top-5 overlap, permutation vs SHAP"] = agree

# %%
shap.summary_plot(sv_, Xs, max_display=15, show=False, plot_size=(8, 6)); fg = plt.gcf()
rep.fig(fg, "shap_beeswarm", f"Each dot is one exam page; colour is the column's value (red high, blue low) and position is the push on the risk score. For {sa.index[0]}, high values push {'toward phishing' if np.corrcoef(Xs[sa.index[0]], sv_[:, FEATS.index(sa.index[0])])[0,1] > 0 else 'toward safe'} (correlation {np.corrcoef(Xs[sa.index[0]], sv_[:, FEATS.index(sa.index[0])])[0,1]:+.2f}).", "9. Looking inside")

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, c in zip(axs, sa.index[:3]):
    j = FEATS.index(c); ax.scatter(Xs[c], sv_[:, j], s=6, alpha=.4, color=PHI); ax.axhline(0, c="k", lw=1); ax.set_xlabel(c); ax.set_ylabel("SHAP push")
    if Xs[c].max() > 100 * max(Xs[c].median(), 1): ax.set_xscale("symlog")
rep.fig(fig, "shap_dependence", f"SHAP push against value for the top three columns ({', '.join(sa.index[:3])}). A step shape means the model reads the column as a switch; a slope means it reads the size.", "9. Looking inside")

# %%
rk = pd.DataFrame({"perm": pim.rank(ascending=False), "shap": sa.rank(ascending=False)}); rho = spearmanr(rk.perm, rk.shap)[0]
fig, ax = plt.subplots(figsize=(5.2, 5)); ax.scatter(rk.perm, rk.shap, s=14, color=LEG); ax.plot([1, 87], [1, 87], "k--", lw=1); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("rank by permutation importance"); ax.set_ylabel("rank by SHAP")
for c in list(sa.index[:4]): ax.annotate(c, (rk.perm[c], rk.shap[c]), fontsize=7)
rep.fig(fig, "perm_vs_shap_rank", f"Ranks from the two methods have a rank correlation of {rho:+.2f} over all 87 columns. Points far from the dashed line are columns on which the methods disagree. Columns with near-copies in the table can rank differently under the two methods.", "9. Looking inside")
R["rank correlation, permutation vs SHAP"] = float(rho)

# %%
pd_cols = list(sa.index[:6])
def grid_of(x, n=20):
    """Grid of values for one column: its 2nd to 98th percentile, at most n distinct points."""
    g = np.unique(np.quantile(x, np.linspace(.02, .98, n)))
    return g if len(g) > 1 else np.array([x.min(), x.max() + 1e-9])

def pdp_curve(model, X, col, g):
    """Average predicted risk when every page in X has `col` set to each grid value (done by hand, so it works on any scikit-learn version)."""
    return np.array([model.predict_proba(X.assign(**{col: v}))[:, 1].mean() for v in g])
_Xp = Xe.astype(float).iloc[sub[:800]]
fig, axs = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
for ax_, c_ in zip(axs.ravel(), pd_cols):
    g_ = grid_of(_Xp[c_].values); ax_.plot(g_, pdp_curve(final, _Xp, c_, g_), color=PHI); ax_.set_xlabel(c_)
axs[0, 0].set_ylabel("average predicted risk"); axs[1, 0].set_ylabel("average predicted risk")
rep.fig(fig, "partial_dependence", f"Average predicted risk as each of the top six columns ({', '.join(pd_cols)}) moves across its range.", "9. Looking inside")

# %%
fig, ax = plt.subplots(figsize=(6, 4.2))
_Xi = Xe.astype(float).iloc[sub[:400]].reset_index(drop=True); _rs = np.random.RandomState(0)
_rows = _rs.choice(len(_Xi), min(60, len(_Xi)), replace=False); _g = grid_of(_Xi[pd_cols[0]].values)
ax.plot(_g, np.array([final.predict_proba(_Xi.iloc[_rows].assign(**{pd_cols[0]: v}))[:, 1] for v in _g]), color="#9db4c0", alpha=.4)
ax.plot(_g, pdp_curve(final, _Xi, pd_cols[0], _g), color=PHI, lw=3); ax.set_xlabel(pd_cols[0]); ax.set_ylabel("predicted risk")
rep.fig(fig, "ice_top_column", f"Grey lines: predicted risk for 60 individual pages as {pd_cols[0]} changes. Red: their average. Lines that cross or fan out mean the column acts differently from page to page, which the average alone would hide.", "9. Looking inside")

# %%
fig, ax = plt.subplots(figsize=(5.8, 4.6))
_Xq = Xe.astype(float).iloc[sub[:500]]; _g0, _g1 = grid_of(_Xq[pd_cols[0]].values, 15), grid_of(_Xq[pd_cols[1]].values, 15)
_Z = np.array([[final.predict_proba(_Xq.assign(**{pd_cols[0]: a, pd_cols[1]: b}))[:, 1].mean() for a in _g0] for b in _g1])
_im = ax.contourf(_g0, _g1, _Z, levels=12, cmap="viridis"); fig.colorbar(_im, ax=ax, label="average predicted risk"); ax.set_xlabel(pd_cols[0]); ax.set_ylabel(pd_cols[1])
rep.fig(fig, "partial_dependence_pair", f"Predicted risk over the two strongest columns together ({pd_cols[0]} and {pd_cols[1]}). Colour shows the risk; where bands run diagonally the two columns act together.", "9. Looking inside")

# %% [markdown]
# ## 5. Limits and what did not work
# * **Collection effect.** Part 1 showed that the safe pages look like a popularity list. The exam comes from the same list, so it cannot say how the model treats small honest sites. The false alarm figures for obscure pages hint at the problem.
# * **Phishing share.** The file is about half phishing. The exam figures at 1 in 100 are re-weighted, not measured.
# * **Miss cost.** The 10-to-1 miss cost is an assumption. The cost curves in part 2 show the answer for other values.
# * **The attacker test is an approximation.** Overwriting columns with safe-page medians ignores that a real edit also moves related columns, and the greedy order was chosen with exam labels, so it is a worst case.
# * **Time.** The data is a snapshot from one period. Phishing kits change, so this exam says nothing about next year's pages.
# * **Domain key.** Registered domain is a rough grouping for shared hosting sites.
rep.result("nb03 figures cumulative", rep.count())
