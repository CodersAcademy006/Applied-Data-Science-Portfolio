# %% [markdown]
# # Hotel cancellations, part 3: the final exam, drift, costs and what the model learned
#
# Part 2 picked the model with the practice data only (arrivals up to the end of 2016). Now I open the **exam**: every booking that arrives in 2017 (January to August). It is opened **once**: I fit on the practice data, predict the exam, write the numbers down, and do not change the model afterwards.
#
# **Why this order.** The exam score is only honest if nothing was tuned against those rows. Then I check where the model is weak (drift, groups, worst mistakes), whether its probabilities can be trusted (calibration), what it would be worth in money under stated example costs, and finally what it learned.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns, shap
from IPython.display import display, Markdown
from scipy.stats import ks_2samp
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from reportkit import Report, stage
from data import load_raw, clean, DEV_END, MONTHS, out_dir
from features import add_features, NUM, CAT
from models import scores, month_folds, logit, lgbm, baseline, SEED

rep = Report(out_dir(PROJ)); cfg = rep.res
SEC = "3. The exam, costs and interpretation"
with stage("load", 180): raw = load_raw()
df, _ = clean(raw); f = add_features(df)
dev = f[f.arrival_date <= DEV_END].sort_values("arrival_date").reset_index(drop=True)
exam = f[f.arrival_date > DEV_END].sort_values("arrival_date").reset_index(drop=True)
MAIN = NUM + CAT; NL, LR = int(cfg["tuned LightGBM: leaves"]), float(cfg["tuned LightGBM: learning rate"])
mk = lambda: lgbm(num_leaves=NL, learning_rate=LR)
ytr, yex = dev.is_canceled.values, exam.is_canceled.values
print(f"practice {len(dev):,} rows (cancel rate {100*ytr.mean():.1f}%), exam {len(exam):,} rows (arrivals {exam.arrival_date.min():%Y-%m-%d} to {exam.arrival_date.max():%Y-%m-%d}, cancel rate {100*yex.mean():.1f}%)")
print("settings chosen in part 2:", NL, "leaves, learning rate", LR)

# %% [markdown]
# ## 1. The final exam (opened once)
# **Why one shot:** if I looked at the score, tweaked something and looked again, the exam would turn into a second practice set. So: fit on all practice rows, predict the exam, record, move on.

# %%
with stage("final fit", 600): final = mk().fit(dev[MAIN], ytr)
pex = final.predict_proba(exam[MAIN])[:, 1]
ex = scores(yex, pex); display(pd.Series(ex, name="final exam").round(4).to_frame())
# practice-side numbers for comparison: the same five time-ordered folds, with out-of-fold predictions kept
rows, oof = [], pd.Series(np.nan, index=dev.index)
with stage("cv for comparison", 900):
    for tr, te, lab in month_folds(dev, 5):
        m = mk().fit(dev.iloc[tr][MAIN], ytr[tr]); p = m.predict_proba(dev.iloc[te][MAIN])[:, 1]; oof.iloc[te] = p; rows.append(scores(ytr[te], p))
cvt = pd.DataFrame(rows); has = oof.notna().values
for k, lab in [("auc", "AUC"), ("pr_auc", "PR-AUC"), ("brier", "Brier"), ("logloss", "log loss")]: rep.result(f"EXAM {lab}", ex[k]); rep.result(f"CV {lab} (mean)", cvt[k].mean())
rep.result("CV AUC sd", cvt.auc.std())
fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
for a_, (c, t) in zip(ax, [("auc", "AUC (higher better)"), ("pr_auc", "PR-AUC (higher)"), ("brier", "Brier (lower)"), ("logloss", "log loss (lower)")]):
    a_.bar(["practice CV", "exam"], [cvt[c].mean(), ex[c]], yerr=[cvt[c].std(), 0], color=["C0", "C2"], capsize=4); a_.set_title(t)
    for i, (v, err) in enumerate(zip([cvt[c].mean(), ex[c]], [cvt[c].std(), 0])): a_.text(i, v + err, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
    a_.margins(y=.12)
rep.fig(fig, "exam_vs_cv", f"On the 2017 exam the model scores AUC {ex['auc']:.3f} against {cvt.auc.mean():.3f} (sd {cvt.auc.std():.3f}) in time-ordered practice CV, a gap of {ex['auc']-cvt.auc.mean():+.3f}. PR-AUC is {ex['pr_auc']:.3f} (CV {cvt.pr_auc.mean():.3f}), Brier {ex['brier']:.3f} (CV {cvt.brier.mean():.3f}). The gap is {'inside' if abs(ex['auc']-cvt.auc.mean()) <= 2*cvt.auc.std() else 'outside'} two fold-spreads, so the practice estimate was {'about right' if abs(ex['auc']-cvt.auc.mean()) <= 2*cvt.auc.std() else 'off'}.", SEC)

# %% [markdown]
# **Reading it.** If the exam were much worse than practice I would suspect the tuning overfit or that 2017 behaves differently. Section 3 checks the second idea directly.

# %%
base_lead = logit(["lead_time"], []).fit(dev[["lead_time"]], ytr); pl = base_lead.predict_proba(exam[["lead_time"]])[:, 1]
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for p, n, c in [(pex, "LightGBM", "C2"), (pl, "lead time alone", "C1")]:
    fp, tp, _ = roc_curve(yex, p); ax[0].plot(fp, tp, color=c, label=f"{n} (AUC {roc_auc_score(yex, p):.3f})")
    pr, rc, _ = precision_recall_curve(yex, p); ax[1].plot(rc, pr, color=c, label=f"{n} (PR-AUC {average_precision_score(yex, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("false alarm rate"); ax[0].set_ylabel("share of real cancellations caught"); ax[0].legend(loc="lower right"); ax[0].set_title("ROC curve")
ax[1].axhline(yex.mean(), color="k", ls="--", lw=.8); ax[1].set_xlabel("recall (share of cancellations caught)"); ax[1].set_ylabel("precision (share of flags that are right)"); ax[1].legend(); ax[1].set_title("precision against recall")
caught = ((pex >= np.quantile(pex, .9)) & (yex == 1)).sum() / max((pex >= np.quantile(pex, .9)).sum(), 1)
rep.fig(fig, "roc_pr", f"On the exam the model reaches AUC {roc_auc_score(yex, pex):.3f} against {roc_auc_score(yex, pl):.3f} for lead time alone, and PR-AUC {average_precision_score(yex, pex):.3f} against {average_precision_score(yex, pl):.3f}. Looking only at the 10% of bookings with the highest predicted probability, {100*caught:.0f}% of them did cancel (the overall exam cancel rate is {100*yex.mean():.0f}%). {100*(exam.deposit_type[pex >= np.quantile(pex, .9)] == 'Non Refund').mean():.0f}% of that top tenth are Non Refund bookings, which cancel almost always in this data (section 7), so this number flatters the model.", SEC)
rep.result("EXAM AUC lead time alone", roc_auc_score(yex, pl))

# %% [markdown]
# **Duplicates, checked on the exam.** Part 1 found many exact twin rows. A twin of an exam row could sit in the practice data and hand the model the answer. So I score three views: all exam rows, exam rows without an identical twin inside the exam itself, and exam rows that have no exact copy in the practice data at all.

# %%
KEYC = [c for c in MAIN if c not in ("arr_month", "arr_week", "arr_dow", "booked_month")]   # booking-time columns, dates left out
hk = lambda d: pd.util.hash_pandas_object(d[KEYC].astype(object).astype(str), index=False)
kd, ke = set(hk(dev)), hk(exam)
tw_in = hk(exam).duplicated(keep=False).values; seen = ke.isin(kd).values
views = {"all exam rows": np.ones(len(exam), bool), "no twin inside the exam": ~tw_in, "no copy in practice data": ~seen}
vs = {k: roc_auc_score(yex[m], pex[m]) for k, m in views.items()}; vn = {k: int(m.sum()) for k, m in views.items()}
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.barh(list(vs)[::-1], list(vs.values())[::-1], color="C0"); ax.set_xlim(.5, 1); ax.set_xlabel("exam AUC")
for i, k in enumerate(list(vs)[::-1]): ax.text(vs[k], i, f" {vs[k]:.3f} (n={vn[k]:,})", va="center", fontsize=9)
rep.fig(fig, "exam_duplicates", f"Exam AUC is {vs['all exam rows']:.3f} on all {vn['all exam rows']:,} rows, {vs['no twin inside the exam']:.3f} on the {vn['no twin inside the exam']:,} rows with no twin inside the exam, and {vs['no copy in practice data']:.3f} on the {vn['no copy in practice data']:,} rows with no exact copy in the practice data. {100*seen.mean():.0f}% of exam rows have an exact copy in the practice data (same booking-time columns, dates left out). The honest figure for a brand-new booking is the last one.", SEC)
rep.result("EXAM AUC without any copy in practice data", vs["no copy in practice data"]); rep.result("EXAM rows with exact copy in practice (%)", 100 * seen.mean())

# %% [markdown]
# ## 2. Drift: does 2017 behave like 2015-2016?
# **Why:** a time split is only useful if I look at what changed. I compare the cancel rate, the model's average predicted probability, and the shape of the inputs, practice against exam.

# %%
alln = pd.concat([dev.assign(p=oof.values, part="practice"), exam.assign(p=pex, part="exam")]); alln["ym"] = alln.arrival_date.dt.to_period("M")
mo = alln.groupby("ym").agg(actual=("is_canceled", "mean"), pred=("p", "mean"), n=("is_canceled", "size")) * [100, 100, 1]
fig, ax = plt.subplots(figsize=(11, 3.9)); xs = range(len(mo)); ax.plot(xs, mo.actual, marker="o", color="C3", label="actual cancel rate"); ax.plot(xs, mo.pred, marker="s", ms=4, color="C0", label="average predicted probability (practice months: out-of-fold)")
cut = int((mo.index <= pd.Period("2016-12")).sum()) - .5; ax.axvline(cut, color="k", ls="--"); ax.text(cut + .2, ax.get_ylim()[1] * .97, "exam starts", va="top", fontsize=9)
ax.set_xticks(xs[::2], [str(p) for p in mo.index[::2]], rotation=40, fontsize=8); ax.set_ylabel("%"); ax.legend(loc="lower left", fontsize=8)
ex_m = mo.loc[mo.index > pd.Period("2016-12")]; gap = (ex_m.pred - ex_m.actual)
rep.fig(fig, "drift_monthly", f"The monthly cancel rate was {mo.actual.min():.0f}% to {mo.actual.max():.0f}% overall; in the exam months it is {ex_m.actual.min():.0f}% to {ex_m.actual.max():.0f}% against an overall practice rate of {100*ytr.mean():.0f}%. In the exam months the average prediction sits {gap.mean():+.1f} points from the real rate (worst month {gap.abs().max():.1f} points off). Months before {mo.pred.first_valid_index()} have no out-of-fold prediction because they are the first training window.", SEC)

# %%
sh = {}
for c in NUM:
    a, b = dev[c].sample(min(len(dev), 20000), random_state=0), exam[c].sample(min(len(exam), 20000), random_state=0); sh[c] = ks_2samp(a, b).statistic
for c in CAT:
    pa, pb = dev[c].value_counts(normalize=True), exam[c].value_counts(normalize=True); sh[c] = 0.5 * pa.sub(pb, fill_value=0).abs().sum()
sh = pd.Series(sh).drop(['arr_month', 'arr_week', 'arr_dow', 'booked_month']).sort_values()   # the exam covers only Jan-Aug 2017, so date columns differ by construction
fig, ax = plt.subplots(figsize=(8, 7)); ax.barh(sh.index, sh.values, color=["C3" if c in CAT else "C0" for c in sh.index]); ax.set_xlabel("how different practice and exam look (0 = same, 1 = no overlap)"); ax.set_title("input drift per column (red = category columns)")
rep.fig(fig, "drift_inputs", f"The columns that changed most between practice and exam are {', '.join(sh.index[::-1][:3])} (shift {sh.max():.2f}, {sh.iloc[-2]:.2f}, {sh.iloc[-3]:.2f}). {int((sh > .2).sum())} columns shift by more than 0.2. The least changed is {sh.index[0]} ({sh.iloc[0]:.3f}). The four date columns are left out because the exam covers only January to August, so they differ by construction. Shift is measured as the largest gap between the two cumulative curves (numbers) or half the total change in category shares.", SEC)

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); eb = exam.assign(p=pex).groupby(exam.arrival_date.dt.to_period("M")).apply(lambda g: pd.Series({"auc": roc_auc_score(g.is_canceled, g.p) if g.is_canceled.nunique() > 1 else np.nan, "n": len(g)}))
ax[0].bar([str(i) for i in eb.index], eb.auc, color="C2"); ax[0].set_ylim(.5, 1); ax[0].axhline(ex["auc"], color="k", ls="--", lw=1); ax[0].set_ylabel("AUC"); ax[0].set_title("exam AUC by arrival month (dashed = whole exam)"); ax[0].tick_params(axis="x", rotation=30)
for i, (a, n) in enumerate(zip(eb.auc, eb.n)): ax[0].text(i, a, f"n={int(n):,}", ha="center", va="bottom", fontsize=7)
mm = alln.groupby(["ym", "part"]).lead_time.median().unstack(); ax[1].plot(range(len(mm)), alln.groupby("ym").lead_time.median().values, color="C1", marker="o", ms=3); ax[1].axvline(cut, color="k", ls="--"); ax[1].set_xticks(range(0, len(mm), 3), [str(p) for p in mm.index[::3]], rotation=40, fontsize=7); ax[1].set_title("median lead time by arrival month"); ax[1].set_ylabel("days")
rep.fig(fig, "exam_by_month", f"Exam AUC by arrival month runs from {eb.auc.min():.3f} ({eb.auc.idxmin()}) to {eb.auc.max():.3f} ({eb.auc.idxmax()}). The median lead time moved from {alln[alln.part=='practice'].lead_time.median():.0f} days in the practice data to {exam.lead_time.median():.0f} days in the exam.", SEC)

# %% [markdown]
# ## 3. Where does the model go wrong?
# **Why:** one score for the whole exam hides where it is strong and weak. For each group I show AUC (ranking quality) and the gap between the average predicted probability and the real rate (calibration gap, positive means the model guesses too high).

# %%
t = exam.assign(p=pex); t["lb"] = pd.cut(t.lead_time, [-1, 7, 30, 90, 180, 800], labels=["0-7", "8-30", "31-90", "91-180", "181+"])
def grp(col):
    r = t.groupby(col, observed=True).apply(lambda g: pd.Series({"n": len(g), "auc": roc_auc_score(g.is_canceled, g.p) if g.is_canceled.nunique() > 1 and len(g) >= 100 else np.nan, "gap": 100 * (g.p.mean() - g.is_canceled.mean())}))
    return r[r.n >= 100]
G = {c: grp(c) for c in ["hotel", "market_segment", "country_grp", "lb", "deposit_type", "customer_type"]}
fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
for a_, (c, r) in zip(ax.ravel(), G.items()):
    a_.bar(r.index.astype(str), r.auc, color="C0"); a_.set_ylim(.5, 1); a_.set_title(f"AUC by {c}"); a_.tick_params(axis="x", rotation=40, labelsize=8)
    for i, (v, n) in enumerate(zip(r.auc, r.n)): a_.text(i, v if v == v else .5, f"n={int(n):,}", ha="center", va="bottom", fontsize=7, rotation=90 if len(r) > 8 else 0)
rep.fig(fig, "subgroup_auc", f"Exam AUC by hotel is {G['hotel'].auc.iloc[0]:.3f} ({G['hotel'].index[0]}) and {G['hotel'].auc.iloc[1]:.3f} ({G['hotel'].index[1]}). By market segment it runs from {G['market_segment'].auc.min():.3f} ({G['market_segment'].auc.idxmin()}) to {G['market_segment'].auc.max():.3f} ({G['market_segment'].auc.idxmax()}), and by lead-time group from {G['lb'].auc.min():.3f} ({G['lb'].auc.idxmin()} days) to {G['lb'].auc.max():.3f} ({G['lb'].auc.idxmax()} days). Groups with fewer than 100 bookings are left out.", SEC)

# %%
fig, ax = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
for a_, (c, r) in zip(ax.ravel(), G.items()):
    a_.bar(r.index.astype(str), r.gap, color=["C3" if v > 0 else "C0" for v in r.gap]); a_.axhline(0, color="k", lw=.8); a_.set_title(f"predicted minus real rate (points),\nby {c}", fontsize=10); a_.tick_params(axis="x", rotation=40, labelsize=8)
worst_g = max(((c, i, r.loc[i, "gap"], r.loc[i, "n"]) for c, r in G.items() for i in r.index), key=lambda z: abs(z[2]))
rep.fig(fig, "subgroup_gap", f"Average predicted rate minus real rate is {G['hotel'].gap.get('City Hotel', np.nan):+.1f} points for the City Hotel and {G['hotel'].gap.get('Resort Hotel', np.nan):+.1f} for the Resort. The largest gap among all groups shown is {worst_g[2]:+.1f} points for {worst_g[0]} = {worst_g[1]} (n={int(worst_g[3]):,}). Positive (red) means predictions run higher than what happened, negative (blue) lower.", SEC)

# %%
t["err"] = np.where(t.is_canceled == 1, 1 - t.p, t.p); W = t.sort_values("err", ascending=False)
top = W.head(500); display(W.head(12)[["hotel", "market_segment", "deposit_type", "country_grp", "lead_time", "adr", "p", "is_canceled"]].round(2))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for v, c, n in [(0, "C2", "kept"), (1, "C3", "cancelled")]: ax[0].hist(t.p[t.is_canceled == v], bins=40, alpha=.6, color=c, label=n)
ax[0].set_xlabel("predicted cancel probability"); ax[0].set_ylabel("exam bookings"); ax[0].legend(); ax[0].set_title("what the model said, by what happened")
sg = pd.DataFrame({"all exam rows": t.market_segment.value_counts(normalize=True), "500 worst mistakes": top.market_segment.value_counts(normalize=True)}).fillna(0) * 100
sg.sort_values("all exam rows").plot.barh(ax=ax[1], color=["C7", "C3"]); ax[1].set_xlabel("% of rows"); ax[1].set_title("who gets the worst mistakes?")
mis = (W.head(500).is_canceled == 1).mean()
rep.fig(fig, "worst_errors", f"Among the 500 worst mistakes {100*mis:.0f}% are cancellations the model thought were safe, and {100*(1-mis):.0f}% are stays it was sure would cancel. {sg['500 worst mistakes'].idxmax()} supplies {sg['500 worst mistakes'].max():.0f}% of those mistakes against {sg.loc[sg['500 worst mistakes'].idxmax(), 'all exam rows']:.0f}% of all rows. The worst single miss was {W.err.iloc[0]:.2f} off.", SEC)

# %% [markdown]
# ## 4. Can the probabilities be trusted? Calibration
# **Why:** a hotel does not only want a ranking, it wants to say "this booking cancels with 70% probability" and mean it. A model is calibrated when, among bookings it scores near 0.7, about 70% really cancel. I draw that, measure the average gap (ECE, the expected calibration error), and try one fix: learn a monotone adjustment (isotonic regression) from the practice out-of-fold predictions and apply it to the exam.

# %%
def ece(y, p, k=10): fy, fp = calibration_curve(y, p, n_bins=k, strategy="quantile"); return float(np.abs(fy - fp).mean())
iso = IsotonicRegression(out_of_bounds="clip").fit(oof[has], ytr[has]); pcal = iso.predict(pex)
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
for p, n, c in [(pex, "raw model", "C0"), (pcal, "after isotonic fix", "C2")]:
    fy, fp = calibration_curve(yex, p, n_bins=10, strategy="quantile"); ax[0].plot(fp, fy, marker="o", color=c, label=f"{n} (ECE {ece(yex, p):.3f})")
ax[0].plot([0, 1], [0, 1], "k--", lw=.8); ax[0].set_xlabel("predicted probability"); ax[0].set_ylabel("share that really cancelled"); ax[0].legend(); ax[0].set_title("reliability on the exam")
oy, op = ytr[has], oof[has].values; fy, fp = calibration_curve(oy, op, n_bins=10, strategy="quantile"); ax[1].plot(fp, fy, marker="o", color="C1", label=f"practice out-of-fold (ECE {ece(oy, op):.3f})"); ax[1].plot([0, 1], [0, 1], "k--", lw=.8); ax[1].legend(); ax[1].set_xlabel("predicted probability"); ax[1].set_title("reliability on practice (out-of-fold)")
rep.fig(fig, "calibration", f"On the exam the raw model's calibration error is {ece(yex, pex):.3f} (practice out-of-fold: {ece(oy, op):.3f}). After the isotonic adjustment it is {ece(yex, pcal):.3f}, and the Brier score goes from {scores(yex, pex)['brier']:.4f} to {scores(yex, pcal)['brier']:.4f}. {'The fix helps.' if scores(yex, pcal)['brier'] < scores(yex, pex)['brier'] else 'The fix does not help on the exam.'}", SEC)
rep.result("EXAM calibration error raw", ece(yex, pex)); rep.result("EXAM calibration error after isotonic", ece(yex, pcal))

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); ax[0].hist(pex, bins=40, color="C0", alpha=.8, label="raw"); ax[0].hist(pcal, bins=40, color="C2", alpha=.5, label="after fix"); ax[0].legend(); ax[0].set_xlabel("predicted probability"); ax[0].set_title("how confident is the model?")
dec = pd.qcut(pex, 10, labels=False, duplicates="drop"); dr = pd.Series(yex).groupby(dec).mean() * 100; ax[1].bar(range(len(dr)), dr.values, color="C3"); ax[1].set_xlabel("decile of predicted probability (0 = lowest)"); ax[1].set_ylabel("% really cancelled"); ax[1].set_title("real cancel rate by score decile")
rep.fig(fig, "score_deciles", f"The lowest tenth of scores cancelled {dr.iloc[0]:.0f}% of the time and the highest tenth {dr.iloc[-1]:.0f}%, a very wide gap, but the top tenth is made up of Non Refund bookings, which cancel almost always (part 7), so read it with the AUC of 0.779 that leaves them out. {100*((pex < .1) | (pex > .9)).mean():.0f}% of exam bookings get a probability below 0.1 or above 0.9.", SEC)

# %% [markdown]
# ## 5. What is it worth? A cost view (example costs, not facts)
# **Be clear about what this is.** I do not know this hotel's real prices or policies, so the money below uses **stated example costs, labelled as assumptions**. The point is to show how a probability turns into a decision, and how the answer moves when the costs move.
#
# **The example decision.** For every booking the model scores above a threshold, the hotel sells that room a second time (overbooking). If that guest really cancels, the hotel gains the margin of the resold room: **assumed gain G = 80 per booking**. If the guest turns up anyway, the hotel has to find them another room: **assumed relocation cost C = 150 per booking** (the typical "walk" cost). A flagged booking that cancels earns G, a flagged booking that shows costs C, an unflagged booking costs nothing.
# With a calibrated probability p the flag pays when p*G > (1-p)*C, so the break-even probability is C / (G + C) = 150 / 230 = 0.65. I choose the threshold on the **practice** out-of-fold predictions only, then apply it once to the exam.
# I make no claim about deposits or any other lever: this is only about acting on the score.

# %%
G0, C0 = 80, 150
def net(y, p, thr, G=G0, C=C0): fl = p >= thr; return (G * (fl & (y == 1)).sum() - C * (fl & (y == 0)).sum()) / len(y) * 1000   # per 1000 bookings
ths = np.linspace(.05, .95, 91); po, yo = oof[has].values, ytr[has]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2), layout="constrained"); res = {}
for C, c in [(75, "C2"), (150, "C0"), (300, "C3")]:
    nn = [net(yo, po, th, C=C) for th in ths]; bi = int(np.argmax(nn)); ex_n = [net(yex, pex, th, C=C) for th in ths]
    ax[0].plot(ths, nn, color=c, label=f"C = {C} (best {ths[bi]:.2f})"); ax[0].plot(ths[bi], nn[bi], "o", color=c); ax[1].plot(ths, ex_n, color=c, label=f"C = {C}"); ax[1].plot(ths[bi], net(yex, pex, ths[bi], C=C), "o", color=c)
    res[C] = (ths[bi], nn[bi], net(yex, pex, ths[bi], C=C), max(ex_n))
for a_, t_ in zip(ax, ["practice out-of-fold (threshold chosen here)", "exam (dot = the threshold chosen on practice)"]): a_.axhline(0, color="k", lw=.8); a_.set_xlabel("flag a booking when predicted probability is at least"); a_.set_ylabel("net value per 1,000 bookings (example currency units)"); a_.set_title(t_); a_.legend(title="assumed relocation cost")
rep.fig(fig, "cost_curves", f"With the example costs (gain G = 80 per resold room, relocation C = 150) the best practice threshold is {res[150][0]:.2f}, worth {res[150][1]:,.0f} per 1,000 bookings on practice and {res[150][2]:,.0f} on the exam (the best possible exam threshold would give {res[150][3]:,.0f}). If relocation were cheaper (C = 75) the best threshold falls to {res[75][0]:.2f}; if dearer (C = 300) it rises to {res[300][0]:.2f}. All money here is an assumption.", SEC)
rep.result("ASSUMED example gain per resold room", G0); rep.result("ASSUMED example relocation cost", C0); rep.result("example best threshold (practice)", res[150][0]); rep.result("example exam net per 1000 bookings", res[150][2])

# %%
rule = {L: net(yo, (dev.lead_time.values[has] > L).astype(float), .5) for L in [30, 60, 90, 120, 180, 240, 300]}; LB = max(rule, key=rule.get)
thr0 = res[150][0]; n_none, n_rule, n_mod = 0.0, net(yex, (exam.lead_time.values > LB).astype(float), .5), res[150][2]
thr = res[150][0]; fl = pex >= thr; prec = yex[fl].mean() if fl.any() else np.nan; rec = (fl & (yex == 1)).sum() / (yex == 1).sum()
nrm = (exam.deposit_type != "Non Refund").values; n_nr = net(yex[nrm], pex[nrm], thr0)
fig, ax = plt.subplots(1, 2, figsize=(13, 4)); ax[0].bar(["flag nobody", f"rule: lead time over {LB} days", "model, practice threshold", "model, Non Refund rows left out"], [n_none, n_rule, n_mod, n_nr], color=["C7", "C1", "C2", "C4"]); ax[0].set_ylabel("net value per 1,000 exam bookings (example costs)"); ax[0].tick_params(axis="x", rotation=15, labelsize=8)
for i, v in enumerate([n_none, n_rule, n_mod, n_nr]): ax[0].text(i, v, f"{v:,.0f}", ha="center", va="bottom")
pr = [((pex >= th) & (yex == 1)).sum() / max((pex >= th).sum(), 1) for th in ths]; rc = [((pex >= th) & (yex == 1)).sum() / (yex == 1).sum() for th in ths]; fs = [(pex >= th).mean() for th in ths]
ax[1].plot(ths, pr, label="precision (flags that cancel)"); ax[1].plot(ths, rc, label="recall (cancellations caught)"); ax[1].plot(ths, fs, label="share of bookings flagged"); ax[1].axvline(thr, color="k", ls="--", lw=1); ax[1].legend(); ax[1].set_xlabel("threshold")
rep.fig(fig, "cost_vs_rule", f"On the exam, with example costs, flagging nobody is worth 0, the best lead-time rule (over {LB} days, picked on practice) {n_rule:,.0f} and the model at the practice threshold {n_mod:,.0f} per 1,000 bookings. With the Non Refund bookings left out, which are {100*(~nrm).mean():.0f}% of the exam and cancel almost every time, the same model and threshold are worth {n_nr:,.0f}. At threshold {thr:.2f} the model flags {100*fl.mean():.1f}% of bookings, {100*prec:.0f}% of the flags really cancel and {100*rec:.0f}% of all cancellations are caught.", SEC)

# %%
Gs, Cs = [40, 80, 120, 160], [50, 100, 150, 300]; Z = np.zeros((len(Cs), len(Gs))); T = np.zeros_like(Z)
for i, C in enumerate(Cs):
    for j, G in enumerate(Gs):
        nn = [net(yo, po, th, G, C) for th in ths]; b = ths[int(np.argmax(nn))]; T[i, j] = b; Z[i, j] = net(yex, pex, b, G, C)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
sns.heatmap(pd.DataFrame(T, index=Cs, columns=Gs), annot=True, fmt=".2f", cmap="viridis", ax=ax[0], cbar=False); ax[0].set_title("best threshold (chosen on practice)"); ax[0].set_xlabel("assumed gain G per resold room"); ax[0].set_ylabel("assumed relocation cost C")
sns.heatmap(pd.DataFrame(Z, index=Cs, columns=Gs), annot=True, fmt=".0f", cmap="RdYlGn", center=0, ax=ax[1], cbar=False); ax[1].set_title("exam net value per 1,000 bookings"); ax[1].set_xlabel("assumed gain G per resold room"); ax[1].set_ylabel("")
rep.fig(fig, "cost_sensitivity", f"Across 16 cost combinations the best threshold ranges from {T.min():.2f} to {T.max():.2f} and the exam net value from {Z.min():,.0f} to {Z.max():,.0f} per 1,000 bookings; {int((Z > 0).sum())} of 16 are positive. The answer depends heavily on costs I had to assume, so the hotel's real G and C should replace these before anyone acts on a threshold.", SEC)

# %% [markdown]
# ## 6. What did the model learn?
# **Why three views:** permutation importance (shuffle one column and see how much the score falls), SHAP (how much each column pushes each single prediction up or down) and dependence plots (what the prediction does as one value changes). If they agree, I can trust the story. All three describe what the **model uses**. They say nothing about what **causes** cancellation.

# %%
ts = exam.sample(min(len(exam), 8000), random_state=0)
with stage("permutation importance", 900): pi = permutation_importance(final, ts[MAIN], ts.is_canceled, scoring="roc_auc", n_repeats=5, random_state=SEED, n_jobs=1)
pim = pd.Series(pi.importances_mean, index=MAIN); pis = pd.Series(pi.importances_std, index=MAIN); top = pim.sort_values().tail(15)
fig, ax = plt.subplots(figsize=(8, 5.5)); ax.barh(top.index, top.values, xerr=pis[top.index], color="C1", capsize=2); ax.set_xlabel("AUC lost when the column is shuffled (exam sample)")
rep.fig(fig, "permutation_importance", f"Shuffling {pim.idxmax()} costs the most AUC ({pim.max():.3f}), then {pim.sort_values().index[-2]} ({pim.sort_values().iloc[-2]:.3f}) and {pim.sort_values().index[-3]} ({pim.sort_values().iloc[-3]:.3f}). {int((pim > 2*pis).sum())} of the {len(MAIN)} columns cost more than twice their own spread; {int((pim.abs() < 0.0005).sum())} change AUC by less than 0.0005.", SEC)

# %%
ss = exam.sample(min(len(exam), 3000), random_state=1)
with stage("shap", 900):
    sv = shap.TreeExplainer(final).shap_values(ss[MAIN]); sv = sv[1] if isinstance(sv, list) else sv
plt.figure(figsize=(8, 6)); shap.summary_plot(sv, ss[MAIN], max_display=15, show=False); fig = plt.gcf()
sa = pd.Series(np.abs(sv).mean(0), index=MAIN).sort_values(ascending=False)
rep.fig(fig, "shap_summary", f"By average push on the prediction (log-odds) the top columns are {', '.join(sa.index[:3])} ({sa.iloc[0]:.2f}, {sa.iloc[1]:.2f}, {sa.iloc[2]:.2f}). Each dot is one exam booking; colour shows its value of that column, position shows how much it moved the prediction. Computed on {len(ss):,} exam bookings.", SEC)

# %%
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
for a_, c in zip(ax[:2], ["lead_time", "adr"]):
    i = MAIN.index(c); a_.scatter(ss[c], sv[:, i], s=4, alpha=.35, c=np.where(ss.hotel == "City Hotel", "C0", "C1")); a_.axhline(0, color="k", lw=.7); a_.set_xlabel(c); a_.set_ylabel("push on prediction (log-odds)"); a_.set_title(f"{c} (blue = City, orange = Resort)")
sd = pd.DataFrame({"deposit": ss.deposit_type.astype(str).values, "v": sv[:, MAIN.index("deposit_type")]}).groupby("deposit").v.agg(["mean", "size"]); ax[2].bar(sd.index, sd["mean"], color="C4"); ax[2].set_title("deposit_type: average push on prediction"); ax[2].axhline(0, color="k", lw=.7)
for i, (m_, n) in enumerate(zip(sd["mean"], sd["size"])): ax[2].text(i, m_, f"n={n:,}", ha="center", va="bottom", fontsize=8)
li = MAIN.index("lead_time"); lo, hi = ss.lead_time.values < 30, ss.lead_time.values > 200
rep.fig(fig, "shap_dependence", f"Bookings made less than 30 days ahead get an average push of {sv[lo, li].mean():+.2f} log-odds from lead time and those made over 200 days ahead {sv[hi, li].mean():+.2f}. For deposit_type the Non Refund push is {sd['mean'].get('Non Refund', np.nan):+.2f} against {sd['mean'].get('No Deposit', np.nan):+.2f} for No Deposit. This is what the model uses. I make no claim that a deposit makes anyone cancel.", SEC)

# %%
rk = pd.DataFrame({"permutation": pim.rank(ascending=False), "SHAP": sa.reindex(MAIN).rank(ascending=False)}); sp = rk.corr(method="spearman").iloc[0, 1]
fig, ax = plt.subplots(figsize=(6.2, 6)); ax.scatter(rk.permutation, rk.SHAP, color="C0")
for c in rk.index[(rk.permutation <= 8) | (rk.SHAP <= 8)]: ax.annotate(c, (rk.permutation[c], rk.SHAP[c]), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.plot([0, len(MAIN) + 1], [0, len(MAIN) + 1], "k--", lw=.7); ax.set_xlabel("rank by permutation importance (1 = most)"); ax.set_ylabel("rank by SHAP importance (1 = most)")
both = [c for c in rk.index if rk.permutation[c] <= 5 and rk.SHAP[c] <= 5]
rep.fig(fig, "perm_vs_shap", f"The two importance rankings have rank correlation {sp:.2f}. {len(both)} of the top-5 columns appear in both top-5 lists ({', '.join(both)}). Where they disagree the usual reason is overlap between columns: shuffling one column leaves its close relatives to cover for it, while SHAP shares the credit.", SEC)
rep.result("rank correlation permutation vs SHAP", sp)

# %% [markdown]
# ## 7. Deposits, overbooking and what I will and will not claim
# **Why a section on this:** the Non Refund pattern is the most tempting thing in this data and the easiest to misread. I check whether it even holds in 2017.

# %%
d3 = pd.concat([dev, exam]); d3["yr"] = d3.arrival_date.dt.year
dd = d3.groupby(["yr", "deposit_type"], observed=True).is_canceled.agg(["mean", "size"]).reset_index(); dd = dd[dd["size"] >= 50]
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); pv = dd.pivot(index="yr", columns="deposit_type", values="mean") * 100; pv.plot.bar(ax=ax[0], rot=0); ax[0].set_ylabel("% cancelled"); ax[0].set_title("cancel rate by deposit type and arrival year"); ax[0].legend(ncol=3, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.14), frameon=False)
sh_ = d3.groupby("yr").deposit_type.apply(lambda s: 100 * (s == "Non Refund").mean()); ax[1].bar(sh_.index.astype(str), sh_.values, color="C4"); ax[1].set_ylabel("% of bookings"); ax[1].set_title("share of Non Refund bookings by arrival year")
nr = pv["Non Refund"] if "Non Refund" in pv else pd.Series(dtype=float)
rep.fig(fig, "deposit_by_year", f"Non Refund bookings cancel {nr.min():.0f}% to {nr.max():.0f}% across arrival years while No Deposit runs {pv['No Deposit'].min():.0f}% to {pv['No Deposit'].max():.0f}%; Non Refund is {sh_.min():.1f}% to {sh_.max():.1f}% of bookings. A cancelled non-refundable guest loses their money, so a rate this high points to how these bookings are recorded. I do not read it as a deposit making people cancel.", SEC)

# %%
nrx = exam[exam.deposit_type == "Non Refund"]; ox = exam[exam.deposit_type != "Non Refund"]; pn = pex[(exam.deposit_type == "Non Refund").values]; po_ = pex[(exam.deposit_type != "Non Refund").values]
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(["Non Refund", "other deposit types"], [roc_auc_score(nrx.is_canceled, pn) if nrx.is_canceled.nunique() > 1 else 0, roc_auc_score(ox.is_canceled, po_)], color=["C4", "C0"]); ax.set_ylim(.5, 1); ax.set_ylabel("exam AUC")
rep.result("EXAM AUC without Non Refund bookings", roc_auc_score(ox.is_canceled, po_))
rep.fig(fig, "deposit_slice_auc", f"The model's exam AUC is {roc_auc_score(ox.is_canceled, po_):.3f} on bookings without a non-refundable deposit ({len(ox):,} rows), the case that matters for most guests. For the {len(nrx):,} Non Refund bookings (cancel rate {100*nrx.is_canceled.mean():.0f}%) {'AUC is {:.3f}.'.format(roc_auc_score(nrx.is_canceled, pn)) if nrx.is_canceled.nunique() > 1 else 'every one has the same outcome, so AUC is undefined there.'}", SEC)

# %% [markdown]
# **What I will say.** Lead time, hotel, country and booking channel separate cancelled from kept bookings well enough to rank bookings and to support an overbooking rule under stated costs. **What I will not say.** That a deposit, a price or a country causes anyone to cancel: this is observational data with a recording quirk, and the model only shows what predicts. A real test would need the hotel to change a rule for a random half of bookings.

# %%
print("figures in total:", rep.count())
