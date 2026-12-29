# %% [markdown]
# # PaySim, part 3: the sealed final exam, and what the model learned
#
# **What is new here.** Hours 601 to 743 were kept out of everything so far. The models below were fitted in notebook 02 on hours 1-600 and saved. **Nothing is refitted, tuned or re-chosen on the exam.** I open it once, score every model, and then ask four questions: how wide is the honest range of each score, where does the model go wrong, what does it rely on, and what would an analyst's workload look like?
#
# **Reading guide**
# * **PR score**: how concentrated the fraud is at the top of the ranked list, weighted so the numbers describe real traffic.
# * **Recall at budget**: share of all fraud found inside the top 0.5% of real transactions.
# * **Range (95%)**: I redraw the exam rows with replacement 200 times and recompute the score each time. The middle 95% of those 200 numbers is the range. A narrow range means the score is stable; a wide one means few frauds carry it.
# * The models: **boosted trees on pre-event columns** is the headline (a live screen could run it). **Everything** also reads post-event columns and **no balance column** drops balances completely. The **rule list** is the small tree from notebook 02.

# %%
import sys, pathlib, warnings, json
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import textwrap
import numpy as np, pandas as pd, matplotlib.pyplot as plt, joblib
from sklearn.metrics import average_precision_score, roc_auc_score, precision_recall_curve
from sklearn.inspection import partial_dependence
from scipy.stats import spearmanr
from reportkit import Report, stage
import data as D
from features import add_model_cols, ALL, PRE, NOBAL, READABLE, POST
from models import topk, score, boot, to_real_prob, rule_table, BUDGET
from util import pct, n_, money, pick, ratio, wilson, wrap
rep = Report("/tmp/paysim_smoke" if D.SMOKE else PROJ); SEC = "3. Final exam and interpretation"
BLUE, RED, GREY, GREEN, ORANGE = "#4c78a8", "#e45756", "#bab0ac", "#54a24b", "#f58518"
s = add_model_cols(D.load_sample()); dev, ex = D.split(s); share = 1 / s.w.max() if (s.w > 1).any() else 1.0
M = joblib.load(D.CACHE / "models.joblib"); DS = json.load(open(D.CACHE / "dev_summary.json")); TUNED = DS["tuned"]
print("exam rows:", len(ex), "| frauds:", int(ex.is_fraud.sum()), "| steps", ex.step.min(), "to", ex.step.max(), "| dev steps end at", dev.step.max())
assert ex.step.min() > dev.step.max()
y, w = ex.is_fraud.values, ex.w.values
pred = {"Boosted trees, pre-event columns": M["boost_pre"].predict_proba(ex[PRE])[:, 1], "Boosted trees, everything": M["boost_all"].predict_proba(ex[ALL])[:, 1],
        "Boosted trees, no balance column": M["boost_nobal"].predict_proba(ex[NOBAL])[:, 1], "Logistic regression, pre-event": M["logit_pre"].predict_proba(ex[PRE])[:, 1],
        f"{M['rules'].get_n_leaves()}-leaf rule list": M["rules"].predict_proba(ex[READABLE])[:, 1]}
tie = np.random.default_rng(3).random(len(ex)) * 1e-9
base = {"file's own flag": ex.flagged.values + tie, "bigger amount = riskier": ex.amount.values + tie, "sender emptied": ex.amount_eq_old.values + tie}
HEAD = "Boosted trees, pre-event columns"; p0 = pred[HEAD]

# %% [markdown]
# ## 1. Is the exam period like development?
# **Why:** if the fraud rate or the type mix changed, a score gap between development and exam could be drift and not overfitting.

# %%
def rate(d, t=None):
    d = d if t is None else d[d.type == t]; return np.average(d.is_fraud, weights=d.w)
rows = {"all in-scope": (rate(dev), rate(ex)), "TRANSFER": (rate(dev, "TRANSFER"), rate(ex, "TRANSFER")), "CASH_OUT": (rate(dev, "CASH_OUT"), rate(ex, "CASH_OUT"))}
fig, ax = plt.subplots(figsize=(8, 3.8)); x = np.arange(3); ax.bar(x - .2, [v[0] * 100 for v in rows.values()], .4, color=BLUE, label="development (1-600)"); ax.bar(x + .2, [v[1] * 100 for v in rows.values()], .4, color=RED, label="exam (601-743)")
ax.set_xticks(x, list(rows)); ax.set_ylabel("fraud % of real rows"); ax.legend(); ax.set_title("Fraud rate: development against exam")
chg = rows["all in-scope"][1] / rows["all in-scope"][0]
rep.fig(fig, "exam_vs_dev_rates", f"Fraud rate is {rows['all in-scope'][0]*100:.3f}% in development and {rows['all in-scope'][1]*100:.3f}% in the exam ({chg:.2f}x). The exam holds {n_(ex.is_fraud.sum())} sample frauds. " + pick(.7 < chg < 1.4, "The period looks alike in rate, so score gaps are not a rate shift.", "The rate moved a lot, so score gaps may partly be drift."), SEC)
rep.result("exam frauds", int(ex.is_fraud.sum())); rep.result("exam fraud rate %", round(100 * rows["all in-scope"][1], 4))

# %% [markdown]
# ## 2. The exam, opened once
# **Why:** one chart with every model's precision-recall curve on the same rows. Curves further up and to the right are better. Dashed grey lines are the simple rules.

# %%
fig, ax = plt.subplots(figsize=(8.5, 5.2))
for (k, p), c in zip(pred.items(), [BLUE, RED, GREEN, ORANGE, "#b279a2"]): pr, rc, _ = precision_recall_curve(y, p, sample_weight=w); ax.plot(rc, pr, color=c, label=k, lw=1.6)
for k, p in base.items(): pr, rc, _ = precision_recall_curve(y, p, sample_weight=w); ax.plot(rc, pr, color=GREY, ls="--", lw=1, label=k)
ax.axhline(np.average(y, weights=w), color="k", lw=.5, ls=":"); ax.set_xlabel("recall (share of fraud found)"); ax.set_ylabel("precision (share of alerts that are fraud)"); ax.legend(fontsize=7, loc="lower left"); ax.set_title("Final exam: precision-recall curves, real-traffic weights")
ap = {k: average_precision_score(y, p, sample_weight=w) for k, p in {**pred, **base}.items()}
rep.fig(fig, "exam_pr_curves", f"Exam PR score: " + "; ".join(f"{k} {v:.3f}" for k, v in ap.items()) + f". The dotted line is the real fraud rate ({np.average(y, weights=w)*100:.3f}%), the score of a coin flip.", SEC)

# %% [markdown]
# ## 3. How wide is the honest range?
# **Why:** one number per model hides luck. The ranges below come from 200 redraws of the exam rows.

# %%
with stage("bootstrap", 900):
    fn_pr = lambda y_, p_, w_: average_precision_score(y_, p_, sample_weight=w_); fn_rc = lambda y_, p_, w_: topk(y_, p_, w_)[0]
    allp = {**pred, **base}; B = {k: boot(y, p, w, fn_pr) for k, p in allp.items()}; BR = {k: boot(y, p, w, fn_rc) for k, p in allp.items()}
rng_ = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
fig, ax = plt.subplots(1, 2, figsize=(13, 4.4)); names = list(allp)
for a, BB, t in [(ax[0], B, "PR score"), (ax[1], BR, f"recall at {BUDGET*100:.1f}% review budget")]:
    mid = [np.median(BB[k]) for k in names]; lo = [rng_(BB[k])[0] for k in names]; hi = [rng_(BB[k])[1] for k in names]
    a.barh(names, mid, xerr=[np.array(mid) - lo, np.array(hi) - mid], color=[BLUE] * 5 + [GREY] * 3, capsize=3); a.set_xlabel(t + " (bar = middle, whisker = 95% range)"); a.set_title(t)
    if a is ax[1]: a.set_yticklabels([])
head_r = rng_(B[HEAD]); rule_n = [k for k in names if "rule list" in k][0]
bb = max(base, key=lambda k: ap[k]); sep = rng_(B[HEAD])[0] > rng_(B[bb])[1]
rep.fig(fig, "exam_intervals", f"Headline model: PR {ap[HEAD]:.3f} with 95% range {head_r[0]:.3f} to {head_r[1]:.3f}; best simple baseline ('{bb}') {ap[bb]:.3f} (range {rng_(B[bb])[0]:.3f} to {rng_(B[bb])[1]:.3f}). " + pick(sep, "The model's lowest plausible score is above the baseline's highest, so the gain is not luck, but the gap is small because one plain rule already finds almost everything in this simulator.", "The ranges overlap, so the gain over the best simple rule is not settled."), SEC)
rep.result("EXAM PR headline", round(float(ap[HEAD]), 4)); rep.result("EXAM PR headline range", f"{head_r[0]:.3f} to {head_r[1]:.3f}")
for k in names: rep.result(f"EXAM PR {k}", round(float(ap[k]), 4)); rep.result(f"EXAM recall at budget {k}", round(float(np.median(BR[k])), 4))

# %%
dv = {"Boosted trees, pre-event columns": DS["cv_pr_pre"], "Boosted trees, everything": DS["cv_pr_all"], "Boosted trees, no balance column": DS["cv_pr_nobal"], rule_n: DS["cv_pr_rules"]}
fig, ax = plt.subplots(figsize=(9, 3.9)); x = np.arange(len(dv)); ax.bar(x - .2, list(dv.values()), .4, color=BLUE, label="development folds (mean)"); ax.bar(x + .2, [ap[k] for k in dv], .4, color=RED, label="exam")
ax.set_xticks(x, [k.replace("Boosted trees, ", "Boosted,\n") for k in dv], fontsize=8); ax.set_ylabel("PR score"); ax.legend(); ax.set_title("Development estimate against the exam")
gap = {k: ap[k] - dv[k] for k in dv}; worst = min(gap, key=gap.get)
rep.fig(fig, "dev_vs_exam", "Exam minus development PR: " + "; ".join(f"{k} {v:+.3f}" for k, v in gap.items()) + f". " + pick(abs(gap[HEAD]) < .05, "The headline model lands close to its development estimate. PR score depends on how common fraud is, and fraud is far more common in the exam, so gaps between the two periods are partly a change of fraud rate.", f"The headline model moved by {gap[HEAD]:+.3f}, a sign that development was {'optimistic' if gap[HEAD] < 0 else 'pessimistic'}."), SEC)

# %% [markdown]
# ## 4. The leak question, answered on fresh data
# **Why:** in notebook 02 the post-event columns lifted the score. If the model that uses them wins big on the exam too, the information is real but unusable live; the live-usable score is the pre-event one.

# %%
rk = {k: np.array([topk(y, pred[k], w, sh)[0] for sh in (.001, .002, .005, .01, .02)]) for k in list(pred)[:3]}
fig, ax = plt.subplots(figsize=(8, 4)); 
for (k, v), c in zip(rk.items(), [BLUE, RED, GREEN]): ax.plot([.1, .2, .5, 1, 2], v, marker="o", color=c, label=k)
ax.set_xscale("log"); ax.set_xlabel("share of real transactions reviewed (%)"); ax.set_ylabel("share of fraud found"); ax.legend(fontsize=8); ax.set_title("Exam: fraud found against review effort")
all_v, pre_v, nb_v = ap["Boosted trees, everything"], ap[HEAD], ap["Boosted trees, no balance column"]
rep.fig(fig, "exam_budget_curves", f"At 0.5% review, recall is {rk[HEAD][2]:.2f} for the pre-event model, {rk['Boosted trees, everything'][2]:.2f} with post-event columns added, and {rk['Boosted trees, no balance column'][2]:.2f} with no balance column. PR scores: {pre_v:.3f}, {all_v:.3f}, {nb_v:.3f}. " + pick(all_v - pre_v > .05, "Post-event columns lift the exam score, but they are not available live.", "Post-event columns add little on top of the pre-event ones.") + f" Fraud is {np.average(y, weights=w)*100:.2f}% of real exam traffic and the budget is {BUDGET*100:.1f}%, so no model can find more than {min(1, BUDGET/np.average(y, weights=w))*100:.0f}% of fraud at this budget; equal recall means every reviewed row was fraud.", SEC)

# %% [markdown]
# ## 5. What a day of alerts looks like
# **Why:** the model gives a number per row. An analyst needs a rule: alert when the score passes a line. The line was chosen in notebook 02 from development data only (it spends the 0.5% budget there). Here I apply it unchanged to the exam and count what happens at real scale.

# %%
thr = DS["threshold"]; alert = p0 >= thr
tp, fp, fn, tn = [float(w[m].sum()) for m in (alert & (y == 1), alert & (y == 0), ~alert & (y == 1), ~alert & (y == 0))]
fig, ax = plt.subplots(figsize=(6, 4.2)); cm = np.array([[tp, fp], [fn, tn]]); ax.imshow(np.log10(cm + 1), cmap="Blues"); ax.grid(False)
ax.set_xticks([0, 1], ["fraud", "normal"]); ax.set_yticks([0, 1], ["alerted", "not alerted"]); ax.set_xlabel("what the row really is"); ax.set_title("Exam confusion counts at real scale")
for (i, j), v in np.ndenumerate(cm): ax.text(j, i, n_(v), ha="center", va="center", fontsize=11, color="white" if np.log10(v + 1) > np.log10(cm.max() + 1) * .6 else "black")
a_rate = (tp + fp) / w.sum(); prec_, rec_ = ratio(tp, tp + fp), ratio(tp, tp + fn)
rep.fig(fig, "confusion_real_scale", f"At the development threshold ({thr:.3f}) the exam alerts on {pct(a_rate, 2)} of real in-scope rows ({n_(tp + fp)} alerts): {n_(tp)} are fraud (precision {pct(prec_, 1)}) and {n_(fn)} frauds are missed (recall {pct(rec_, 1)}). Counts are sample rows times weights.", SEC)
rep.result("exam alert precision %", round(100 * prec_, 1)); rep.result("exam alert recall %", round(100 * rec_, 1)); rep.result("exam alert share of traffic %", round(100 * a_rate, 3))

# %%
hr = ex.assign(alert=alert).groupby("hour").apply(lambda g: pd.Series({"alerts": g.w[g.alert].sum(), "true": (g.w * g.is_fraud)[g.alert].sum(), "missed": (g.w * g.is_fraud)[~g.alert].sum()}))
nd = max(ex.step.max() - ex.step.min() + 1, 24) / 24
fig, ax = plt.subplots(figsize=(10, 3.9)); ax.bar(hr.index, (hr.alerts - hr.true) / nd, color=GREY, label="false alerts"); ax.bar(hr.index, hr.true / nd, bottom=(hr.alerts - hr.true) / nd, color=RED, label="true frauds caught"); ax.set_xlabel("hour of day"); ax.set_ylabel("alerts per day (real scale)"); ax.legend(); ax.set_title("Analyst workload through the day")
busy = int(hr.alerts.idxmax())
rep.fig(fig, "alerts_by_hour", f"Average alerts per day: {hr.alerts.sum()/nd:,.0f}, of which {hr.true.sum()/nd:,.1f} are real frauds (alerts rounded to whole numbers, frauds to one decimal). The busiest hour is {busy}:00 with {hr.alerts.max()/nd:,.0f} alerts a day. " + pick(hr.alerts.max() > 2 * hr.alerts.mean(), "Staffing should follow the evening/night peak.", "Alerts are spread fairly evenly over the day."), SEC)

# %%
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9)); bins_ = np.linspace(0, 1, 41)
ax[0].hist(p0[y == 0], bins=bins_, weights=w[y == 0], color=BLUE, alpha=.8); ax[0].set_yscale("log"); ax[0].set_title("Scores of normal rows (real-scale counts)"); ax[0].set_xlabel("model score")
ax[1].hist(p0[y == 1], bins=bins_, color=RED, alpha=.8); ax[1].set_yscale("log"); ax[1].set_title("Scores of fraud rows"); ax[1].set_xlabel("model score")
mid_f = float(((p0[y == 1] > .2) & (p0[y == 1] < .8)).mean()); lowf = float((p0[y == 1] < thr).mean())
rep.fig(fig, "score_separation", f"{pct(1 - lowf, 1)} of exam frauds score at or above the alert line ({int((p0[y == 1] < thr).sum())} of {int((y == 1).sum())} fall below it) and {pct(mid_f, 1)} sit in the middle (0.2 to 0.8). " + pick(lowf > .3, "A large block of frauds hides among low scores: the model cannot see them.", "Fraud scores pile up on the high side."), SEC)

# %% [markdown]
# ## 6. Are the probabilities believable?
# **Why:** a score of 0.9 should mean "9 in 10 like this are fraud". The model trained on a sample with too many frauds, so its raw scores over-state fraud by the thinning factor. I first correct them with the standard odds adjustment (`to_real_prob`), then compare predicted with observed rates in groups of rows.

# %%
pr_ = to_real_prob(p0, share); edges = np.array([0, 1e-4, 1e-3, 5e-3, .02, .1, .3, .6, 1.0001]); g = pd.cut(pr_, edges, include_lowest=True)
def _grp(d):
    if d.w.sum() <= 0: return pd.Series({"pred": np.nan, "obs": np.nan, "n": 0, "wn": 0.0})  # empty score band
    return pd.Series({"pred": np.average(d.p, weights=d.w), "obs": np.average(d.y, weights=d.w), "n": len(d), "wn": d.w.sum()})
cb = pd.DataFrame({"g": g, "p": pr_, "y": y, "w": w}).groupby("g", observed=False).apply(_grp); cb = cb[cb.n > 0]; cb = cb[cb.n >= 5] if (cb.n >= 5).any() else cb  # tiny smoke samples can leave every band small
fig, ax = plt.subplots(figsize=(5.8, 5.2)); ax.plot([1e-5, 1], [1e-5, 1], color=GREY, ls="--"); ax.scatter(cb.pred.clip(lower=1e-6), cb.obs.clip(lower=1e-6), s=np.sqrt(cb.n) * 6, color=BLUE); ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("predicted fraud probability (real-traffic scale)"); ax.set_ylabel("observed fraud rate"); ax.set_title("Calibration on the exam")
gap_c = float(np.average(np.abs(np.log10(cb.pred.clip(lower=1e-6)) - np.log10(cb.obs.clip(lower=1e-6))), weights=cb.n)) if len(cb) and cb.n.sum() > 0 else 0.0  # smoke samples can leave no scored group
rep.fig(fig, "calibration", f"Across {len(cb)} score groups the typical gap between predicted and observed rates is a factor of {10**gap_c:.1f} (points on the dashed line mean a perfect match; bubble size is the number of rows). " + pick(len(cb) >= 5, "Treat the scores as a ranking; this check does not certify them as real-traffic probabilities.", f"Only {len(cb)} groups hold enough rows, because scores pile up at the two ends, so this figure cannot say how good the probabilities are. Use the scores for ranking only."), SEC)

# %% [markdown]
# ## 7. Where the model goes wrong
# **Why:** an average hides which kinds of fraud slip through. Compare frauds the alert caught with frauds it missed, then look at what the false alerts look like.

# %%
f = ex[y == 1].assign(caught=alert[y == 1]); mc, ms_ = f[f.caught], f[~f.caught]
fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
ax[0].boxplot([np.log10(mc.amount.clip(lower=1)), np.log10(ms_.amount.clip(lower=1))] if len(ms_) else [np.log10(mc.amount.clip(lower=1))], showfliers=False); ax[0].set_xticklabels(["caught", "missed"][:2 if len(ms_) else 1]); ax[0].set_title("log10 amount")
t = f.groupby("type").caught.agg(["mean", "size"]); ax[1].bar(t.index, t["mean"], color=BLUE); ax[1].set_ylim(0, 1); ax[1].set_title("Share of frauds caught by type"); [ax[1].text(i, v, f"n={n}", ha="center", va="bottom", fontsize=8) for i, (v, n) in enumerate(zip(t["mean"], t["size"]))]
cols3 = ["amount_eq_old", "dest_zero_old", "dest_new"]; ax[2].bar(np.arange(3) - .2, [mc[c].mean() if len(mc) else 0 for c in cols3], .4, color=GREEN, label="caught"); ax[2].bar(np.arange(3) + .2, [ms_[c].mean() if len(ms_) else 0 for c in cols3], .4, color=RED, label="missed"); ax[2].set_xticks(range(3), cols3, fontsize=8); ax[2].legend(); ax[2].set_title("Share of frauds with the feature")
rep.fig(fig, "missed_vs_caught", f"{len(ms_)} sample frauds are missed and {len(mc)} caught. Median amount: caught {money(mc.amount.median() if len(mc) else 0)}, missed {money(ms_.amount.median() if len(ms_) else 0)}. Missed frauds have 'sender emptied' in {pct(ms_.amount_eq_old.mean() if len(ms_) else 0, 0)} of cases against {pct(mc.amount_eq_old.mean() if len(mc) else 0, 0)} for caught ones. {pct((ms_.amount == 0).mean() if len(ms_) else 0, 0)} of the missed frauds have an amount of zero.", SEC)

# %%
fpp = ex[alert & (y == 0)]; nn = ex[(y == 0)]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9)); cl = ["amount_eq_old", "dest_zero_old", "dest_new", "is_transfer"]
ax[0].bar(np.arange(4) - .2, [np.average(nn[c], weights=nn.w) for c in cl], .4, color=BLUE, label="all normal rows"); ax[0].bar(np.arange(4) + .2, [fpp[c].mean() if len(fpp) else 0 for c in cl], .4, color=ORANGE, label="false alerts"); ax[0].set_xticks(range(4), cl, fontsize=8); ax[0].legend(); ax[0].set_title("What false alerts look like")
amt = [(np.log10(ex[y == 1].amount.clip(lower=1)), RED, "frauds")] + ([(np.log10(fpp.amount.clip(lower=1)), ORANGE, "false alerts")] if len(fpp) else [])
eb = np.histogram_bin_edges(np.concatenate([v for v, *_ in amt]), bins=30)
for v, c_, lab in amt: ax[1].hist(v, bins=eb, weights=np.full(len(v), 1 / len(v)), histtype="step", lw=1.8, color=c_, label=f"{lab} (n={len(v):,})")
ax[1].legend(); ax[1].set_ylabel("share of the group"); ax[1].set_title("Amount (log10)")
share_fp_big = (fpp.amount_eq_old.mean() if len(fpp) else 0)
fa_txt = ("No sample normal row triggers an alert, so there is no false-alert profile to describe; the figure shows the normal rows only." if len(fpp) == 0 else
          f"{n_(len(fpp))} sample normal rows trigger alerts (about {n_(fpp.w.sum())} at real scale). {pct(share_fp_big, 0)} of them also empty the sender's account against {pct(np.average(nn.amount_eq_old, weights=nn.w), 1)} of all normal rows" + (", so false alerts are mostly look-alike cash-outs." if share_fp_big > .5 else ", so they do not mostly look like the fraud pattern."))
rep.fig(fig, "false_alert_profile", fa_txt, SEC)

# %%
bt = {t_: (average_precision_score(y[(ex.type == t_).values], p0[(ex.type == t_).values], sample_weight=w[(ex.type == t_).values]) if y[(ex.type == t_).values].sum() > 1 else np.nan, topk(y[(ex.type == t_).values], p0[(ex.type == t_).values], w[(ex.type == t_).values])[0] if y[(ex.type == t_).values].sum() > 1 else np.nan) for t_ in D.SCOPE}
fig, ax = plt.subplots(figsize=(7, 3.8)); x = np.arange(2); ax.bar(x - .2, [bt[t_][0] for t_ in D.SCOPE], .4, color=BLUE, label="PR score"); ax.bar(x + .2, [bt[t_][1] for t_ in D.SCOPE], .4, color=RED, label=f"recall at {BUDGET*100:.1f}% (within the type)"); ax.set_xticks(x, D.SCOPE); ax.legend(); ax.set_ylim(0, 1.05); ax.set_title("Exam scores by transaction type")
bw = max(D.SCOPE, key=lambda t_: -1 if np.isnan(bt[t_][0]) else bt[t_][0])
rep.fig(fig, "exam_by_type", "PR score by type: " + "; ".join(f"{t_} {bt[t_][0]:.3f}" for t_ in D.SCOPE) + f". The model is stronger on {bw}.", SEC)

# %%
mn = {"fraud money caught": [], "fraud rows caught": []}; sh = [.001, .002, .005, .01, .02]
o = np.argsort(-p0, kind="stable"); cw = np.cumsum(w[o]); amt_f = (w * y * ex.amount.values)[o]; rows_f = (w * y)[o]
for q in sh:
    i = min(np.searchsorted(cw, q * w.sum()), len(o) - 1); mn["fraud money caught"].append(amt_f[:i + 1].sum() / amt_f.sum()); mn["fraud rows caught"].append(rows_f[:i + 1].sum() / rows_f.sum())
fig, ax = plt.subplots(figsize=(7.5, 3.9)); ax.plot([q * 100 for q in sh], mn["fraud rows caught"], marker="o", color=BLUE, label="share of fraud transactions"); ax.plot([q * 100 for q in sh], mn["fraud money caught"], marker="s", color=GREEN, label="share of fraud money"); ax.set_xscale("log"); ax.set_xlabel("share of real transactions reviewed (%)"); ax.legend(); ax.set_title("Counting transactions against counting money")
rep.fig(fig, "money_vs_count", f"At a 0.5% budget the model finds {pct(mn['fraud rows caught'][2], 0)} of fraud transactions and {pct(mn['fraud money caught'][2], 0)} of fraud money. " + pick(mn["fraud money caught"][2] > mn["fraud rows caught"][2], "The frauds ranked first are the bigger ones: they hold a larger share of the money than of the transactions.", "Large frauds are no easier to find than small ones.") + f" At this budget the count is limited by the budget itself (fraud is {np.average(y, weights=w)*100:.2f}% of traffic), so judge the two lines by the gap between them.", SEC)

# %%
win = ex.assign(alert=alert, day=(ex.step - ex.step.min()) // 24).groupby("day").apply(lambda g: pd.Series({"recall": ratio((g.w * g.is_fraud)[g.alert].sum(), (g.w * g.is_fraud).sum()), "frauds": g.is_fraud.sum()}))
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.bar(win.index, win.recall, color=BLUE); ax.set_xlabel("day of the exam period"); ax.set_ylabel("recall at the fixed threshold"); ax.set_ylim(0, 1.05); ax.set_title("Does the model decay through the exam?")
sl_ = np.polyfit(win.index, win.recall.fillna(0), 1)[0] if len(win) > 1 else 0
rep.fig(fig, "recall_by_exam_day", f"Daily recall runs from {win.recall.min():.2f} to {win.recall.max():.2f}; the fitted trend is {sl_:+.3f} per day. " + pick(abs(sl_) * len(win) < .1, "There is no clear decay across these days.", "Recall drifts across the exam, so a live system would need monitoring and retraining."), SEC)

# %% [markdown]
# ## 8. What does the model rely on? Two methods
# **Why:** one method can mislead. **Permutation importance** shuffles one column and measures how much the PR score drops. **SHAP** splits each prediction into per-column pushes up or down. If the two methods agree on the top columns, I trust the story more. Both are run on the headline pre-event model.

# %%
rng = np.random.default_rng(7); X = ex[PRE].copy(); base_pr = average_precision_score(y, p0, sample_weight=w); perm = {}
with stage("permutation", 600):
    for c in PRE:
        d = []
        for _ in range(3): Xp = X.copy(); Xp[c] = rng.permutation(Xp[c].values); d.append(base_pr - average_precision_score(y, M["boost_pre"].predict_proba(Xp)[:, 1], sample_weight=w))
        perm[c] = np.mean(d)
pi = pd.Series(perm).sort_values()
fig, ax = plt.subplots(figsize=(8, 5)); ax.barh(pi.index, pi.values, color=BLUE); ax.set_xlabel("PR score lost when the column is shuffled"); ax.set_title("Permutation importance (exam rows)")
rep.fig(fig, "permutation_importance", f"Shuffling '{pi.index[-1]}' costs {pi.iloc[-1]:.3f} PR, then '{pi.index[-2]}' {pi.iloc[-2]:.3f} and '{pi.index[-3]}' {pi.iloc[-3]:.3f}. {int((pi > .005).sum())} of {len(pi)} columns cost more than 0.005. Columns that overlap (for example amount and old_orig) share credit, so each looks smaller than the pair really is.", SEC)

# %%
import shap
fr_i = np.where(y == 1)[0]; no_i = np.where(y == 0)[0]; r2 = np.random.default_rng(1)
pick_i = np.concatenate([r2.choice(fr_i, min(len(fr_i), 400), replace=False), r2.choice(no_i, min(len(no_i), 2000 - min(len(fr_i), 400)), replace=False)])
Xs = ex[PRE].iloc[pick_i]
with stage("shap", 900):
    try:
        sv = shap.TreeExplainer(M["boost_pre"])(Xs).values
        how = "TreeExplainer"
    except Exception as e:
        print("TreeExplainer not available for this model/version (", type(e).__name__, "): using the model-agnostic explainer on log-odds")
        f_ = lambda a: M["boost_pre"].decision_function(pd.DataFrame(a, columns=PRE)) if hasattr(M["boost_pre"], "decision_function") else np.log(np.clip(M["boost_pre"].predict_proba(pd.DataFrame(a, columns=PRE))[:, 1], 1e-6, 1 - 1e-6) / (1 - np.clip(M["boost_pre"].predict_proba(pd.DataFrame(a, columns=PRE))[:, 1], 1e-6, 1 - 1e-6)))
        sv = shap.Explainer(f_, Xs.iloc[:100].values, algorithm="permutation")(Xs.values, max_evals=2 * len(PRE) + 1).values; how = "permutation explainer"
if sv.ndim == 3: sv = sv[..., -1]
ms_v = pd.Series(np.abs(sv).mean(0), index=PRE).sort_values()
fig, ax = plt.subplots(figsize=(8, 5)); ax.barh(ms_v.index, ms_v.values, color=ORANGE); ax.set_xlabel("mean absolute SHAP value (log-odds)"); ax.set_title(f"SHAP importance ({how}, {len(Xs)} rows)")
rep.fig(fig, "shap_importance", f"On {len(Xs)} exam rows (up to 400 frauds plus normals, so frauds weigh more than in real traffic) the biggest average pushes come from '{ms_v.index[-1]}', '{ms_v.index[-2]}' and '{ms_v.index[-3]}'.", SEC)
fig = plt.figure(figsize=(8, 5.5)); shap.summary_plot(sv, Xs, show=False, max_display=12, plot_size=None); plt.title("SHAP: which way each column pushes (red = high value)")
rep.fig(plt.gcf(), "shap_beeswarm", f"Each dot is an exam row. For '{ms_v.index[-1]}' high values push the score {pick(np.corrcoef(Xs[ms_v.index[-1]], sv[:, PRE.index(ms_v.index[-1])])[0, 1] > 0, 'up', 'down')} (correlation of value and push {np.corrcoef(Xs[ms_v.index[-1]], sv[:, PRE.index(ms_v.index[-1])])[0, 1]:+.2f}).", SEC)

# %%
rho = spearmanr(pi.reindex(PRE).values, ms_v.reindex(PRE).values)[0]; top_p, top_s = set(pi.index[-4:]), set(ms_v.index[-4:])
fig, ax = plt.subplots(figsize=(6, 5.2)); ax.scatter(pi.reindex(PRE).rank(), ms_v.reindex(PRE).rank(), color=BLUE)
tied = [c for c in PRE if pi[c] <= 1e-9]
for c in PRE:
    if c not in tied: ax.annotate(c, (pi.reindex(PRE).rank()[c], ms_v.reindex(PRE).rank()[c]), fontsize=7, xytext=(3, 3), textcoords="offset points")
if tied: ax.text(.02, .02, "tied at zero cost when shuffled (all share one x rank):\n" + "\n".join(textwrap.wrap(", ".join(tied), 60)), transform=ax.transAxes, fontsize=7, va="bottom")
ax.set_xlabel("rank by permutation importance"); ax.set_ylabel("rank by SHAP"); ax.set_title("Do the two methods agree?")
rep.fig(fig, "importance_agreement", f"Rank correlation between the two methods is {rho:.2f}. They share {len(top_p & top_s)} of their top four columns ({', '.join(sorted(top_p & top_s)) or 'none'}). " + f"{int((pi <= 1e-9).sum())} of {len(pi)} columns cost nothing when shuffled and tie at the bottom of the permutation ranking, so the middle of the plot compares ties. " + pick(rho > .7, "The two methods tell the same story at the top.", "The methods disagree on the order, so only the overlap should be trusted."), SEC)
rep.result("importance rank agreement (spearman)", round(float(rho), 3)); rep.result("top column permutation", pi.index[-1]); rep.result("top column SHAP", ms_v.index[-1])

# %%
top3 = list(pi.index[-3:][::-1]); Xpd = ex[PRE].astype(float).sample(min(4000, len(ex)), random_state=0); fig, ax = plt.subplots(1, 3, figsize=(14, 3.6), gridspec_kw={"wspace": .45}); notes = []
for a, c in zip(ax, top3):
    pdp = partial_dependence(M["boost_pre"], Xpd, [c], grid_resolution=25, kind="average"); gv = pdp["grid_values"][0]; av = pdp["average"][0]
    a.plot(gv, av, color=BLUE); a.set_xlabel(c); a.set_ylabel("average model score"); a.set_title(f"Effect of {c}")
    if len(np.unique(gv)) <= 2: a.set_xticks(np.unique(gv))
    elif gv.max() / max(abs(gv).min(), 1e-9) > 1e3: a.set_xscale("symlog")
    notes.append(f"{c}: {av[0]:.2f} at {gv[0]:.3g} to {av[-1]:.2f} at {gv[-1]:.3g}")
rep.fig(fig, "partial_dependence", "Average model score as one column varies, all else as observed: " + "; ".join(notes) + ". Flat stretches mean the model ignores that range.", SEC)

# %% [markdown]
# ## 9. The rule list on the exam
# **Why:** the point of a short rule list is that a person can read and challenge it. Here are its honest exam numbers, next to the boosted model.

# %%
tr_ = M["rules"]; rt = rule_table(tr_, ex, READABLE); rt["real_rows"] = rt.real_rows.round(0).astype(int); rt["precision"] = rt.precision.round(3); rt["share_of_all_fraud"] = rt.share_of_all_fraud.round(3)
fig, ax = plt.subplots(figsize=(12, .8 * len(rt) + 1)); ax.axis("off"); tb = ax.table(cellText=[[wrap(r_[0])] + list(r_[1:]) for r_ in rt.values], colLabels=["rule", "rows hit", "% fraud", "% of all fraud"], loc="center", cellLoc="left", colWidths=[.58, .12, .15, .15]); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 2.6)
t1 = rt.iloc[0]; rl_cov = float(rt[rt.precision >= .5].share_of_all_fraud.sum())
rep.fig(fig, "rule_list_exam", f"Rules with at least 50% precision on the exam cover {pct(rl_cov, 0)} of all fraud. The sharpest rule ('{t1.rule}') is {pct(t1.precision, 0)} fraud over {n_(t1.real_rows)} real rows. Rule list PR {ap[rule_n]:.3f} against boosted trees {ap[HEAD]:.3f}.", SEC)

# %% [markdown]
# ## 10. Scoreboard
# **Why:** one table with everything, so a reader does not have to compare many charts.

# %%
tab = pd.DataFrame({k: {"PR score": ap[k], "PR range": f"{rng_(B[k])[0]:.3f} to {rng_(B[k])[1]:.3f}", "recall at 0.5% budget": float(np.median(BR[k])), "precision in slice": topk(y, allp[k], w)[1],
                         "AUC": roc_auc_score(y, allp[k], sample_weight=w)} for k in names}).T
print(tab)
fig, ax = plt.subplots(figsize=(12, .5 * len(tab) + 1)); ax.axis("off")
tb = ax.table(cellText=[[k] + [f"{v:.3f}" if isinstance(v, float) else v for v in r] for k, r in zip(tab.index, tab.values)], colLabels=["model"] + list(tab.columns), loc="center", cellLoc="left"); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.auto_set_column_width(list(range(len(tab.columns) + 1))); tb.scale(1, 1.5)
best_model = tab["PR score"].astype(float).idxmax()
rep.fig(fig, "final_scoreboard", f"Best exam PR score: {best_model} ({tab.loc[best_model, 'PR score']:.3f}). Headline pre-event model: PR {ap[HEAD]:.3f} ({tab.loc[HEAD, 'PR range']}), recall at the 0.5% budget {tab.loc[HEAD, 'recall at 0.5% budget']:.2f}. Simple baselines: " + "; ".join(f"{k} {ap[k]:.3f}" for k in base) + f". The simple rule '{max(base, key=lambda k: ap[k])}' reaches {max(ap[k] for k in base):.3f}, so the model's lead over the best plain rule is {ap[HEAD] - max(ap[k] for k in base):+.3f} PR.", SEC)
print("figures total:", rep.count())
