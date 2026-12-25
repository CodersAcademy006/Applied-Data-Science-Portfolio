# %% [markdown]
# # Backblaze Drive Stats, part 3: the final exam, the money, and what the model learned
#
# **What is sealed here.** The exam rows are later days than anything used for development, and they belong to drives that never appeared in development (chosen by a hash of the serial number). Notebook 02 froze the model family, settings, features, alert budget and alarm threshold in `reports/chosen.json`. This notebook trains once on the development data, scores the exam **once**, and reports whatever comes out.
#
# **Words used here**
# * **Bootstrap range**: I redraw whole drives (with all their days) 200 times and recompute each metric. The middle 95% of the redraws is the range. It shows how much the answer could move if the exam had held different drives.
# * **Permutation importance**: shuffle one column and see how much the score drops. A big drop means the model leans on that column.
# * **SHAP**: for each prediction, how much each column pushed the risk up or down.
# * **Partial dependence**: set one column to a value for everybody, average the predicted risk, repeat for a grid of values.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from sklearn.metrics import precision_recall_curve
from reportkit import Report, stage
from data import SMOKE, OUT, MAKER_COLOR, prepare, dev_exam, split_dates, thin, HORIZON, smart_id
from pred import *
rep = Report(OUT)
SEED = 42
CH = json.loads((rep.dir / "chosen.json").read_text())
print("frozen choices:", {k: v for k, v in CH.items() if k != "features"})
T, days, lab, log = prepare(); lab = add_features(lab); del days
dev, exam = dev_exam(lab); del lab
assert dev.date.max() + pd.Timedelta(days=HORIZON) < exam.date.min() and set(dev.serial_number).isdisjoint(set(exam.serial_number))
FEATS = CH["features"]
dev_t = thin(dev, CH["frac"], seed=SEED).reset_index(drop=True)
print(f"train rows {len(dev_t):,}; exam rows {len(exam):,} ({int(exam.y.sum()):,} positive) from {exam.serial_number.nunique():,} drives, {exam.date.min().date()} to {exam.date.max().date()}")

# %% [markdown]
# ## 1. Open the exam (once)

# %%
with stage("fit", 900):
    champ = make_from_name(CH["config"]).fit(dev_t[FEATS], dev_t.y, dev_t.weight)
    other_name = CH["lr_config"] if CH["config"].startswith("Boost") else CH["boost_config"]
    other = make_from_name(other_name).fit(dev_t[FEATS], dev_t.y, dev_t.weight)
    boost = champ if CH["config"].startswith("Boost") else other
Xe, ye, we = exam[FEATS], exam.y.to_numpy(), exam.weight.to_numpy()
scores = {"champion": champ.predict_proba(Xe), "other family": other.predict_proba(Xe), "rule: number of counters above 0": exam.rule_hits.to_numpy(float),
          "age only": exam.age_years.fillna(0).to_numpy(float)}
thr = {"champion": CH["threshold"], "rule: number of counters above 0": 1.0,
       "age only": threshold_for_budget(dev.age_years.fillna(0).to_numpy(float), dev.weight.to_numpy(), CH["budget"])}
(rep.dir / "exam_opened.json").write_text(json.dumps({"opened": time.ctime(), "rows": len(exam)}))
EX = {n: {"AP": w_ap(ye, s, we), "AUC": w_auc(ye, s, we)} for n, s in scores.items()}
print(pd.DataFrame(EX).T.round(4))

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.4)); p0 = np.average(ye, weights=we)
col = {}
for n, s in scores.items():
    p, r, _ = precision_recall_curve(ye, s, sample_weight=we); col[n] = ax.plot(r, p, label=f"{n} (AP {EX[n]['AP']:.3f})", lw=1.8)[0].get_color()
for n in thr:
    a = alarm_stats(exam, scores[n], thr[n]); ax.scatter(a["row_recall"], a["precision"], s=60, zorder=4, edgecolor="k", color=col[n])
ax.axhline(p0, color="k", ls=":"); ax.set_yscale("log"); ax.set_xlabel("recall"); ax.set_ylabel("precision"); ax.set_title("Final exam: precision against recall (dots = the frozen alarm levels)"); ax.legend(fontsize=8)
rep.fig(fig, "exam_pr_curves", f"Exam average precision: " + ", ".join(f"{n} {v['AP']:.3f}" for n, v in EX.items()) + f". No skill would score {p0:.4f}. " + (f"The other model family scored {'higher' if EX['other family']['AP'] > EX['champion']['AP'] else 'lower'} than the champion on the exam (gap {EX['other family']['AP'] - EX['champion']['AP']:+.3f}); the champion was frozen on development data and is not swapped after seeing the exam. " if 'other family' in EX else "") + "Dots mark each policy at its frozen alarm level (chosen on development data, never tuned on the exam).", "6. Final exam")
rep.result("EXAM AP champion", float(EX["champion"]["AP"])); rep.result("EXAM AUC champion", float(EX["champion"]["AUC"])); rep.result("EXAM AP best baseline rule", float(max(EX["rule: number of counters above 0"]["AP"], EX["age only"]["AP"])))
rep.result("EXAM AP no skill", float(p0))

# %% [markdown]
# ## 2. Headline numbers with bootstrap ranges

# %%
with stage("bootstrap", 900):
    BS = {n: cluster_bootstrap(exam, scores[n], thr[n], n=200, seed=1) for n in thr}
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6)); mets = [("AP", "average precision"), ("precision", "precision of an alarm day"), ("drive_recall", "share of failing drives alarmed"), ("healthy_alarmed", "share of healthy drives alarmed")]
for a_, (m, t) in zip(ax, mets):
    for i, n in enumerate(thr):
        lo, hi = ci(BS[n][m]); v = BS[n][m].median(); a_.errorbar(v, i, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="o", capsize=4)
    a_.set_yticks(range(len(thr))); a_.set_yticklabels(list(thr) if a_ is ax[0] else [], fontsize=8); a_.set_title(t, fontsize=9)
ch = {m: ci(BS["champion"][m]) for m, _ in mets}; rl = {m: ci(BS["rule: number of counters above 0"][m]) for m, _ in mets}
ov = lambda m: ch[m][0] <= rl[m][1] and rl[m][0] <= ch[m][1]
rep.fig(fig, "exam_bootstrap_ranges", f"Champion: AP {EX['champion']['AP']:.3f} on the full exam (95% range from drive redraws {ch['AP'][0]:.3f} to {ch['AP'][1]:.3f}), catches {100*BS['champion'].drive_recall.median():.0f}% of failing drives (range {100*ch['drive_recall'][0]:.0f} to {100*ch['drive_recall'][1]:.0f}) while alarming {100*BS['champion'].healthy_alarmed.median():.1f}% of healthy drives. The counter rule: AP {EX['rule: number of counters above 0']['AP']:.3f}, recall {100*BS['rule: number of counters above 0'].drive_recall.median():.0f}%. The AP ranges {'overlap, so the exam cannot separate them' if ov('AP') else 'do not overlap, so the model is better than the rule on this exam'}.", "6. Final exam")
rep.result("EXAM drive recall champion", float(BS["champion"].drive_recall.median())); rep.result("EXAM drive recall rule", float(BS["rule: number of counters above 0"].drive_recall.median()))
rep.result("EXAM median lead days champion", float(BS["champion"].median_lead.median()))

# %%
dev_ap = rep.res.get("dev champion AP", np.nan); lo, hi = ci(BS["champion"].AP)
real_alerts = alarm_stats(exam, scores["champion"], thr["champion"])["alerts_per_1000_drive_days"]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
ax[0].bar(["development folds\n(out-of-fold)", "final exam"], [dev_ap, EX["champion"]["AP"]], yerr=[[0, max(EX["champion"]["AP"] - lo, 0)], [0, max(hi - EX["champion"]["AP"], 0)]], color=["#4c78a8", "#c0392b"], capsize=4); ax[0].set_ylabel("average precision"); ax[0].set_title("Does the score survive new days and new drives?")
ax[1].bar(["budget chosen\non development", "alerts rung\non the exam"], [CH["budget"], real_alerts], color=["#4c78a8", "#c0392b"]); ax[1].set_ylabel("alerts per 1,000 drive-days"); ax[1].set_title("Did the threshold keep its alert rate?")
rep.fig(fig, "dev_vs_exam", f"Development AP {dev_ap:.3f} against exam AP {EX['champion']['AP']:.3f} (range {lo:.3f} to {hi:.3f}): the exam is {'inside' if lo <= dev_ap <= hi else 'outside'} the range around the development number. The frozen threshold was meant to ring {CH['budget']:g} alerts per 1,000 drive-days and rang {real_alerts:.1f} on the exam, a {'stable' if abs(real_alerts / CH['budget'] - 1) < .2 else 'shifted'} alert rate ({100*(real_alerts / CH['budget'] - 1):+.0f}% against the budget).", "6. Final exam")

# %% [markdown]
# ## 3. Lead time and timing

# %%
g = drive_alarms(exam, scores["champion"], thr["champion"]); f_ = g[g.fail]; ld = f_.lead.where(f_.alarmed)
fig, ax = plt.subplots(1, 2, figsize=(12, 3.7))
ax[0].hist(ld.dropna().clip(0, 60), bins=np.arange(0, 63, 3), color="#1b9e77"); ax[0].set_xlabel("days between first alarm and failure (capped at 60)"); ax[0].set_ylabel("failing drives")
xs = np.arange(0, 61); ax[1].plot(xs, [(ld >= x).sum() / max(len(f_), 1) * 100 for x in xs], color="#1b9e77", lw=2); ax[1].set_xlabel("at least this many days of warning"); ax[1].set_ylabel("% of all failing drives")
need = {d: (ld >= d).sum() / max(len(f_), 1) for d in (1, 7, 14, 30)}
rep.fig(fig, "exam_lead_time", f"Of {len(f_)} failing exam drives, {100*f_.alarmed.mean():.0f}% rang the alarm at least once; the median warning among those was {ld.median():.0f} days. Share of ALL failing drives with at least 1 / 7 / 14 / 30 days of warning: {100*need[1]:.0f}% / {100*need[7]:.0f}% / {100*need[14]:.0f}% / {100*need[30]:.0f}%.", "6. Final exam")

# %%
h_end = exam.loc[exam.weight > 1, "date"].max()      # healthy drives have no rows after (last date - 30 days); later weeks hold failed drives only, so their weighted alert rate is meaningless
ex2 = exam[exam.date <= h_end].assign(alarm=(scores["champion"] >= thr["champion"])[(exam.date <= h_end).to_numpy()], wk=lambda d: d.date.dt.to_period("W").dt.start_time)
wk = ex2.groupby("wk").apply(lambda d: pd.Series({"alerts": 1000 * np.average(d.alarm, weights=d.weight), "fails": d.loc[d.y == 1, "serial_number"].nunique()}))
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.bar(wk.index, wk.alerts, width=5, color="#4c78a8"); ax.set_ylabel("alerts per 1,000 drive-days"); ax2 = ax.twinx(); ax2.plot(wk.index, wk.fails, "o-", color="#c0392b"); ax2.set_ylabel("drives with a failure ahead", color="#c0392b"); ax2.set_ylim(0, wk.fails.max() * 1.1); ax2.grid(False); fig.autofmt_xdate()
rep.fig(fig, "exam_weekly_alerts", f"Weeks after {h_end.date()} are left out because healthy drives have no usable rows there. Weekly alert rate ranges from {wk.alerts.min():.1f} to {wk.alerts.max():.1f} per 1,000 drive-days (mean {wk.alerts.mean():.1f}). Correlation between weekly alerts and weekly drives about to fail: {np.corrcoef(wk.alerts, wk.fails)[0,1] if len(wk) > 2 else np.nan:.2f}. The bars show whether the alert rate stayed steady over the exam weeks.", "6. Final exam")

# %%
pos = scores["champion"][ye == 1]; neg = scores["champion"][ye == 0]; wn = we[ye == 0]
bins = np.linspace(0, 1, 41) if scores["champion"].max() <= 1 else 40
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.hist(neg, bins=bins, weights=wn / wn.sum(), alpha=.6, label="no failure within 30 days (weighted)", color="#4c78a8"); ax.hist(pos, bins=bins, weights=np.ones(len(pos)) / len(pos), alpha=.6, label="failure within 30 days", color="#c0392b")
ax.set_yscale("log"); ax.axvline(thr["champion"], color="k", ls="--"); ax.set_xlabel("risk score"); ax.set_ylabel("share of group"); ax.legend(fontsize=8); ax.set_title("Scores of the two groups on the exam")
above = (pos >= thr["champion"]).mean(); aboveneg = np.average(neg >= thr["champion"], weights=wn)
rep.fig(fig, "exam_score_distribution", f"{100*above:.0f}% of rows with a failure ahead score above the alarm line (dashed) and {100*aboveneg:.2f}% of the others do. The rows are scored independently each day, which is why an alarm line crossed by only {100*aboveneg:.2f}% of healthy rows can still ring for a large share of healthy drives over many days.", "6. Final exam")

# %% [markdown]
# ## 4. Error analysis: who gets missed, who gets falsely flagged
# **Why:** a single score hides weak spots. I split drive-level results by maker and by age.

# %%
g = g.join(T.set_index("serial_number")[["maker", "model", "age_in"]])
rows = []
for m, d in g.groupby("maker"):
    f, h = d[d.fail], d[~d.fail]
    if len(f) == 0 or len(h) == 0: print("skipped (no failing or no healthy drives):", m); continue
    lo_, hi_ = wilson(int(f.alarmed.sum()), len(f)); fl, fh = wilson(int(h.alarmed.sum()), len(h))
    rows.append({"maker": m, "fail": len(f), "recall": f.alarmed.mean(), "r_lo": lo_, "r_hi": hi_, "healthy": len(h), "false": h.alarmed.mean(), "f_lo": fl, "f_hi": fh})
M = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); c = [MAKER_COLOR[m] for m in M.maker]
ax[0].bar(M.maker, M.recall * 100, yerr=[np.clip((M.recall - M.r_lo) * 100, 0, None), np.clip((M.r_hi - M.recall) * 100, 0, None)], color=c, capsize=3); ax[0].set_ylabel("% of failing drives alarmed"); ax[0].set_title("Caught, by maker")
ax[1].bar(M.maker, M.false * 100, yerr=[np.clip((M.false - M.f_lo) * 100, 0, None), np.clip((M.f_hi - M.false) * 100, 0, None)], color=c, capsize=3); ax[1].set_ylabel("% of healthy drives that alarm"); ax[1].set_title("False alarms, by maker")
for a_ in ax: a_.tick_params(axis="x", rotation=20)
rep.fig(fig, "exam_error_by_maker", "Recall by maker: " + ", ".join(f"{r.maker} {100*r.recall:.0f}% ({int(r.fail)} failures)" for r in M.itertuples()) + ". False-alarm share: " + ", ".join(f"{r.maker} {100*r.false:.1f}%" for r in M.itertuples()) + ". Whiskers are Wilson 95% ranges; makers with few failures have wide whiskers, so compare ranges before naming a weak spot.", "7. Error analysis")

# %%
g["band"] = pd.cut(g.age_in / 365.25, [0, 1, 3, 5, 100], labels=["<1y", "1-3y", "3-5y", "5y+"], right=False)
rows = []
for b, d in g.groupby("band", observed=True):
    f, h = d[d.fail], d[~d.fail]
    if len(f) and len(h): rows.append((str(b), len(f), f.alarmed.mean(), h.alarmed.mean()))
A = pd.DataFrame(rows, columns=["band", "fail", "recall", "false"])
fig, ax = plt.subplots(figsize=(7, 3.6)); xx = np.arange(len(A)); ax.bar(xx - .2, A.recall * 100, .4, label="failing drives alarmed", color="#1b9e77"); ax.bar(xx + .2, A.false * 100, .4, label="healthy drives alarmed", color="#c0392b")
ax.set_xticks(xx); ax.set_xticklabels([f"{b}\n({n} failures)" for b, n in zip(A.band, A.fail)]); ax.set_ylabel("%"); ax.legend(fontsize=8); ax.set_title("Alarm quality by age at first sight")
rep.fig(fig, "exam_error_by_age", f"Recall by age band ranges from {100*A.recall.min():.0f}% ({A.band[A.recall.idxmin()]}) to {100*A.recall.max():.0f}% ({A.band[A.recall.idxmax()]}); false-alarm share from {100*A['false'].min():.1f}% to {100*A['false'].max():.1f}%. Bands with only a handful of failures move a lot from one exam to the next.", "7. Error analysis")

# %%
last = exam[exam.y == 1].sort_values("date").groupby("serial_number").tail(1).set_index("serial_number")
last["alarmed"] = g.alarmed.reindex(last.index); rc = [f"smart_{i}_raw" for i in RULE_IDS if f"smart_{i}_raw" in last]
last["silent"] = (last[rc].fillna(0) == 0).all(axis=1)
prof = last.groupby("alarmed")[rc].apply(lambda d: np.log1p(d.fillna(0)).mean())
fig, ax = plt.subplots(figsize=(8, 3.6)); xx = np.arange(len(rc))
for k, (lab_, col) in enumerate([(True, "#1b9e77"), (False, "#c0392b")]):
    if lab_ in prof.index: ax.bar(xx + (k - .5) * .4, prof.loc[lab_], .4, color=col, label="caught" if lab_ else "missed")
ax.set_xticks(xx); ax.set_xticklabels([f"SMART {smart_id(c)}" for c in rc]); ax.set_ylabel("mean log(1 + counter), last day before failure"); ax.legend(); ax.set_title("What caught and missed failures looked like")
miss = last[~last.alarmed.fillna(False).astype(bool)]
rep.fig(fig, "exam_missed_vs_caught", f"{len(miss)} of {len(last)} failing exam drives were missed. Of those, {100*miss.silent.mean() if len(miss) else np.nan:.0f}% had all five warning counters at zero on their last day, against {100*last[last.alarmed.fillna(False).astype(bool)].silent.mean() if last.alarmed.fillna(False).any() else np.nan:.0f}% of the caught ones. Failures with silent counters are hard for the model to see, because those five counters are among its strongest inputs (other columns such as power-on hours are still available to it).", "7. Error analysis")
rep.result("EXAM share of missed failures with silent counters", float(miss.silent.mean()) if len(miss) else None)

# %%
rng = np.random.default_rng(3); ids = list(miss.index); pick = list(rng.choice(ids, size=min(3, len(ids)), replace=False)) if ids else []
if pick:
    fig, ax = plt.subplots(1, len(pick), figsize=(4 * len(pick), 3.3), squeeze=False); ax = ax[0]
    for a_, s in zip(ax, pick):
        d = exam[exam.serial_number == s].sort_values("date"); i = d.index; x = d.days_to_fail
        for c in rc: a_.plot(-x, np.log1p(d[c].fillna(0)), lw=1.2, label=f"S{smart_id(c)}")
        a_.plot(-x, scores["champion"][exam.index.get_indexer(i)] * 5, "k--", lw=1.5, label="risk x5"); a_.set_title(f"missed: {d.model.iloc[0][:14]}", fontsize=9); a_.set_xlabel("days before failure")
    ax[0].legend(fontsize=6)
    rep.fig(fig, "exam_missed_examples", f"Three missed failures drawn at random (seed 3): counters and the model's risk (times 5, dashed). The alarm level on this scaled risk is {5*thr['champion']:.2f}. Each panel shows whether the counters moved while the risk stayed under that line.", "7. Error analysis")

# %%
q = pd.qcut(scores["champion"], 10, duplicates="drop")
cal = pd.DataFrame({"s": scores["champion"], "y": ye, "w": we, "q": q}).groupby("q").apply(lambda d: pd.Series({"pred": np.average(d.s, weights=d.w), "obs": np.average(d.y, weights=d.w)}))
fig, ax = plt.subplots(figsize=(5.5, 4.4)); ax.plot(cal.pred, cal.obs, "o-", color="#c0392b"); m_ = max(cal.pred.max(), cal.obs.max()) * 1.1; ax.plot([0, m_], [0, m_], "k--"); ax.set_xscale("symlog", linthresh=1e-3); ax.set_yscale("symlog", linthresh=1e-3)
ax.set_xlabel("average predicted chance"); ax.set_ylabel("observed share"); ax.set_title("Calibration on the exam (weighted deciles)")
rep.fig(fig, "exam_calibration", f"Top decile: predicted {100*cal.pred.iloc[-1]:.2f}%, observed {100*cal.obs.iloc[-1]:.2f}% (ratio {cal.obs.iloc[-1]/max(cal.pred.iloc[-1],1e-9):.2f}). Across all deciles the weighted mean predicted chance is {100*np.average(scores['champion'], weights=we):.3f}% and the observed rate is {100*p0:.3f}%. A ratio far from 1 means the probabilities should be read as a ranking only.", "7. Error analysis")

# %% [markdown]
# ## 5. The money
# **Assumptions (mine, labelled):** a surprise failure costs **$1,500**, an early swap of a drive costs **$150**. A drive is swapped the first time its alarm rings. Costs are weighted to the whole fleet and shown per 1,000 drive-years. These numbers are placeholders; the heat map below shows how the answer moves.

# %%
C_FAIL, C_SWAP = rep.res.get("cost assumption surprise failure USD", 1500.0), rep.res.get("cost assumption early swap USD", 150.0)
exp_days = exam.groupby("serial_number").weight.sum()
def per_k(c, days_): return c / days_ * 365.25 * 1000
def boot_cost(g, n=200, seed=2):
    rng = np.random.default_rng(seed); idx = g.index.to_numpy(); out = []
    d = exp_days.reindex(g.index).to_numpy()
    for _ in range(n):
        mult = np.bincount(rng.integers(0, len(idx), len(idx)), minlength=len(idx)); keep = mult > 0
        gg = g[keep].copy(); gg["weight"] = gg.weight * mult[keep]; c = cost(gg, C_FAIL, C_SWAP)
        out.append((per_k(c["saved"], (d * mult).sum()), per_k(c["do_nothing"], (d * mult).sum())))
    return np.array(out)
pol = {n: drive_alarms(exam, scores[n], thr[n]) for n in thr}
CB = {n: boot_cost(g_) for n, g_ in pol.items()}
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, n in enumerate(pol):
    v = np.median(CB[n][:, 0]); lo, hi = ci(CB[n][:, 0]); ax.errorbar(v, i, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="o", capsize=4)
ax.axvline(0, color="k"); ax.set_yticks(range(len(pol))); ax.set_yticklabels(list(pol), fontsize=8); ax.set_xlabel("dollars saved per 1,000 drive-years against doing nothing (95% range)"); ax.set_title(f"Policies on the exam (surprise \\${C_FAIL:,.0f}, early swap \\${C_SWAP:,.0f})")
dn = np.median(CB["champion"][:, 1]); sv_ = np.median(CB["champion"][:, 0]); lo, hi = ci(CB["champion"][:, 0]); sv_rule = np.median(CB["rule: number of counters above 0"][:, 0]); sv_age = np.median(CB["age only"][:, 0])
rep.fig(fig, "exam_cost_policies", f"Doing nothing costs about ${dn:,.0f} per 1,000 drive-years in surprise failures. The champion saves ${sv_:,.0f} (range ${lo:,.0f} to ${hi:,.0f}); the counter rule saves {sv_rule:+,.0f} dollars; age only {sv_age:+,.0f} dollars (negative means it loses money). {'The champion range excludes zero.' if lo > 0 else 'The champion range includes zero, so on this exam saving money is not certain.'} These dollars follow from the assumed prices.", "8. Cost story")
rep.result("EXAM saved USD per 1000 drive-years champion", float(sv_))

# %%
ratios = np.array([2, 3, 5, 8, 12, 20, 35, 60, 100]); budgets = [.5, 1, 2, 5, 10, 20]
Hm = np.zeros((len(ratios), len(budgets))); eyr = exam.weight.sum() / 365.25
for j, b in enumerate(budgets):
    c = cost(drive_alarms(exam, scores["champion"], threshold_for_budget(scores["champion"], we, b)), 1, 1)
    # re-weight by ratio: saved = caught*(r-1)*swap - healthy_swapped*swap
    for i, r in enumerate(ratios): Hm[i, j] = (c["caught"] * (r - 1) - c["healthy_swapped"]) * C_SWAP / eyr * 1000
fig, ax = plt.subplots(figsize=(7, 4.2)); lim = np.abs(Hm).max()
im = ax.imshow(Hm, cmap="RdYlGn", vmin=-lim, vmax=lim, aspect="auto"); ax.grid(False)
ax.set_xticks(range(len(budgets))); ax.set_xticklabels(budgets); ax.set_yticks(range(len(ratios))); ax.set_yticklabels([f"{r}x" for r in ratios]); ax.set_xlabel("alert budget (alerts per 1,000 drive-days, set on the exam for this picture)"); ax.set_ylabel("surprise cost / early-swap cost"); plt.colorbar(im, ax=ax, label="$ saved per 1,000 drive-years")
cc = cost(drive_alarms(exam, scores["champion"], thr["champion"]), 1, 1); be = 1 + cc["healthy_swapped"] / max(cc["caught"], 1e-9)
rep.fig(fig, "exam_cost_heatmap", f"At the frozen alarm level the champion catches {cc['caught']:.0f} failures and swaps {cc['healthy_swapped']:.0f} healthy drives (fleet-weighted), so it breaks even when a surprise failure costs {be:.1f} times an early swap. Green cells save money, red cells lose it. The thresholds in this picture are set on the exam itself, so it describes the trade-off and does not claim a tuned result.", "8. Cost story")
rep.result("EXAM break-even cost ratio", float(be))

# %% [markdown]
# ## 6. What did the model learn? Two methods, then partial dependence
# I interpret the **boosted-trees** model (`boost`), because SHAP is exact for trees. If logistic regression was the champion above, the trees are interpreted for explanation only.

# %%
ex_t = thin(exam, .1 if not SMOKE else .5, seed=5).reset_index(drop=True)
with stage("permutation", 600):
    PI = permutation_importance(boost, ex_t[FEATS], ex_t.y.to_numpy(), ex_t.weight.to_numpy(), FEATS, repeats=3)
nm = lambda c: c.replace("smart_", "SMART ").replace("_raw", "")
top = PI.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4.4)); ax.barh([nm(c) for c in top.feature], top["drop"], xerr=top.sd, color="#7570b3", capsize=2); ax.set_xlabel("drop in average precision when the column is shuffled")
rep.fig(fig, "permutation_importance", f"Shuffling '{nm(PI.feature.iloc[0])}' costs {PI['drop'].iloc[0]:.3f} AP, the most of any column; the next are {', '.join(nm(c) for c in PI.feature.iloc[1:4])}. {int((PI['drop'] > PI.sd).sum())} of {len(PI)} columns drop more than their own repeat-to-repeat spread. Columns with a drop near zero add nothing the others do not already say.", "9. Interpretation")

# %%
import shap
pos_i = np.where(ex_t.y == 1)[0]; neg_i = np.where(ex_t.y == 0)[0]; r_ = np.random.default_rng(0)
ii = np.r_[r_.choice(pos_i, min(1000, len(pos_i)), replace=False), r_.choice(neg_i, min(2000 - min(1000, len(pos_i)), len(neg_i)), replace=False)]
Xs = ex_t.loc[ii, FEATS]
with stage("shap", 600):
    sv_all = shap.TreeExplainer(boost.m).shap_values(Xs)
if isinstance(sv_all, list): sv_all = sv_all[-1]
sv_all = np.asarray(sv_all); sv_all = sv_all[..., -1] if sv_all.ndim == 3 else sv_all
ms = pd.Series(np.abs(sv_all).mean(0), index=FEATS).sort_values(ascending=False)
rho = stats.spearmanr(PI.set_index("feature")["drop"].reindex(ms.index), ms.values)[0]
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2)); t_ = ms.head(12).iloc[::-1]
ax[0].barh([nm(c) for c in t_.index], t_.values, color="#1b9e77"); ax[0].set_xlabel("mean |SHAP| (log-odds)"); ax[0].set_title("SHAP importance")
ax[1].scatter(PI.set_index("feature")["drop"].reindex(ms.index), ms.values, color="#333")
for c in ms.index[:6]: ax[1].annotate(nm(c), (PI.set_index("feature")["drop"][c], ms[c]), fontsize=7)
ax[1].set_xlabel("permutation drop in AP"); ax[1].set_ylabel("mean |SHAP|"); ax[1].set_title(f"Do the two methods agree? (rank correlation {rho:.2f})")
rep.fig(fig, "shap_vs_permutation", f"SHAP (2,000 exam rows, positives over-represented on purpose) ranks '{nm(ms.index[0])}' first, then {', '.join(nm(c) for c in ms.index[1:4])}. Permutation ranks '{nm(PI.feature.iloc[0])}' first. Rank correlation between the two methods is {rho:.2f}, and the verdict is: {'they agree on the main drivers' if rho > .6 else 'they only partly agree, so a column ranked high by both deserves more trust'}.", "9. Interpretation")
rep.result("importance rank correlation (permutation vs SHAP)", float(rho))

# %%
c0, c1 = ms.index[0], ms.index[1]
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a_, c in zip(ax, [c0, c1]):
    x = Xs[c].fillna(Xs[c].median()).to_numpy(); a_.scatter(x, sv_all[:, FEATS.index(c)], s=6, alpha=.4, color="#c0392b"); a_.axhline(0, color="k", lw=.8); a_.set_xlabel(nm(c)); a_.set_ylabel("SHAP (push on log-odds)")
    if np.nanmax(x) > 100 * max(np.nanmin(x), 1): a_.set_xscale("symlog"); a_.set_xlim(left=-0.5)
x0 = Xs[c0].fillna(0).to_numpy(); hi_ = sv_all[x0 > np.quantile(x0, .9), FEATS.index(c0)].mean(); lo_ = sv_all[x0 <= np.quantile(x0, .5), FEATS.index(c0)].mean()
rep.fig(fig, "shap_dependence", f"For '{nm(c0)}', rows in the top 10% of values get an average push of {hi_:+.2f} log-odds and rows at or below the median get {lo_:+.2f}. {'Pushes this large mean the straight-line model is extrapolating far beyond the values it saw, so read the sign and order of the columns and not the size of the push. ' if abs(hi_) > 10 else ''}For '{nm(c1)}' the spread of dots at one x value shows interactions with other columns.", "9. Interpretation")

# %%
Xp = ex_t[FEATS]; wp = ex_t.weight; top4 = [c for c in PI.feature if c != "maker_code"][:4]; fig, ax = plt.subplots(1, len(top4), figsize=(4 * len(top4), 3.5)); ax = np.atleast_1d(ax); ends = {}
for a_, c in zip(ax, top4):
    v = Xp[c].dropna(); grid = np.unique(np.quantile(v, np.linspace(.02, .98, 15)))
    pd_ = pdp(boost, Xp, c, grid, w=wp, n=2000); a_.plot(grid, pd_ * 100, "o-", color="#333"); a_.set_xlabel(nm(c)); a_.set_ylabel("average predicted chance (%)"); ends[c] = (grid[0], pd_[0], grid[-1], pd_[-1])
    if grid[-1] > 100 * max(grid[0], 1): a_.set_xscale("symlog")
c = top4[0]
rep.fig(fig, "partial_dependence", f"Sweeping '{nm(c)}' from {ends[c][0]:,.3g} to {ends[c][2]:,.3g} moves the average predicted chance from {100*ends[c][1]:.2f}% to {100*ends[c][3]:.2f}%. Partial dependence averages over every drive, so a flat curve means the column matters only for a few drives or only through interactions.", "9. Interpretation")

# %% [markdown]
# ## Limits and what did not work
# * **One window.** The exam covers the stretch of days shown in the first exam figure. Behaviour in other seasons or after firmware changes is untested.
# * **Silent failures.** The share of missed failures with all five counters at zero (see the missed-versus-caught figure) cannot be reached by any model on these columns.
# * **Alarm days are not drives.** The alert rate counts every day an alarm stays on. A sticky counter rings every day, so drive-level numbers (share of healthy drives alarmed) are the honest view of the work for a technician.
# * **Weights add noise.** Healthy drives are a 1-in-N sample, so the false-alarm numbers carry sampling noise that the bootstrap ranges include.
# * **Costs are assumed.** Dollar figures follow from placeholder prices.
# * **Retired drives.** Drives that leave the files without a failure flag are treated as healthy; some may have been removed because they were failing.
# * **Survival side.** The Cox model in notebook 01 uses first-day information only, and its proportional hazards check is rough.

# %%
print("figures:", rep.count())
