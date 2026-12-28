# %% [markdown]
# # Backblaze Drive Stats, part 2: will this drive fail in the next 30 days?
#
# **The question.** Given a drive's readings **today**, will it fail within the next 30 days? If a data centre could answer that, it could swap the drive in a calm planned moment and avoid rebuilding data after a surprise failure.
#
# **Why this needs care.**
# * **One drive gives many rows.** A drive's Tuesday and Wednesday look almost the same. If Tuesday is in training and Wednesday in testing, the model just recognises the drive. So **all days of a drive stay on one side** of every split.
# * **The future must stay in the future.** Training uses earlier days, testing later days, with a 30-day gap so no training label looks into the test period.
# * **The failure-day row is removed** (notebook 01, leak check), and healthy drives are only used up to 30 days before the end of the data, because later days have no full 30-day follow-up.
# * **Healthy rows are weighted.** I kept 1 healthy drive in 40, so each healthy row stands for many. Every metric below is weighted back to the whole fleet.
#
# **How I judge a model.** Failures are rare, so plain accuracy is useless (saying "no failure" every day is 99.9% right). Instead I count:
# * **Alerts per 1,000 drive-days**: how often the alarm rings. This is the cost side. I fix this *budget* and compare models at the same budget.
# * **Precision**: of the alarm days, how many were really within 30 days of a failure.
# * **Drive recall**: of the drives that failed, how many rang the alarm at least once before dying.
# * **Lead time**: how many days before the failure the alarm first rang.
# * **Average precision (AP)**: one number for the whole precision/recall curve. A model with no skill scores the failure rate itself.
#
# **This notebook only touches the development part of the data.** The final exam (later days, other drives) stays sealed until notebook 03.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.metrics import precision_recall_curve
from reportkit import Report, stage
from data import SMOKE, OUT, MAKER_COLOR, prepare, dev_exam, split_dates, thin, HORIZON
import pred
from pred import *
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report(OUT)
SEED = 42
FRAC = 0.5 if SMOKE else 0.15              # share of the healthy dev rows used while tuning (positives are always kept)
T, days, lab, log = prepare()
lab = add_features(lab)
dev_end, exam_start = split_dates(lab)
dev, _sealed = dev_exam(lab)
n_exam_rows = len(_sealed); del _sealed          # the exam rows are never looked at here
del days
print(f"development rows {len(dev):,} (weighted {dev.weight.sum():,.0f} drive-days), failing drives {dev.loc[dev.y==1,'serial_number'].nunique():,}, positive rows {int(dev.y.sum()):,}")
print(f"dev days {dev.date.min().date()} to {dev.date.max().date()}; exam starts {exam_start.date()} ({n_exam_rows:,} rows set aside)")
dev_t = thin(dev, FRAC, seed=SEED).reset_index(drop=True)
FEATS = feature_list(dev)
print(len(FEATS), "features:", [f.replace("smart_", "S").replace("_raw", "") for f in FEATS])
print(f"tuning table: {len(dev_t):,} rows, {int(dev_t.y.sum()):,} positives, weights sum {dev_t.weight.sum():,.0f}")

# %% [markdown]
# ## 1. How the data is split
# **Why this picture:** the whole validity of the study sits in the dates, so I draw them. Development uses the early days and exam-sealed drives are excluded from it. The exam uses the late days and only the sealed drives.

# %%
wk = lab[lab.y == 1].drop_duplicates("serial_number").assign(fd=lambda d: d.date + pd.to_timedelta(d.days_to_fail, unit="D"))
cnt = wk.fd.dt.to_period("W").value_counts().sort_index()
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.axvspan(lab.date.min(), dev_end, color="#4c78a8", alpha=.18, label="development rows (days)")
ax.axvspan(dev_end, exam_start, color="#999", alpha=.25, label="30-day gap (nothing used)")
ax.axvspan(exam_start, lab.date.max(), color="#c0392b", alpha=.15, label="final exam rows (sealed drives only)")
ax.bar([p.start_time for p in cnt.index], cnt.values, width=6, color="#333"); ax.set_ylabel("failures per week"); ax.set_title("Timeline: where the data is cut"); ax.legend(loc="upper left", fontsize=8)
rep.fig(fig, "split_timeline", f"Development days {lab.date.min().date()} to {dev_end.date()}, a {HORIZON}-day gap, then exam days {exam_start.date()} to {lab.date.max().date()}. The gap makes sure no development label (which looks {HORIZON} days ahead) reaches into the exam. {int(cnt[[p for p in cnt.index if p.start_time <= dev_end]].sum()):,} failures fall in the development weeks and {int(cnt[[p for p in cnt.index if p.start_time >= exam_start]].sum()):,} in the exam weeks (bars show only drives that have a labelled day).", "1. Set-up")

# %%
p_raw, p_w = dev.y.mean(), np.average(dev.y, weights=dev.weight)
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(["weighted (the real fleet)", "unweighted (rows I kept)"], [p_w * 100, p_raw * 100], color=["#1b9e77", "#c0392b"]); ax.set_xlabel("% of drive-days with a failure in the next 30 days")
for i, v in enumerate([p_w * 100, p_raw * 100]): ax.text(v, i, f" {v:.3f}%", va="center")
ax.set_xlim(0, max(p_raw, p_w) * 100 * 1.3)
rep.fig(fig, "class_balance", f"In the real fleet about 1 drive-day in {1/p_w:,.0f} has a failure within 30 days ({100*p_w:.3f}%). The kept rows show {100*p_raw:.2f}% because failed drives are fully kept, so a no-skill model's average precision is {p_w:.4f} once weights are applied. Any model has to be judged on the weighted number.", "1. Set-up")
rep.result("dev positive rate (weighted)", float(p_w))

# %% [markdown]
# ## 2. Dumb rules first
# **Why:** a model is only impressive if it beats something a technician could do with a pocket calculator. I test the classic advice (any of SMART 5, 187, 188, 197, 198 above zero), each counter alone, and a rule that only looks at age. All of these need no training, so I score them on the whole development set.

# %%
folds = drive_folds(dev_t)
def fold_scores(score_fn, df=dev):
    """weighted AP and AUC per drive-grouped fold; rules need no fitting so folds only give the spread."""
    out = []
    for _, va in drive_folds(df):
        d = df.iloc[va]; s = score_fn(d)
        out.append((w_ap(d.y.to_numpy(), s, d.weight.to_numpy()), w_auc(d.y.to_numpy(), s, d.weight.to_numpy())))
    return np.array(out)
rules = {}
for i in RULE_IDS:
    c = f"smart_{i}_raw"
    if c in dev: rules[f"SMART {i} above 0"] = (lambda d, c=c: (d[c].fillna(0) > 0).to_numpy(float))
rules["any of the five above 0"] = lambda d: d.rule_any.to_numpy(float)
rules["number of the five above 0"] = lambda d: d.rule_hits.to_numpy(float)
rules["age (older = riskier)"] = lambda d: d.age_years.fillna(0).to_numpy(float)
rows = []
for name, fn in rules.items():
    fs = fold_scores(fn); s = fn(dev); thr = 0.5 if "above 0" in name and "number" not in name else np.quantile(s, 1 - .02)
    st_ = alarm_stats(dev, s, thr if "age" not in name else threshold_for_budget(s, dev.weight.to_numpy(), 20))
    g = drive_alarms(dev, s, thr if "age" not in name else threshold_for_budget(s, dev.weight.to_numpy(), 20)); dl = drive_level(g)
    rows.append({"rule": name, "AP": fs[:, 0].mean(), "AP sd": fs[:, 0].std(), "AUC": fs[:, 1].mean(), "alerts/1000 drive-days": st_["alerts_per_1000_drive_days"],
                 "precision": st_["precision"], "drive recall": dl["caught_share"], "healthy drives alarmed": dl["healthy_drives_alarmed_share"], "median lead (d)": dl["median_lead_days"]})
B = pd.DataFrame(rows).set_index("rule")
B.loc["no skill (always the same)"] = [p_w, 0, .5, np.nan, np.nan, np.nan, np.nan, np.nan]
B.round(4)

# %%
fig, ax = plt.subplots(1, 2, figsize=(13, 4))
Bs = B.sort_values("AP"); ax[0].barh(range(len(Bs)), Bs.AP, xerr=Bs["AP sd"], color="#4c78a8", capsize=2); ax[0].set_yticks(range(len(Bs))); ax[0].set_yticklabels(Bs.index, fontsize=8); ax[0].set_xlabel("average precision (weighted), mean and spread over 3 drive-folds"); ax[0].set_title("Dumb rules")
Br = B.dropna(subset=["drive recall"])
ax[1].scatter(Br["alerts/1000 drive-days"], Br["drive recall"] * 100, s=50, color="#c0392b")
for n, r in Br.iterrows(): ax[1].annotate(n, (r["alerts/1000 drive-days"], r["drive recall"] * 100), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax[1].set_xscale("log"); ax[1].set_xlabel("alerts per 1,000 drive-days (log)"); ax[1].set_ylabel("% of failing drives alarmed in time"); ax[1].set_title("What each rule costs and catches")
anyr = B.loc["any of the five above 0"]
rep.fig(fig, "baseline_rules", f"The classic rule 'any of the five counters above zero' rings {anyr['alerts/1000 drive-days']:.1f} times per 1,000 drive-days, catches {100*anyr['drive recall']:.0f}% of failing drives, and each alarm day has a {100*anyr['precision']:.1f}% chance of being within 30 days of a failure (no-skill level {100*p_w:.2f}%). It alarms {100*anyr['healthy drives alarmed']:.1f}% of drives that never fail. Best single rule by AP: {B.drop(index='no skill (always the same)').AP.idxmax()} ({B.drop(index='no skill (always the same)').AP.max():.4f}).", "2. Baselines")
best_rule_ap = float(B.drop(index="no skill (always the same)").AP.max()); rep.result("dev best rule AP", best_rule_ap); rep.result("dev rule 'any of five' drive recall", float(anyr["drive recall"]))

# %% [markdown]
# ## 3. Why the split matters: random rows against whole drives
# **Why this experiment:** it shows what goes wrong if I split rows at random. I train the same boosted-trees model both ways and compare the scores. Whatever score only appears with the random split is the model recognising individual drives.

# %%
def fit_eval(make, tr, va, cols, df=dev_t, weighted=True):
    a, b = df.iloc[tr], df.iloc[va]
    m = make().fit(a[cols], a.y, a.weight if weighted else np.ones(len(a)))
    s = m.predict_proba(b[cols]); return w_ap(b.y.to_numpy(), s, b.weight.to_numpy()), w_auc(b.y.to_numpy(), s, b.weight.to_numpy()), m, s
mk_fast = lambda: Boost(n_estimators=120)
rnd = [fit_eval(mk_fast, tr, va, FEATS)[:2] for tr, va in KFold(3, shuffle=True, random_state=SEED).split(dev_t)]
grp = [fit_eval(mk_fast, tr, va, FEATS)[:2] for tr, va in folds]
rnd, grp = np.array(rnd), np.array(grp)
fig, ax = plt.subplots(figsize=(6.5, 3.8)); xx = np.arange(2)
ax.bar(xx - .2, [rnd[:, 0].mean(), rnd[:, 1].mean()], .4, yerr=[rnd[:, 0].std(), rnd[:, 1].std()], label="random rows (same drive on both sides)", color="#c0392b", capsize=3)
ax.bar(xx + .2, [grp[:, 0].mean(), grp[:, 1].mean()], .4, yerr=[grp[:, 0].std(), grp[:, 1].std()], label="whole drives held out", color="#1b9e77", capsize=3)
ax.set_xticks(xx); ax.set_xticklabels(["average precision", "AUC"]); ax.legend(fontsize=8); ax.set_title("The same model, two ways of splitting")
rep.fig(fig, "random_vs_drive_split", f"With random rows the model scores AP {rnd[:,0].mean():.3f} and AUC {rnd[:,1].mean():.3f}; with whole drives held out the same model scores AP {grp[:,0].mean():.3f} and AUC {grp[:,1].mean():.3f}. The random split looks {'better by ' + format(rnd[:,0].mean() - grp[:,0].mean(), '.3f') + ' AP, an optimism that comes from seeing the same drives in training' if rnd[:,0].mean() > grp[:,0].mean() else 'no better here'}. Every later number uses whole-drive splits.", "3. Validation that matches real use")
rep.result("AP random split minus drive split", float(rnd[:, 0].mean() - grp[:, 0].mean()))

# %% [markdown]
# ## 4. Models, small grids, 3 drive-grouped folds
# Two families:
# * **Logistic regression** on log-scaled counters: a straight-line model. Easy to read, hard to fool.
# * **Boosted trees (LightGBM)**: many small decision trees added one after another. Can use interactions (an old Seagate with one bad sector).
#
# I try a few settings of each on the tuning table (all failing-drive rows, 15% of the healthy ones, weights adjusted), choosing by mean AP across the 3 folds. The grids are small on purpose: a long search on 3 folds mainly finds noise.

# %%
grid = {**{f"LogReg C={c}": (lambda c=c: LogReg(C=c)) for c in (0.03, 0.3, 3.0)},
        **{f"Boost leaves={l} trees={n} lr={lr}": (lambda l=l, n=n, lr=lr: Boost(num_leaves=l, n_estimators=n, learning_rate=lr)) for l, n, lr in [(7, 100, .1), (15, 150, .08), (31, 200, .05), (15, 300, .03)]}}
res, oof_store = [], {}
for name, mk in grid.items():
    t0 = time.time(); sc = np.zeros(len(dev_t)); f = []
    with stage(name, 600):
        for tr, va in folds:
            ap, auc, m, s = fit_eval(mk, tr, va, FEATS); sc[va] = s; f.append((ap, auc))
    f = np.array(f); res.append({"model": name, "AP mean": f[:, 0].mean(), "AP sd": f[:, 0].std(), "AUC mean": f[:, 1].mean(), "AUC sd": f[:, 1].std(), "seconds": time.time() - t0}); oof_store[name] = sc
CV = pd.DataFrame(res).set_index("model"); CV.round(4)

# %%
fig, ax = plt.subplots(figsize=(9, 3.8)); order = CV.sort_values("AP mean")
ax.barh(range(len(order)), order["AP mean"], xerr=order["AP sd"], color=["#1b9e77" if "Boost" in n else "#4c78a8" for n in order.index], capsize=2)
ax.axvline(p_w, color="k", ls=":", label="no skill"); ax.axvline(best_rule_ap, color="#c0392b", ls="--", label="best dumb rule")
ax.set_yticks(range(len(order))); ax.set_yticklabels(order.index, fontsize=8); ax.set_xlabel("average precision (mean, spread over 3 drive-folds)"); ax.legend(fontsize=8); ax.set_title("Candidates compared on development data")
bb = CV["AP mean"].idxmax(); fam = lambda n: "Boost" if n.startswith("Boost") else "LogReg"
best_by = {f_: CV[[fam(n) == f_ for n in CV.index]]["AP mean"].idxmax() for f_ in ("Boost", "LogReg")}
gap = CV.loc[best_by["Boost"], "AP mean"] - CV.loc[best_by["LogReg"], "AP mean"]
rep.fig(fig, "cv_candidates", f"Best boosted trees: {best_by['Boost']} with AP {CV.loc[best_by['Boost'],'AP mean']:.3f} (spread {CV.loc[best_by['Boost'],'AP sd']:.3f}). Best logistic regression: {best_by['LogReg']} with AP {CV.loc[best_by['LogReg'],'AP mean']:.3f} (spread {CV.loc[best_by['LogReg'],'AP sd']:.3f}). The difference of {gap:+.3f} is {'larger' if abs(gap) > max(CV.loc[best_by['Boost'],'AP sd'], CV.loc[best_by['LogReg'],'AP sd']) else 'smaller'} than the fold-to-fold spread. Best dumb rule scored {best_rule_ap:.3f}; no skill is {p_w:.4f}.", "3. Validation that matches real use")
champ = bb; print("champion on development folds:", champ)
rep.result("dev champion", champ); rep.result("dev champion AP", float(CV.loc[champ, "AP mean"]))

# %% [markdown]
# ## 5. Experiments and ablations
# Each experiment changes one thing and re-runs the same 3 drive-folds with the best boosted-trees settings. **Why:** a feature or trick only earns its place if removing it hurts by more than the fold-to-fold wobble.

# %%
bcfg = [v for k, v in grid.items() if k == best_by["Boost"]][0]
rawf = raw_cols(dev); rule_f = [f"smart_{i}_raw" for i in RULE_IDS if f"smart_{i}_raw" in dev]
normf = [c.replace("_raw", "_normalized") for c in rawf if c.replace("_raw", "_normalized") in dev]
sets = {"rule counters only": rule_f, "all raw SMART": rawf, "raw SMART + age + size + maker (full)": FEATS,
        "full without maker and size": [c for c in FEATS if c not in ("maker_code", "cap_tb")], "full with normalized columns in place of raw": normf + ["age_years", "cap_tb", "maker_code"],
        "age + size + maker only (no SMART)": ["age_years", "cap_tb", "maker_code"]}
abl = []
for name, cols in sets.items():
    cols = [c for c in cols if c in dev_t]
    f = np.array([fit_eval(bcfg, tr, va, cols)[:2] for tr, va in folds]); abl.append((name, f[:, 0].mean(), f[:, 0].std(), len(cols)))
f = np.array([fit_eval(bcfg, tr, va, FEATS, weighted=False)[:2] for tr, va in folds]); abl.append(("full, trained without weights", f[:, 0].mean(), f[:, 0].std(), len(FEATS)))
AB = pd.DataFrame(abl, columns=["set", "AP", "sd", "n features"]).set_index("set")
fig, ax = plt.subplots(figsize=(9, 3.8)); o = AB.sort_values("AP")
ax.barh(range(len(o)), o.AP, xerr=o.sd, color="#7570b3", capsize=2); ax.set_yticks(range(len(o))); ax.set_yticklabels([f"{n} ({int(k)})" for n, k in zip(o.index, o["n features"])], fontsize=8); ax.set_xlabel("average precision (3 drive-folds)"); ax.axvline(p_w, color="k", ls=":")
full = AB.loc["raw SMART + age + size + maker (full)"]; nosmart = AB.loc["age + size + maker only (no SMART)"]
rep.fig(fig, "ablation_feature_sets", f"Full feature set AP {full.AP:.3f}. Rule counters alone: {AB.loc['rule counters only','AP']:.3f}. Age, size and maker without any SMART: {nosmart.AP:.3f}. Normalized columns in place of raw: {AB.loc['full with normalized columns in place of raw','AP']:.3f}. Dropping maker and size: {AB.loc['full without maker and size','AP']:.3f}. Training without weights: {AB.loc['full, trained without weights','AP']:.3f}. A gap smaller than about {full.sd:.3f} (the full set's fold spread) is within noise. Training without weights scored {'higher' if AB.loc['full, trained without weights','AP'] > full.AP else 'lower'} than with weights by {abs(AB.loc['full, trained without weights','AP'] - full.AP):.3f}, which is {'more' if abs(AB.loc['full, trained without weights','AP'] - full.AP) > full.sd else 'less'} than the fold spread.", "4. Experiments and ablations")
for k, v in AB.AP.items(): rep.result(f"ablation AP: {k}", float(v))

# %%
big = thin(dev, min(.5, FRAC * 3), seed=SEED + 1).reset_index(drop=True); bf = drive_folds(big)
fr = [.03, .1, .3, 1.0] if not SMOKE else [.2, .5, 1.0]; rows = []
for q in fr:
    ap_, tt, ns = [], [], []
    for tr, va in bf:
        a = big.iloc[tr]; a = a[(a.y == 1) | (np.random.default_rng(SEED).random(len(a)) < q)].copy(); a["weight"] = np.where(a.y == 1, a.weight, a.weight / q)
        t0 = time.time(); m = bcfg().fit(a[FEATS], a.y, a.weight); tt.append(time.time() - t0); b = big.iloc[va]
        ap_.append(w_ap(b.y.to_numpy(), m.predict_proba(b[FEATS]), b.weight.to_numpy())); ns.append(len(a))
    rows.append((q, np.mean(ap_), np.std(ap_), np.mean(tt), np.mean(ns)))
S = pd.DataFrame(rows, columns=["share of healthy rows", "AP", "sd", "seconds", "rows"])
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.errorbar(S.rows, S.AP, yerr=S.sd, fmt="o-", color="#333", capsize=3); ax.set_xscale("log"); ax.set_xlabel("training rows (log)"); ax.set_ylabel("average precision")
ax2 = ax.twinx(); ax2.plot(S.rows, S.seconds, "s--", color="#c0392b"); ax2.set_ylabel("fit seconds", color="#c0392b"); ax2.grid(False)
ref = S.AP.iloc[-1]; small_ = S.iloc[1]
rep.fig(fig, "healthy_subsample_effect", f"Using {100*S['share of healthy rows'].iloc[0]:.0f}% of the healthy training rows gives AP {S.AP.iloc[0]:.3f}, {100*small_['share of healthy rows']:.0f}% gives {small_.AP:.3f} and all of them gives {ref:.3f} (spread about {S.sd.iloc[-1]:.3f}). Fit time grows from {S.seconds.iloc[0]:.1f}s to {S.seconds.iloc[-1]:.1f}s. So thinning the healthy rows with weights {'costs almost nothing' if abs(small_.AP - ref) < max(S.sd.iloc[-1], .005) else ('costs some accuracy' if small_.AP < ref else 'does not cost accuracy: the thinned set scores higher than all rows, so the extra healthy rows add noise at this size')} at the {100*FRAC:.0f}% I tune with.", "4. Experiments and ablations")

# %% [markdown]
# ## 6. Choosing an alarm level (the alert budget)
# A model gives a risk score per drive-day. To ring an alarm I need a cut-off. I pick the cut-off that makes the alarm ring on a chosen number of drive-days per 1,000, because a maintenance team can plan for "about 2 alerts per 1,000 drive-days" but not for "probability above 0.37". All scores below are **out-of-fold**: each drive is scored by a model that never saw it.

# %%
LR_name = best_by["LogReg"]
curves = {"best dumb rule (count of counters)": dev_t.rule_hits.to_numpy(float) + 1e-6 * np.random.default_rng(0).random(len(dev_t)), "age only": dev_t.age_years.fillna(0).to_numpy(float),
          f"logistic regression": oof_store[LR_name], f"boosted trees": oof_store[champ if champ.startswith('Boost') else best_by['Boost']]}
y_, w_ = dev_t.y.to_numpy(), dev_t.weight.to_numpy()
fig, ax = plt.subplots(figsize=(7.5, 4.4)); aps = {}
for n, s in curves.items():
    p, r, _ = precision_recall_curve(y_, s, sample_weight=w_); ax.plot(r, p, label=f"{n} (AP {w_ap(y_, s, w_):.3f})", lw=1.8); aps[n] = w_ap(y_, s, w_)
ax.axhline(p_w, color="k", ls=":", lw=1); ax.set_xlabel("recall (share of failing-window drive-days that ring)"); ax.set_ylabel("precision"); ax.set_yscale("log"); ax.set_title("Precision against recall, out-of-fold, weighted"); ax.legend(fontsize=8)
rep.fig(fig, "pr_curves_oof", f"Out-of-fold average precision: " + ", ".join(f"{n} {v:.3f}" for n, v in aps.items()) + f". The dotted line is the no-skill precision {p_w:.4f}; the vertical gap above it is the value added by each approach.", "5. Alert budget and lead time")

# %%
BUDGETS = [.5, 1, 2, 5, 10, 20, 50]
rows = []
for n, s in curves.items():
    for b in BUDGETS:
        thr = threshold_for_budget(s, w_, b); a = alarm_stats(dev_t, s, thr); dl = drive_level(drive_alarms(dev_t, s, thr))
        rows.append({"model": n, "budget": b, "alerts": a["alerts_per_1000_drive_days"], "precision": a["precision"], "drive recall": dl["caught_share"], "median lead": dl["median_lead_days"], "healthy alarmed": dl["healthy_drives_alarmed_share"], "thr": thr})
BT = pd.DataFrame(rows)
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for n in curves:
    d = BT[BT.model == n]
    ax[0].plot(d.budget, d["drive recall"] * 100, "o-", label=n); ax[1].plot(d.budget, d.precision * 100, "o-"); ax[2].plot(d.budget, d["healthy alarmed"] * 100, "o-")
for a_, t in zip(ax, ["% of failing drives alarmed in time", "precision of an alarm day (%)", "% of healthy drives that ever alarm"]): a_.set_xscale("log"); a_.set_xlabel("alerts per 1,000 drive-days (the budget)"); a_.set_title(t)
ax[2].set_yscale("log"); ax[1].set_yscale("log"); ax[0].legend(fontsize=7)
d2 = BT[BT.budget == 5].set_index("model")
rep.fig(fig, "budget_curves", f"At a budget of 5 alerts per 1,000 drive-days: " + "; ".join(f"{n}: catches {100*r['drive recall']:.0f}% of failing drives, precision {100*r['precision']:.1f}%, alarms {100*r['healthy alarmed']:.1f}% of healthy drives" for n, r in d2.iterrows()) + f". For boosted trees, going from a budget of {BUDGETS[0]:g} to {BUDGETS[-1]:g} moves drive recall from {100*BT[(BT.model=='boosted trees')&(BT.budget==BUDGETS[0])]['drive recall'].iloc[0]:.0f}% to {100*BT[(BT.model=='boosted trees')&(BT.budget==BUDGETS[-1])]['drive recall'].iloc[0]:.0f}% and precision from {100*BT[(BT.model=='boosted trees')&(BT.budget==BUDGETS[0])].precision.iloc[0]:.1f}% to {100*BT[(BT.model=='boosted trees')&(BT.budget==BUDGETS[-1])].precision.iloc[0]:.1f}%.", "5. Alert budget and lead time")

# %%
B_LEAD = 5
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8)); med = {}
for n, s in curves.items():
    g = drive_alarms(dev_t, s, threshold_for_budget(s, w_, B_LEAD)); f_ = g[g.fail]; ld = f_.lead.where(f_.alarmed)
    xs = np.arange(0, 61); share = [(ld >= x).sum() / max(len(f_), 1) * 100 for x in xs]
    ax[1].plot(xs, share, label=n, lw=1.8); med[n] = float(ld.median()) if ld.notna().any() else np.nan
    if "boosted" in n or n.startswith("age"): ax[0].hist(ld.dropna().clip(0, 60), bins=np.arange(0, 62, 3), alpha=.5, label=n)
ax[0].set_xlabel("lead time: days between first alarm and failure"); ax[0].set_ylabel("failing drives"); ax[0].legend(fontsize=7); ax[0].set_title(f"How early do alarms ring? (budget {B_LEAD})")
ax[1].set_xlabel("at least this many days of warning"); ax[1].set_ylabel("% of all failing drives"); ax[1].set_title("Share of failures with at least d days of warning"); ax[1].legend(fontsize=7)
rep.fig(fig, "lead_time_oof", f"At {B_LEAD} alerts per 1,000 drive-days the median lead time (among drives that alarm at all) is " + ", ".join(f"{n} {v:.0f} days" for n, v in med.items()) + ". The right chart reads: at 7 days of warning, the share of ALL failing drives that still count is " + ", ".join(f"{n} {100*((drive_alarms(dev_t, s, threshold_for_budget(s, w_, B_LEAD)).pipe(lambda g: g[g.fail]).lead.where(lambda x: x.notna()) >= 7).mean()):.0f}%" for n, s in curves.items()) + ". A warning only helps if the swap can happen before the failure, so the long-lead share is the number a team cares about.", "5. Alert budget and lead time")

# %%
sb = curves["boosted trees"] if champ.startswith("Boost") else curves["logistic regression"]; q = pd.qcut(sb, 10, duplicates="drop"); cal = pd.DataFrame({"s": sb, "y": y_, "w": w_, "q": q}).groupby("q").apply(lambda d: pd.Series({"pred": np.average(d.s, weights=d.w), "obs": np.average(d.y, weights=d.w), "w": d.w.sum()}))
fig, ax = plt.subplots(figsize=(5.5, 4.4)); ax.plot(cal.pred, cal.obs, "o-", color="#1b9e77"); m_ = max(cal.pred.max(), cal.obs.max()) * 1.1; ax.plot([0, m_], [0, m_], "k--", lw=1)
ax.set_xlabel("average predicted chance"); ax.set_ylabel("observed share failing within 30 days"); ax.set_xscale("symlog", linthresh=1e-3); ax.set_yscale("symlog", linthresh=1e-3); ax.set_title("Calibration of the champion (out-of-fold, weighted deciles)")
ratio = cal.obs.iloc[-1] / max(cal.pred.iloc[-1], 1e-9)
rep.fig(fig, "calibration_oof", f"In the top risk decile the model predicts {100*cal.pred.iloc[-1]:.2f}% and {100*cal.obs.iloc[-1]:.2f}% really fail within 30 days (ratio {ratio:.2f}); across deciles the predicted chances {'track' if np.corrcoef(np.log(cal.pred+1e-6), np.log(cal.obs+1e-6))[0,1] > .9 else 'only loosely track'} the observed rates. Because the training weights restore the real healthy share, the chances are on the scale of the real fleet.", "5. Alert budget and lead time")

# %% [markdown]
# ## 7. A cost story, with assumptions anyone can change
# **Why:** an alert has a price (a technician swaps a healthy drive) and so does a miss (a surprise failure: emergency rebuild, risk to customer data). I do not know Backblaze's real costs, so these are **my assumptions, labelled as such**, and I show how the answer moves when they change.
#
# * **Assumption A:** a surprise failure costs **$1,500** (emergency work, rebuild traffic, staff time).
# * **Assumption B:** swapping a drive early costs **$150** (labour plus the unused life of a healthy drive). A planned swap of a drive that really was failing costs the same $150.
#
# A drive is swapped the first time its alarm rings. Costs are weighted back to the fleet and shown per 1,000 drive-years watched.

# %%
C_FAIL, C_SWAP = 1500.0, 150.0
yrs_ = w_.sum() / 365.25
rows = []
for n, s in curves.items():
    for b in BUDGETS:
        c = cost(drive_alarms(dev_t, s, threshold_for_budget(s, w_, b)), C_FAIL, C_SWAP)
        rows.append({"model": n, "budget": b, "cost": c["cost"] / yrs_ * 1000, "saved": c["saved"] / yrs_ * 1000, "do_nothing": c["do_nothing"] / yrs_ * 1000})
CT = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(8, 4.2))
for n in curves: d = CT[CT.model == n]; ax.plot(d.budget, d.saved, "o-", label=n)
ax.axhline(0, color="k", lw=1); ax.set_xscale("log"); ax.set_xlabel("alert budget (alerts per 1,000 drive-days)"); ax.set_ylabel("dollars saved per 1,000 drive-years"); ax.set_title(f"Savings against doing nothing (surprise \\${C_FAIL:,.0f}, early swap \\${C_SWAP:,.0f})"); ax.legend(fontsize=8)
bestrow = CT.loc[CT.saved.idxmax()]
rep.fig(fig, "cost_vs_budget_oof", f"Doing nothing costs about ${CT.do_nothing.iloc[0]:,.0f} per 1,000 drive-years in surprise failures under these assumptions. The best point on the chart is '{bestrow.model}' at a budget of {bestrow.budget:g}, saving ${bestrow.saved:,.0f} per 1,000 drive-years. {'Some budgets lose money: the swaps of healthy drives cost more than the failures avoided.' if (CT.saved < 0).any() else 'Every budget tried saves money under these assumptions.'}", "5. Alert budget and lead time")

# %%
chosen_key = "boosted trees" if champ.startswith("Boost") else "logistic regression"
cands = CT[CT.model == chosen_key]
chosen_budget = float(cands.loc[cands.saved.idxmax(), "budget"])
thr_chosen = threshold_for_budget(curves[chosen_key], w_, chosen_budget)
chosen_cfg = champ
rep.result("chosen model", chosen_key); rep.result("chosen config", chosen_cfg); rep.result("chosen alert budget per 1000 drive-days", chosen_budget)
rep.result("chosen threshold (development out-of-fold)", float(thr_chosen)); rep.result("cost assumption surprise failure USD", C_FAIL); rep.result("cost assumption early swap USD", C_SWAP)
rep.result("dev boosted trees AP", float(aps["boosted trees"])); rep.result("dev logistic AP", float(aps["logistic regression"]))
json.dump({"family": chosen_key, "config": chosen_cfg, "budget": chosen_budget, "threshold": float(thr_chosen), "lr_config": best_by["LogReg"], "boost_config": best_by["Boost"], "features": FEATS, "frac": FRAC}, open(rep.dir / "chosen.json", "w"), indent=1)
print(f"chosen for the exam: {chosen_cfg}, budget {chosen_budget:g} alerts/1000 drive-days, threshold {thr_chosen:.5f}")

# %% [markdown]
# ## What I take into notebook 03
# * The choices above (model family and settings, feature set, alert budget, threshold) are now frozen and saved in `reports/chosen.json`. The exam gets exactly one look.
# * The cost numbers are assumptions. Notebook 03 repeats them on the exam and shows how the break-even point moves when the cost ratio changes.
# * Development scores come from the early days only. If failure behaviour drifted later, the exam will show it.

# %%
print("figures:", rep.count())
