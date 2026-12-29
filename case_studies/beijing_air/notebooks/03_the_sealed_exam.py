# %% [markdown]
# # Beijing air, part 3: the sealed exam year
#
# Everything about the plan was fixed in parts 1 and 2 using development data only (March 2013 to February 2016). This notebook opens the last year, 1 Mar 2016 to 28 Feb 2017, **once**. No setting is changed after seeing it: models use the defaults from part 2, trained on all development hours up to 7 days before the exam starts.
#
# **What is scored**
# * Forecast error at 1, 3, 6, 12 and 24 hours ahead for the same feature groups as in part 2, with 95% ranges from a **day bootstrap**: I resample whole days (all hours of a day stay together, because neighbouring hours are not independent) 300 times and recompute the average.
# * **Paired differences.** Is `up` better than `down`, than `shuf`, than `any`? The two models are scored on the same resampled days, so the range of the difference says whether the gap could be luck.
# * The early-warning task: how many surges does an alarm catch, how many false alarms per month, and at what cost ratio is the alarm worth running?
# * Calibration, errors by station, wind, month and hour, the worst days, and two ways of asking what the model uses (permutation importance and SHAP).
#
# **Words used here**
# * **Bootstrap range**: the middle 95% of the average error across resampled exams. If two models' ranges for a difference include zero, the data cannot tell them apart.
# * **Calibration**: when the model says 30% chance of a surge, do about 30% of those hours turn into one?
# * **SHAP**: a method that splits each prediction into how much each column pushed it up or down.
# * **Permutation importance**: shuffle one column and see how much worse the error gets.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
import lightgbm as lgb
from sklearn.metrics import precision_recall_curve, average_precision_score
from reportkit import Report, stage
import bj
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(bj.OUT_DIR)
D = bj.load(); S = bj.STATIONS; HZ = bj.HORIZONS; EX = bj.EXAM; STRIDE = bj.knob(2, 12); NB = bj.knob(300, 40)
df = bj.build_all(D)
tt = D["t"].values[df.ti.values]
print("exam hours per station:", int(((D['t'] >= EX[0]) & (D['t'] <= EX[1])).sum()))

# %% [markdown]
# ## 1. Fit once, score once
# Every group is fitted on development hours only and predicts the exam rows. Arrival groups are rebuilt for each horizon (1, 3, 6).

# %%
GRP = ["own", "city", "any", "up", "down", "shuf", "city+up"]
PRED, Y, ROWS = {}, {}, {}
t0 = time.time()
for h in HZ:
    if h in (1, 3, 6): bj.add_arrival(df, D, h)
    for g in GRP + (["arr", "arrdn", "arrsh", "city+arr"] if h in (1, 3, 6) else []):
        m, vak, y, p = bj.fit_predict(df, D, h, bj.GROUPS[g], EX, STRIDE)
        PRED[(h, g)] = p; Y[h] = y; ROWS[h] = np.flatnonzero(vak)
    Lm = df.pm.values[ROWS[h]]; PRED[(h, "persistence")] = np.where(np.isfinite(Lm), Lm, np.nanmedian(Lm))
print(f"fits done in {time.time()-t0:.0f}s")
day = {h: (tt[ROWS[h]].astype("datetime64[D]").astype(int)) for h in HZ}
def err(h, g, log=False): return np.abs(Y[h] - PRED[(h, g)]) if log else np.abs(np.expm1(Y[h]) - np.expm1(np.clip(PRED[(h, g)], 0, None)))
def rng_(a): return np.percentile(a, [2.5, 97.5])
print({h: len(Y[h]) for h in HZ})

# %% [markdown]
# ## 2. The headline curve
# **Guess X1 (written before opening the exam):** on the exam, boosted trees with own columns beat persistence at every horizon, and the improvement at 24 hours is larger than at 1 hour.

# %%
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4))
M = {}
for g, col, nm in [("persistence", "#bab0ab", "persistence"), ("own", "#4c78a8", "own columns"), ("city+up", "#59a14f", "city + upwind")]:
    mu = []; lo = []; hi = []
    for h in HZ:
        b = bj.day_bootstrap(day[h], err(h, g), n=NB); mu.append(err(h, g).mean()); l_, h_ = rng_(b); lo.append(l_); hi.append(h_)
    M[g] = (np.array(mu), np.array(lo), np.array(hi)); ax[0].errorbar(HZ, mu, yerr=[np.array(mu) - lo, np.array(hi) - mu], marker="o", capsize=3, label=nm, color=col)
ax[0].set_xlabel("hours ahead"); ax[0].set_ylabel("exam average miss (ug/m3)"); ax[0].legend(); ax[0].set_title("Exam error, 95% day-bootstrap range")
for g, col, nm in [("own", "#4c78a8", "own columns"), ("city+up", "#59a14f", "city + upwind")]:
    ax[1].plot(HZ, (1 - M[g][0] / M["persistence"][0]) * 100, marker="o", color=col, label=nm)
ax[1].set_xlabel("hours ahead"); ax[1].set_ylabel("improvement over persistence (%)"); ax[1].legend(); ax[1].set_title("Gain over persistence")
gp = (1 - M["own"][0] / M["persistence"][0]) * 100
rep.fig(fig, "exam_headline", f"On the sealed year, boosted trees on own columns miss by {M['own'][0][0]:.1f} ug/m3 at 1 hour (range {M['own'][1][0]:.1f} to {M['own'][2][0]:.1f}) and {M['own'][0][4]:.1f} at 24 hours, against persistence {M['persistence'][0][0]:.1f} and {M['persistence'][0][4]:.1f}; the improvement is {gp[0]:.0f}% at 1 hour and {gp[4]:.0f}% at 24 hours.", "1. Exam: forecast error")
verdict("X1", bool((gp > 0).all() and gp[4] > gp[0]), f"improvement over persistence {', '.join(f'{x:.0f}%' for x in gp)} at 1, 3, 6, 12, 24 hours.")
for i, h in enumerate(HZ):
    rep.result(f"EXAM MAE persistence {h}h (ug/m3)", round(float(M["persistence"][0][i]), 2)); rep.result(f"EXAM MAE own {h}h (ug/m3)", round(float(M["own"][0][i]), 2)); rep.result(f"EXAM MAE city+up {h}h (ug/m3)", round(float(M["city+up"][0][i]), 2))
rep.result("EXAM MAE own 1h range low", round(float(M["own"][1][0]), 2)); rep.result("EXAM MAE own 1h range high", round(float(M["own"][2][0]), 2))

# %%
fig, ax = plt.subplots(figsize=(9, 4.2)); CUT = {}
for g, col, ls in [("city", "#f28e2b", "-"), ("any", "#76b7b2", "-"), ("up", "#4c78a8", "-"), ("down", "#e15759", "--"), ("shuf", "#b07aa1", "--"), ("city+up", "#59a14f", "-")]:
    mu, lo, hi = [], [], []
    for h in HZ:
        a, b = err(h, g, True), err(h, "own", True)
        d = bj.day_bootstrap(day[h], a, b, n=NB); base = b.mean()
        mu.append(-(a.mean() - base) / base * 100); l_, h_ = rng_(-d / base * 100); lo.append(l_); hi.append(h_)
    CUT[g] = (np.array(mu), np.array(lo), np.array(hi)); ax.plot(HZ, mu, marker="o", color=col, ls=ls, label=g); ax.fill_between(HZ, lo, hi, color=col, alpha=.12)
ax.axhline(0, color="k", lw=.7); ax.set_xlabel("hours ahead"); ax.set_ylabel("error cut against own columns (%)"); ax.legend(fontsize=8, ncol=2); ax.set_title("Exam: what each neighbour feature adds (bands = 95% range)")
rep.fig(fig, "exam_neighbour_gain", f"On the exam the city average alone cuts the log-scale error by {CUT['city'][0][0]:.1f}% at 1 hour and {CUT['city'][0][2]:.1f}% at 6 hours; the upwind feature by {CUT['up'][0][0]:.1f}% and {CUT['up'][0][2]:.1f}%; the downwind placebo by {CUT['down'][0][0]:.1f}% and {CUT['down'][0][2]:.1f}%; city plus upwind by {CUT['city+up'][0][0]:.1f}% and {CUT['city+up'][0][2]:.1f}%.", "1. Exam: forecast error")
for h in (1, 3, 6): rep.result(f"EXAM error cut by city average, {h}h (%)", round(float(CUT['city'][0][HZ.index(h)]), 2)); rep.result(f"EXAM error cut by upwind, {h}h (%)", round(float(CUT['up'][0][HZ.index(h)]), 2)); rep.result(f"EXAM error cut by city+upwind, {h}h (%)", round(float(CUT['city+up'][0][HZ.index(h)]), 2))
fig, ax = plt.subplots(figsize=(9, 4)); share = []
for i, h in enumerate(HZ):
    a, b, c_ = err(h, "city", True), err(h, "own", True), err(h, "city+up", True)
    rng = np.random.default_rng(bj.SEED); u, inv = np.unique(day[h], return_inverse=True); n_ = np.bincount(inv); sa, sb, sc = (np.bincount(inv, x, len(u)) for x in (a, b, c_)); sh = []
    for _ in range(NB):
        k = rng.integers(0, len(u), len(u)); N = n_[k].sum(); ma, mb, mc = sa[k].sum() / N, sb[k].sum() / N, sc[k].sum() / N; sh.append((mb - ma) / (mb - mc) * 100 if mb - mc > 1e-6 else np.nan)
    mu_ = (b.mean() - a.mean()) / (b.mean() - c_.mean()) * 100; share.append((mu_, *np.nanpercentile(sh, [2.5, 97.5])))
share = np.array(share)
ax.errorbar(HZ, share[:, 0], yerr=[share[:, 0] - share[:, 1], share[:, 2] - share[:, 0]], marker="o", capsize=3, color="#f28e2b"); ax.axhline(100, color="k", lw=.7, ls=":"); ax.set_xlabel("hours ahead"); ax.set_ylabel("city average's share of the total neighbour gain (%)"); ax.set_title("How much of the neighbour gain needs no wind at all?")
rep.fig(fig, "city_share_of_gain", f"The plain city average delivers {share[0,0]:.0f}% of the full neighbour gain (city plus upwind) at 1 hour and {share[2,0]:.0f}% at 6 hours; the remaining {100-share[2,0]:.0f}% at 6 hours is the part wind direction can claim. Ranges are 95% from the day bootstrap.", "1. Exam: forecast error")
rep.result("EXAM city average share of neighbour gain, 1h (%)", round(float(share[0, 0]), 1)); rep.result("EXAM city average share of neighbour gain, 6h (%)", round(float(share[2, 0]), 1))

# %% [markdown]
# ## 3. Does wind direction add anything? Paired tests
# **Guess X2:** on the exam, `up` beats the downwind placebo and the shuffled-map placebo at 1, 3 and 6 hours, with a 95% range that stays on the side of `up`.
# **Guess X3:** `up` also beats closeness-only weighting (`any`) at 3 hours with the range clear of zero.
# **Guess X4:** the horizon-aware `arr` beats `arrdn` and `arrsh` at 1, 3 and 6 hours with ranges clear of zero.

# %%
def paired(h, a, b):
    d = bj.day_bootstrap(day[h], err(h, a, True), err(h, b, True), n=NB); return d.mean() if False else err(h, a, True).mean() - err(h, b, True).mean(), *rng_(d)
rows = []
for h in (1, 3, 6, 12):
    for b, nm in (("down", "downwind placebo"), ("shuf", "shuffled-map placebo"), ("any", "closeness-only")):
        m_, lo, hi = paired(h, "up", b); rows.append(dict(h=h, vs=nm, diff=m_, lo=lo, hi=hi))
PT = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(9.5, 4.2)); w = .25
for k, (nm, col) in enumerate([("downwind placebo", "#e15759"), ("shuffled-map placebo", "#b07aa1"), ("closeness-only", "#76b7b2")]):
    q = PT[PT.vs == nm]; ax.bar(np.arange(4) + (k - 1) * w, q["diff"], w, yerr=[q["diff"] - q.lo, q.hi - q["diff"]], capsize=3, color=col, label=nm)
ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(4)); ax.set_xticklabels([f"{h} h" for h in (1, 3, 6, 12)]); ax.set_ylabel("upwind error minus other error (log scale; negative = upwind better)"); ax.legend(fontsize=8); ax.set_title("Exam: upwind against its placebos, paired day bootstrap")
q = PT[PT.h == 3].set_index("vs")
rep.fig(fig, "exam_paired_tests", f"At 3 hours the upwind feature's error minus the downwind placebo's is {q.loc['downwind placebo','diff']:+.4f} (95% range {q.loc['downwind placebo','lo']:+.4f} to {q.loc['downwind placebo','hi']:+.4f}), minus the shuffled map's {q.loc['shuffled-map placebo','diff']:+.4f} ({q.loc['shuffled-map placebo','lo']:+.4f} to {q.loc['shuffled-map placebo','hi']:+.4f}) and minus closeness-only weighting's {q.loc['closeness-only','diff']:+.4f} ({q.loc['closeness-only','lo']:+.4f} to {q.loc['closeness-only','hi']:+.4f}).", "2. Exam: wind or no wind")
x2 = all(PT[(PT.vs.isin(["downwind placebo", "shuffled-map placebo"])) & (PT.h.isin([1, 3, 6]))].hi < 0)
x3 = bool(PT[(PT.vs == "closeness-only") & (PT.h == 3)].hi.iloc[0] < 0)
verdict("X2", x2, "ranges of up minus placebo at 1, 3, 6 h: " + "; ".join(f"{r.vs} {r.h} h {r.lo:+.4f}..{r.hi:+.4f}" for r in PT[(PT.vs != "closeness-only") & PT.h.isin([1, 3, 6])].itertuples()) + ".")
verdict("X3", x3, f"up minus closeness-only at 3 h: {q.loc['closeness-only','diff']:+.4f}, range {q.loc['closeness-only','lo']:+.4f} to {q.loc['closeness-only','hi']:+.4f}.")
for r in PT[PT.h == 3].itertuples(): rep.result(f"EXAM upwind minus {r.vs}, 3h (log error)", round(float(r.diff), 4)); rep.result(f"EXAM upwind minus {r.vs}, 3h range", f"{r.lo:+.4f} to {r.hi:+.4f}")
rows = []
for h in (1, 3, 6):
    for b, nm in (("arrdn", "downwind placebo"), ("arrsh", "shuffled-map placebo")):
        m_, lo, hi = paired(h, "arr", b); rows.append(dict(h=h, vs=nm, diff=m_, lo=lo, hi=hi))
PA = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(7.5, 4)); 
for k, (nm, col) in enumerate([("downwind placebo", "#e15759"), ("shuffled-map placebo", "#b07aa1")]):
    q2 = PA[PA.vs == nm]; ax.bar(np.arange(3) + (k - .5) * .35, q2["diff"], .35, yerr=[q2["diff"] - q2.lo, q2.hi - q2["diff"]], capsize=3, color=col, label=nm)
ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(3)); ax.set_xticklabels(["1 h", "3 h", "6 h"]); ax.set_ylabel("arrival error minus placebo error (log scale)"); ax.legend(fontsize=8); ax.set_title("Exam: horizon-aware arrival feature against placebos")
x4 = all(PA.hi < 0)
rep.fig(fig, "exam_arrival_tests", f"The arrival feature's error minus the downwind placebo's is {PA[(PA.vs=='downwind placebo')&(PA.h==1)]['diff'].iloc[0]:+.4f}, {PA[(PA.vs=='downwind placebo')&(PA.h==3)]['diff'].iloc[0]:+.4f} and {PA[(PA.vs=='downwind placebo')&(PA.h==6)]['diff'].iloc[0]:+.4f} at 1, 3 and 6 hours; against the shuffled map {PA[(PA.vs=='shuffled-map placebo')&(PA.h==1)]['diff'].iloc[0]:+.4f}, {PA[(PA.vs=='shuffled-map placebo')&(PA.h==3)]['diff'].iloc[0]:+.4f}, {PA[(PA.vs=='shuffled-map placebo')&(PA.h==6)]['diff'].iloc[0]:+.4f}.", "2. Exam: wind or no wind")
verdict("X4", x4, "ranges: " + "; ".join(f"{r.vs} {r.h} h {r.lo:+.4f}..{r.hi:+.4f}" for r in PA.itertuples()) + ".")

# %% [markdown]
# **Guess X7 (the question that matters most):** once the plain city average is already in the model, the wind-aware features still help: `city+up` beats `city` at 1, 3 and 6 hours, and `city+arr` beats `city` at 1, 3 and 6 hours, with 95% ranges clear of zero.

# %%
rows = []
for h in (1, 3, 6, 12, 24):
    m_, lo, hi = paired(h, "city+up", "city"); rows.append(dict(h=h, what="city + upwind minus city", diff=m_, lo=lo, hi=hi))
for h in (1, 3, 6):
    m_, lo, hi = paired(h, "city+arr", "city"); rows.append(dict(h=h, what="city + arrival minus city", diff=m_, lo=lo, hi=hi))
TOP = pd.DataFrame(rows)
fig, ax = plt.subplots(figsize=(9.5, 4)); 
for k, (nm, col) in enumerate([("city + upwind minus city", "#4c78a8"), ("city + arrival minus city", "#59a14f")]):
    q3 = TOP[TOP.what == nm]; ax.bar(q3.h.map({1: 0, 3: 1, 6: 2, 12: 3, 24: 4}) + (k - .5) * .38, q3["diff"], .38, yerr=[q3["diff"] - q3.lo, q3.hi - q3["diff"]], capsize=3, color=col, label=nm)
ax.axhline(0, color="k", lw=.8); ax.set_xticks(range(5)); ax.set_xticklabels(["1 h", "3 h", "6 h", "12 h", "24 h"]); ax.set_ylabel("error difference (log scale; negative = wind-aware helps)"); ax.legend(fontsize=8); ax.set_title("Exam: what wind adds on top of the city average")
t_ = TOP[TOP.what == "city + upwind minus city"].set_index("h"); t2 = TOP[TOP.what == "city + arrival minus city"].set_index("h")
rep.fig(fig, "exam_on_top_of_city", f"On top of the city average, upwind features change the log-scale error by {t_.loc[1,'diff']:+.4f} at 1 hour (range {t_.loc[1,'lo']:+.4f} to {t_.loc[1,'hi']:+.4f}), {t_.loc[3,'diff']:+.4f} at 3 hours and {t_.loc[6,'diff']:+.4f} at 6 hours; the arrival feature by {t2.loc[1,'diff']:+.4f}, {t2.loc[3,'diff']:+.4f} and {t2.loc[6,'diff']:+.4f}. That is {100*abs(t_.loc[3,'diff'])/err(3,'city',True).mean():.1f}% of the 3-hour error of the city model.", "2. Exam: wind or no wind")
x7 = bool((t_.loc[[1, 3, 6], "hi"] < 0).all() and (t2.loc[[1, 3, 6], "hi"] < 0).all())
verdict("X7", x7, "ranges (log-scale error difference): upwind " + "; ".join(f"{h} h {t_.loc[h,'lo']:+.4f}..{t_.loc[h,'hi']:+.4f}" for h in (1, 3, 6)) + "; arrival " + "; ".join(f"{h} h {t2.loc[h,'lo']:+.4f}..{t2.loc[h,'hi']:+.4f}" for h in (1, 3, 6)) + ".")
for h in (1, 3, 6): rep.result(f"EXAM city+upwind minus city, {h}h (log error)", round(float(t_.loc[h, 'diff']), 4)); rep.result(f"EXAM city+arrival minus city, {h}h (log error)", round(float(t2.loc[h, 'diff']), 4))
rep.result("EXAM wind-aware gain over city model at 3h (% of its error)", round(float(100 * abs(t_.loc[3, 'diff']) / err(3, 'city', True).mean()), 2))

# %% [markdown]
# ## 4. Early warning on the exam
# The alarm model is trained on data up to 24 Aug 2015. Its threshold is chosen on 1 Sep 2015 to 23 Feb 2016 (a holdout inside development), and then it is applied unchanged to the exam year. The alarm is checked at every clean station-hour (PM2.5 under 75): will PM2.5 reach 150 within 6 hours?
# **Guess X5:** on the exam, the `city+up` alarm has higher PR-AUC than `own`, and the downwind placebo is no better than `own` (within 0.01).

# %%
lab = bj.surge_label(D, 6).reshape(-1)
TR_END, HO0, HO1 = np.datetime64("2015-08-24"), np.datetime64("2015-09-01"), np.datetime64("2016-02-23 23:00")
tr = (tt <= TR_END) & (df.ti.values >= 24) & (df.ti.values % STRIDE == 0) & np.isfinite(lab)
ho = (tt >= HO0) & (tt <= HO1) & np.isfinite(lab)
ex = (tt >= np.datetime64(EX[0])) & (tt <= np.datetime64(EX[1])) & np.isfinite(lab) & (df.ti.values < len(D["t"]) - 6)
CL = {}
for g in ["own", "city", "up", "down", "shuf", "city+up"]:
    c = lgb.LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=.08, min_child_samples=50, subsample=.8, subsample_freq=1, colsample_bytree=.8, max_bin=63, n_jobs=1, random_state=bj.SEED, verbose=-1)
    c.fit(df.loc[tr, bj.GROUPS[g]].to_numpy(np.float32), lab[tr]); CL[g] = (c.predict_proba(df.loc[ho, bj.GROUPS[g]].to_numpy(np.float32))[:, 1], c.predict_proba(df.loc[ex, bj.GROUPS[g]].to_numpy(np.float32))[:, 1])
yh, ye = lab[ho], lab[ex]
pr = {g: average_precision_score(ye, CL[g][1]) for g in CL}
fig, ax = plt.subplots(figsize=(7.5, 5))
for g, col in [("own", "#4c78a8"), ("city", "#f28e2b"), ("up", "#59a14f"), ("down", "#e15759"), ("city+up", "#17becf")]:
    p_, r_, _ = precision_recall_curve(ye, CL[g][1]); ax.plot(r_, p_, color=col, label=f"{g} (area {pr[g]:.3f})")
ax.axhline(ye.mean(), color="gray", ls=":", label=f"guessing ({ye.mean():.3f})"); ax.set_xlabel("recall (share of real surges caught)"); ax.set_ylabel("precision (share of alarms that were right)"); ax.legend(fontsize=8); ax.set_title("Exam: surge alarm 6 hours ahead")
rep.fig(fig, "exam_pr_curves", f"On the exam year {int(ye.sum()):,} of {len(ye):,} clean station-hours ({100*ye.mean():.1f}%) were followed by a surge. Area under the curve: own {pr['own']:.3f}, city average {pr['city']:.3f}, upwind {pr['up']:.3f}, downwind placebo {pr['down']:.3f}, shuffled map {pr['shuf']:.3f}, city plus upwind {pr['city+up']:.3f}.", "3. Exam: early warning")
verdict("X5", pr["city+up"] > pr["own"] and abs(pr["down"] - pr["own"]) <= .01, f"PR-AUC city+up {pr['city+up']:.3f}, own {pr['own']:.3f}, downwind placebo {pr['down']:.3f}.")
for g in ("own", "city", "up", "down", "shuf", "city+up"): rep.result(f"EXAM surge PR-AUC {g}", round(float(pr[g]), 3))
rep.result("EXAM surge share of clean station-hours (%)", round(float(100 * ye.mean()), 2))
bs = {}; u_, inv_ = np.unique(tt[ex].astype("datetime64[D]").astype(int), return_inverse=True); rr = np.random.default_rng(1)
for g in ("own", "city+up", "up"):
    v = []
    for _ in range(bj.knob(100, 15)):
        pick = rr.integers(0, len(u_), len(u_)); idx = np.concatenate([np.flatnonzero(inv_ == k) for k in pick[:400]]) if False else None
        sel = np.isin(inv_, pick); v.append(average_precision_score(ye[sel], CL[g][1][sel]) if ye[sel].sum() else np.nan)
    bs[g] = np.nanpercentile(v, [2.5, 97.5])
rep.result("EXAM surge PR-AUC own range", f"{bs['own'][0]:.3f} to {bs['own'][1]:.3f}"); rep.result("EXAM surge PR-AUC city+up range", f"{bs['city+up'][0]:.3f} to {bs['city+up'][1]:.3f}")

# %%
def thr_for_recall(y, p, r=.6):
    pp, rr_, th = precision_recall_curve(y, p); k = np.flatnonzero(rr_[:-1] >= r); return th[k[-1]] if len(k) else th[0]
tab = []
for g in ("own", "city", "up", "down", "city+up"):
    th = thr_for_recall(yh, CL[g][0], .6); al = CL[g][1] >= th
    tp = int((al & (ye == 1)).sum()); fp = int((al & (ye == 0)).sum()); fn = int((~al & (ye == 1)).sum())
    tab.append(dict(group=g, threshold=th, recall=tp / (tp + fn), precision=tp / max(tp + fp, 1), false_alarms_per_month=fp / 12, hours_alarmed_pct=100 * al.mean()))
TA = pd.DataFrame(tab).set_index("group"); display(TA)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6))
for a, c, nm in zip(ax, ["recall", "precision", "false_alarms_per_month"], ["recall (surges caught)", "precision (alarms right)", "false alarms per month (all stations)"]):
    TA[c].plot.bar(ax=a, color="#4c78a8", rot=30); a.set_title(nm, fontsize=10)
rep.fig(fig, "exam_alarm_table", f"With each alarm's threshold fixed so that it catches 60% of surges on the holdout, the exam gives recall {TA.loc['own','recall']*100:.0f}% (own) and {TA.loc['city+up','recall']*100:.0f}% (city+up), precision {TA.loc['own','precision']*100:.0f}% and {TA.loc['city+up','precision']*100:.0f}%, and {TA.loc['own','false_alarms_per_month']:.0f} and {TA.loc['city+up','false_alarms_per_month']:.0f} false alarms a month across the 12 stations.", "3. Exam: early warning")
for g in ("own", "city+up"): rep.result(f"EXAM alarm recall {g} (%)", round(float(TA.loc[g, "recall"] * 100), 1)); rep.result(f"EXAM alarm precision {g} (%)", round(float(TA.loc[g, "precision"] * 100), 1)); rep.result(f"EXAM false alarms per month {g}", round(float(TA.loc[g, "false_alarms_per_month"]), 1))

# %% [markdown]
# ## 5. When is an alarm worth running? A cost curve
# **Assumption (stated here, never measured from data):** a missed surge costs `r` times as much as a false alarm. For each `r` the best threshold is chosen on the holdout and applied on the exam. The cost per 1,000 clean station-hours is `(r x missed + false alarms) / 1000 clean hours x 1000`. Two reference rules: never alarm (cost = r x all surges) and always alarm (cost = all non-surges).

# %%
rs = np.array([1, 2, 3, 5, 8, 12, 20, 35, 50]); cost = {}
for g in ("own", "city+up", "down"):
    out = []
    for r in rs:
        cand = np.unique(np.quantile(CL[g][0], np.linspace(.02, .999, 150)))
        best = min(cand, key=lambda t_: r * ((CL[g][0] < t_) & (yh == 1)).sum() + ((CL[g][0] >= t_) & (yh == 0)).sum())
        al = CL[g][1] >= best; out.append((r * (~al & (ye == 1)).sum() + (al & (ye == 0)).sum()) / len(ye) * 1000)
    cost[g] = np.array(out)
never = rs * ye.sum() / len(ye) * 1000; always = np.full(len(rs), (ye == 0).sum() / len(ye) * 1000)
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for g, col in [("own", "#4c78a8"), ("city+up", "#59a14f"), ("down", "#e15759")]: ax.plot(rs, cost[g], marker="o", color=col, label=g)
ax.plot(rs, never, color="gray", ls="--", label="never alarm"); ax.plot(rs, always, color="gray", ls=":", label="always alarm"); ax.set_xscale("log"); ax.set_xlabel("how many times worse a missed surge is than a false alarm (r)"); ax.set_ylabel("exam cost per 1,000 clean station-hours (false-alarm units)"); ax.legend(fontsize=8); ax.set_title("Exam cost of the alarm (threshold set on the holdout)")
cross = rs[np.argmax(cost["own"] < never)] if (cost["own"] < never).any() else None
rep.fig(fig, "exam_cost_curve", f"At r = 1 the own-column alarm costs {cost['own'][0]:.1f} per 1,000 hours against {never[0]:.1f} for never alarming; at r = 12 it saves {100*(1-cost['own'][np.argmin(abs(rs-12))]/never[np.argmin(abs(rs-12))]):.0f}% against never alarming with own columns and {100*(1-cost['city+up'][np.argmin(abs(rs-12))]/never[np.argmin(abs(rs-12))]):.0f}% with city plus upwind. The downwind placebo gets {100*(1-cost['down'][np.argmin(abs(rs-12))]/never[np.argmin(abs(rs-12))]):.0f}%.", "3. Exam: early warning")
rep.result("EXAM alarm saving vs never alarming at r=12, own (%)", round(float(100 * (1 - cost['own'][np.argmin(abs(rs - 12))] / never[np.argmin(abs(rs - 12))])), 1)); rep.result("EXAM alarm saving vs never alarming at r=12, city+up (%)", round(float(100 * (1 - cost['city+up'][np.argmin(abs(rs - 12))] / never[np.argmin(abs(rs - 12))])), 1))

# %%
# lead time: for every exam surge event (first crossing, as in notebook 01) was an alarm already raised k hours before it?
P_ = D["PM2.5"]; evs = []
for i in range(12):
    x = P_[:, i]; last = -99
    for tau in range(len(x) - 1):
        if tau < 12 or str(D["t"][tau])[:10] < EX[0]: continue
        a, b = x[tau - 6], x[tau]
        if a < bj.CLEAN and b >= bj.HAZE and tau - last > 12: evs.append((tau, i)); last = tau
idxmap = {(int(df.ti.values[j]), int(df.si.values[j])): n for n, j in enumerate(np.flatnonzero(ex))}
leadk = {g: [] for g in ("own", "city+up")}
for g in leadk:
    th = thr_for_recall(yh, CL[g][0], .6)
    for tau, i in evs:
        first = None
        for k in range(6, 0, -1):
            n = idxmap.get((tau - k, i))
            if n is not None and CL[g][1][n] >= th: first = k; break
        leadk[g].append(first if first is not None else 0)
lk = {g: np.array(v) for g, v in leadk.items()}
fig, ax = plt.subplots(figsize=(7.5, 4)); ks = np.arange(1, 7)
for g, col in [("own", "#4c78a8"), ("city+up", "#59a14f")]: ax.plot(ks, [(lk[g] >= k).mean() * 100 for k in ks], marker="o", color=col, label=g)
ax.set_xlabel("warning given at least this many hours before PM2.5 reaches 150"); ax.set_ylabel("share of surge events (%)"); ax.legend(); ax.set_title(f"Exam: lead time over {len(evs)} surge events")
rep.fig(fig, "exam_lead_time", f"Of {len(evs)} exam surge events, an alarm was already on at least 1 hour ahead for {(lk['own']>=1).mean()*100:.0f}% (own) and {(lk['city+up']>=1).mean()*100:.0f}% (city+up), at least 3 hours ahead for {(lk['own']>=3).mean()*100:.0f}% and {(lk['city+up']>=3).mean()*100:.0f}%, and the full 6 hours ahead for {(lk['own']>=6).mean()*100:.0f}% and {(lk['city+up']>=6).mean()*100:.0f}%.", "3. Exam: early warning")
rep.result("EXAM surge events", int(len(evs))); rep.result("EXAM share of surges warned 3h ahead, own (%)", round(float((lk['own'] >= 3).mean() * 100), 1)); rep.result("EXAM share of surges warned 3h ahead, city+up (%)", round(float((lk['city+up'] >= 3).mean() * 100), 1))
pp = CL["city+up"][1]; qb = pd.qcut(pp, 10, duplicates="drop"); cal = pd.DataFrame({"p": pp, "y": ye}).groupby(qb, observed=True).mean()
fig, ax = plt.subplots(figsize=(5.8, 5.2)); mx = max(cal.p.max(), cal.y.max()) * 1.05; ax.plot([0, mx], [0, mx], "k--", lw=.8); ax.plot(cal.p, cal.y, marker="o"); ax.set_xlabel("probability the model gave"); ax.set_ylabel("share that really became a surge"); ax.set_title("Exam calibration (deciles)")
gap = (cal.y - cal.p).abs().max()
rep.fig(fig, "exam_calibration", f"The model's surge probabilities are off by at most {100*gap:.1f} percentage points in any decile; in the top decile it says {100*cal.p.iloc[-1]:.0f}% and {100*cal.y.iloc[-1]:.0f}% really became surges.", "3. Exam: early warning")
rep.result("EXAM calibration worst decile gap (percentage points)", round(float(100 * gap), 1))

# %% [markdown]
# ## 6. Who is wrong, when, and where (6 hours ahead, city + upwind)
# **Guess X6:** the biggest errors come in winter and in the evening and night hours, when levels are high and changes are fast.

# %%
h = 6; yv, pv = Y[h], PRED[(h, "city+up")]; rw = ROWS[h]; ti_, si_ = df.ti.values[rw], df.si.values[rw]; tm = D["t"][ti_]
e_ = np.abs(np.expm1(yv) - np.expm1(np.clip(pv, 0, None))); el = np.abs(yv - pv); eo = np.abs(np.expm1(yv) - np.expm1(np.clip(PRED[(h, "own")], 0, None)))
bs_ = pd.DataFrame({"st": [S[i] for i in si_], "e": e_, "eo": eo, "mon": tm.month, "hr": tm.hour, "ws": df.wspm.values[rw], "se": yv - pv})
st = bs_.groupby("st")[["e", "eo"]].mean().sort_values("e")
fig, ax = plt.subplots(figsize=(9, 4)); st.plot.bar(ax=ax, rot=45, color=["#59a14f", "#4c78a8"]); ax.set_ylabel("exam average miss (ug/m3)"); ax.legend(["city + upwind", "own columns"]); ax.set_title("6 hours ahead, by station")
rep.fig(fig, "exam_by_station", f"The 6-hour miss runs from {st.e.min():.1f} ug/m3 at {st.e.idxmin()} to {st.e.max():.1f} at {st.e.idxmax()}; city plus upwind beats own columns at {int((st.e < st.eo).sum())} of 12 stations.", "4. Exam: who is wrong")
mo = bs_.groupby("mon")[["e", "eo"]].mean()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.plot(mo.index, mo.e, marker="o", label="city + upwind"); ax.plot(mo.index, mo.eo, marker="o", label="own columns"); ax.set_xlabel("calendar month"); ax.set_ylabel("average miss (ug/m3)"); ax.legend(); ax.set_title("6 hours ahead, by month of the exam year")
rep.fig(fig, "exam_by_month", f"The 6-hour miss is largest in month {mo.e.idxmax()} ({mo.e.max():.1f} ug/m3) and smallest in month {mo.e.idxmin()} ({mo.e.min():.1f}); it follows the pollution level, since the average level also changes by month.", "4. Exam: who is wrong")
hr = bs_.groupby("hr")[["e", "se"]].mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6)); ax[0].bar(hr.index, hr.e, color="#4c78a8"); ax[0].set_xlabel("hour of day when the forecast is made"); ax[0].set_ylabel("average miss (ug/m3)"); ax[1].bar(hr.index, hr.se, color="#e15759"); ax[1].axhline(0, color="k", lw=.7); ax[1].set_xlabel("hour of day"); ax[1].set_ylabel("average signed error (log, actual minus forecast)")
rep.fig(fig, "exam_by_hour", f"The miss is largest for forecasts made at {hr.e.idxmax()}:00 ({hr.e.max():.1f} ug/m3); the average signed error stays within {hr.se.abs().max():.3f} log units at every hour, so the model has no strong lean up or down at any time of day.", "4. Exam: who is wrong")
wb = pd.cut(bs_.ws, [0, 1, 2, 4, 20], labels=["under 1", "1 to 2", "2 to 4", "4 and over"], right=False); wbt = bs_.groupby(wb, observed=True)[["e", "eo"]].mean()
fig, ax = plt.subplots(figsize=(7.5, 3.8)); wbt.plot.bar(ax=ax, rot=0, color=["#59a14f", "#4c78a8"]); ax.set_xlabel("wind speed at the target (m/s)"); ax.set_ylabel("exam average miss (ug/m3)"); ax.legend(["city + upwind", "own columns"]); ax.set_title("6 hours ahead, by wind speed")
rep.fig(fig, "exam_by_wind", f"The miss is {wbt.e.iloc[0]:.1f} ug/m3 in near-calm air and {wbt.e.iloc[-1]:.1f} when the wind is 4 m/s or more; the neighbour columns cut the error by {100*(1-wbt.e.iloc[0]/wbt.eo.iloc[0]):.1f}% in calm air and {100*(1-wbt.e.iloc[-1]/wbt.eo.iloc[-1]):.1f}% in strong wind.", "4. Exam: who is wrong")
wint = mo.loc[[11, 12, 1, 2]].e.mean(); rest = mo.loc[[5, 6, 7, 8]].e.mean(); nightrest = hr.loc[8:16].e.mean(); evening = hr.loc[[0, 1, 2, 3, 4, 18, 19, 20, 21, 22, 23]].e.mean()
verdict("X6", wint > rest and evening > nightrest, f"winter miss {wint:.1f} against summer {rest:.1f} ug/m3; evening-night hours {evening:.1f} against daytime {nightrest:.1f}.")

# %%
dd_ = pd.DataFrame({"day": tm.floor("D"), "st": bs_.st.values, "e": e_}).groupby(["day", "st"]).e.mean().reset_index().sort_values("e", ascending=False)
worst = dd_.iloc[0]; si_w = S.index(worst.st); d0 = worst.day
sel = (D["t"] >= d0 - pd.Timedelta(days=2)) & (D["t"] <= d0 + pd.Timedelta(days=2) + pd.Timedelta(hours=23))
tcol = D["t"][sel]; truth = D["PM2.5"][sel, si_w]
mpos = {int(ti): n for n, ti in enumerate(ti_[si_ == si_w])}; pf = np.full(len(D["t"]), np.nan); pf_ = np.expm1(np.clip(pv[si_ == si_w], 0, None)); pf[ti_[si_ == si_w] + 6] = pf_
fig, ax = plt.subplots(figsize=(10, 3.8)); ax.plot(tcol, truth, color="k", lw=1.2, label="actual"); ax.plot(tcol, pf[sel], color="#59a14f", lw=1.2, label="forecast made 6 hours earlier"); ax.set_ylabel("PM2.5 (ug/m3)"); ax.legend(); ax.set_title(f"The worst day: {worst.st}, {d0:%d %b %Y}")
rep.fig(fig, "exam_worst_day", f"The worst station-day for the 6-hour forecast is {worst.st} on {d0:%d %b %Y} with an average miss of {worst.e:.0f} ug/m3; the readings that day reach {np.nanmax(truth):.0f} while the forecast peaks at {np.nanmax(pf[sel]):.0f}.", "4. Exam: who is wrong")
rep.result("EXAM worst day 6h average miss (ug/m3)", round(float(worst.e), 1))
top = dd_.head(20).day.dt.month.value_counts()
fig, ax = plt.subplots(figsize=(6.5, 3.5)); ax.bar(top.index.astype(str), top.values, color="#e15759"); ax.set_xlabel("month of the exam year"); ax.set_ylabel("count among the 20 worst station-days")
rep.fig(fig, "exam_worst_days_months", f"{int(top.get(12,0)+top.get(1,0)+top.get(2,0)+top.get(11,0))} of the 20 worst station-days fall in Nov to Feb; the most common month is {top.idxmax()} with {int(top.max())}.", "4. Exam: who is wrong")

# %% [markdown]
# ## 7. What the model uses: two methods
# Permutation importance (shuffle one column, see how much the error grows) and SHAP (credit each prediction to the columns), both on the 6-hour city+upwind model, on 2,500 random exam rows (SHAP uses 2,000).

# %%
m, vak, y_, p_ = bj.fit_predict(df, D, 6, bj.GROUPS["city+up"], EX, STRIDE)
cols = bj.GROUPS["city+up"]; rng = np.random.default_rng(bj.SEED); pick = rng.choice(len(y_), bj.knob(2500, 400), replace=False)
Xe = df.loc[vak, cols].to_numpy(np.float32)[pick]; ye_ = y_[pick]; base = np.abs(ye_ - m.predict(Xe)).mean(); pi = {}
for j, c in enumerate(cols):
    d = []
    for r in range(3):
        X2 = Xe.copy(); X2[:, j] = rng.permutation(X2[:, j]); d.append(np.abs(ye_ - m.predict(X2)).mean() - base)
    pi[c] = np.mean(d)
pi = pd.Series(pi).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 5.2)); pi.head(14)[::-1].plot.barh(ax=ax, color="#4c78a8"); ax.set_xlabel("increase in log-scale miss when the column is shuffled"); ax.set_title("Permutation importance (exam rows)")
nbp = pi[[c for c in pi.index if c.startswith(("city", "up_"))]].sum()
rep.fig(fig, "exam_permutation", f"Shuffling {pi.index[0]} hurts most (+{pi.iloc[0]:.3f} log units); the neighbour columns together account for {100*nbp/pi.clip(lower=0).sum():.0f}% of the total damage, and the wind-aware up_* columns for {100*pi[[c for c in pi.index if c.startswith('up_')]].clip(lower=0).sum()/pi.clip(lower=0).sum():.0f}%.", "5. Exam: what the model uses")
import shap
sp = Xe[:bj.knob(2000, 300)]; sv = shap.TreeExplainer(m).shap_values(sp); sm = pd.Series(np.abs(sv).mean(0), index=cols).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(7, 5.2)); sm.head(14)[::-1].plot.barh(ax=ax, color="#59a14f"); ax.set_xlabel("mean absolute SHAP value (log units)"); ax.set_title("SHAP importance (exam rows)")
top5p, top5s = set(pi.index[:5]), set(sm.index[:5])
rep.fig(fig, "exam_shap", f"SHAP ranks {sm.index[0]} first ({sm.iloc[0]:.3f} log units on average) and {sm.index[1]} second; {len(top5p & top5s)} of the top 5 columns match the permutation ranking, so the two methods {'mostly agree' if len(top5p & top5s) >= 4 else 'agree only in part'}.", "5. Exam: what the model uses")
rep.result("EXAM top column by permutation", pi.index[0]); rep.result("EXAM top column by SHAP", sm.index[0]); rep.result("EXAM top-5 overlap between the two methods", int(len(top5p & top5s)))
pdp_dir = {}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for a, c in zip(ax, ["up_gap", "city_gap"]):
    j = cols.index(c); q = np.nanpercentile(Xe[:, j], np.linspace(3, 97, 25)); pdp = []
    for v in q: X2 = Xe.copy(); X2[:, j] = v; pdp.append(m.predict(X2).mean())
    pdp_dir[c] = pdp[-1] - pdp[0]; a.plot(q, pdp, marker="o", ms=3); a.set_xlabel(f"{c} (neighbour level minus own level, log units)"); a.set_ylabel("average forecast (log PM2.5, 6 h ahead)"); a.set_title(c)
    rep.result(f"EXAM partial dependence span, {c} (log units)", round(float(max(pdp) - min(pdp)), 3))
rep.fig(fig, "exam_partial_dependence", f"Setting every row's gap to a chosen value, the 6-hour forecast moves by {rep.res['EXAM partial dependence span, up_gap (log units)']:.2f} log units across the range of the upwind gap and by {rep.res['EXAM partial dependence span, city_gap (log units)']:.2f} across the city gap; the forecast {'rises' if pdp_dir['up_gap'] > 0 else 'falls'} with the upwind gap and {'rises' if pdp_dir['city_gap'] > 0 else 'falls'} with the city gap.", "5. Exam: what the model uses")

# %% [markdown]
# ## 8. Scoreboard
# %%
rows = [("X1", "boosted trees beat persistence, gain larger at 24 h than 1 h", bool((gp > 0).all() and gp[4] > gp[0])), ("X2", "upwind beats both placebos at 1, 3, 6 h with range clear of zero", bool(x2)), ("X3", "upwind beats closeness-only at 3 h, range clear of zero", bool(x3)), ("X4", "arrival beats both placebos at 1, 3, 6 h, range clear of zero", bool(x4)), ("X5", "city+up alarm beats own; downwind placebo within 0.01 of own", bool(pr["city+up"] > pr["own"] and abs(pr["down"] - pr["own"]) <= .01)), ("X6", "errors biggest in winter and at night", bool(wint > rest and evening > nightrest)), ("X7", "wind-aware features still help on top of the city average at 1, 3, 6 h", x7)]
tabx = pd.DataFrame(rows, columns=["guess", "what", "verdict"]); tabx["verdict"] = np.where(tabx.verdict, "confirmed", "rejected")
fig, ax = plt.subplots(figsize=(10, 3.2)); ax.axis("off"); tb = ax.table(cellText=tabx.values, colLabels=tabx.columns, loc="center", cellLoc="left", colWidths=[.07, .73, .2]); tb.auto_set_font_size(False); tb.set_fontsize(8.5); tb.scale(1, 1.6)
for r in range(len(tabx)): tb[r + 1, 2].set_facecolor("#c7e9c0" if tabx.verdict[r] == "confirmed" else "#fcbba1")
nok = int((tabx.verdict == "confirmed").sum())
rep.fig(fig, "exam_scoreboard", f"{nok} of {len(tabx)} exam guesses were confirmed and {len(tabx)-nok} rejected; they were written down before the exam was opened and nothing was changed after seeing it.", "6. Scoreboard")
rep.result("exam guesses confirmed", f"{nok} of {len(tabx)}")
print(rep.count(), "figures in total")
