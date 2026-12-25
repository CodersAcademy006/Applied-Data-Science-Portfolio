# %% [markdown]
# # US air pollution, part 4: the sealed exam (2014-01 to 2016-05)
#
# **What is new here.** This is the only notebook that loads the months from 2014 on. Everything else was decided in notebooks 1 to 3 and saved in `reports/finalists.json`: the penalty, the trend settings, which forecaster is named best, and the noisiness cut-offs for "I do not know". Nothing is changed after seeing the exam numbers. If the result is bad it stays bad.
#
# **The exam.** Stand at the end of 2013, use only history up to then, and forecast every monthly average from January 2014 to May 2016 (29 months, longer than the 24 months we practised on). Score as before: average `|forecast - truth|` over the months, as a percent of the monitor's average level over its last 36 months before the origin. Monitors need at least 6 exam months of truth to be scored.
#
# **Honest ranges.** Every average comes with a 95% range from a **cluster bootstrap**: we redraw the monitors with replacement 1,000 times (whole monitors, because the 29 months of one monitor are not independent) and take the 2.5th and 97.5th percentiles of the average.
#
# **Two ways to read the best model.** (1) An **ablation ladder**: switch off one ingredient at a time. (2) **Permutation importance**: shuffle one feature of the boosted model among the exam rows and see how much worse the forecast gets.
#
# ## Hypotheses written before opening the exam
# * **H17.** The model named best on development months (gradient boosting) is still best on the exam when all four gases are averaged, and its 95% range lies fully below the seasonal naive range.
# * **H18.** Exam error is higher than development error for the locked model (the future is harder than the past), by more than 10% relative.
# * **H19.** The like-for-like slope still beats the plain state slope on the exam on average.
# * **H20.** An 80% prediction interval built from development errors covers between 70% and 90% of exam values.
# * **H21.** Keeping only the calmest 80% of monitors lowers the exam error against forecasting all monitors.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report
from data import OUT_DIR, POLS, EXAM_START, site_month
from analysis import *
sns.set_palette("deep")
rep = Report(OUT_DIR)
fin = json.load(open(PROJ / "reports" / "finalists.json"))                 # written by notebook 3 before this one runs
CFG, CFGP, C = fin["cfg"], fin["cfg_plain"], fin["penalty_c"]
tA = site_month()                                                           # full file including the exam months
t = tA[tA.month < EXAM_START]                                               # everything the models may see
FL = floors(t); PC = dict(zip(POLS, sns.color_palette("deep", 4)))
T = pd.Timestamp("2013-12-01"); TG = list(pd.date_range("2014-01-01", EXAM_END, freq="MS")); HZ = len(TG)
print("exam months:", HZ, "| locked:", fin["overall_best"], "| per gas:", fin["best_per_gas"])

# %% [markdown]
# ## 1. Run every forecaster once on the exam
# **Why:** all nine, with the settings fixed in notebook 3, so the table can show where the locked choice sits among them. Nothing is retuned.

# %%
t0 = time.time()
months = pd.date_range(DEV_START, T, freq="MS"); pen = C * np.log(len(months))
res, el, sl = rule_models(t, T, TG, FL, CFG, pen)
res_p, _, _ = rule_models(t, T, TG, FL, CFGP, pen, with_break=False)
origins = list(pd.date_range("2003-12-01", T - pd.DateOffset(months=12), freq="12MS"))
Fp, mdl, ntr = gbm_fit_predict(t, T, HZ, FL, origins, sl_cache={T: sl})
TR, HL, ERR, PR = {}, {}, {}, {}
for pol in POLS:
    sites = el[pol]; tru = make_wide(tA, pol, ALL_MONTHS).loc[TG].reindex(columns=sites)
    keep = [s for s in sites if tru[s].notna().sum() >= 6]; TR[pol] = tru[keep]; HL[pol] = hist_levels(t, pol, T)
    res[pol]["plus plain state trend"] = res_p[pol]["plus plain state trend"]
    res[pol]["gradient boosting"] = Fp[Fp.p == pol].pivot_table(index="target_month", columns="site", values="pred").reindex(index=TG, columns=sites)
    PR[pol] = res[pol]
    for m, pr in res[pol].items(): ERR[(pol, m)] = rel_mae(pr, TR[pol], HL[pol])
MODELS = list(res["NO2"].keys())
n_el = {p: len(el[p]) for p in POLS}; n_sc = {p: TR[p].shape[1] for p in POLS}
print("seconds", round(time.time() - t0, 1), "| eligible", n_el, "| scored", n_sc)
for p in POLS: rep.result(f"EXAM monitors scored {p}", n_sc[p])
rep.result("EXAM months scored", HZ)
E = pd.DataFrame({p: {m: ERR[(p, m)].mean() for m in MODELS} for p in POLS}); E["mean of gases"] = E.mean(axis=1)
rng = np.random.default_rng(42)
BC = {}
def boot(m, p=None, n=1000):
    """Bootstrap of the average error over monitors (cached, so every figure shows the same range); p=None averages the four gases' averages with each gas resampled separately."""
    if (m, p) not in BC:
        BC[(m, p)] = _boot(m, p, n)
    return BC[(m, p)]
def _boot(m, p, n):
    if p is not None:
        return cluster_boot(ERR[(p, m)], n)
    draws = np.array([[ERR[(q, m)].dropna().values[rng.integers(0, len(ERR[(q, m)].dropna()), len(ERR[(q, m)].dropna()))].mean() for q in POLS] for _ in range(n)]).mean(axis=1)
    return float(E.loc[m, "mean of gases"]), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))

# %% [markdown]
# ## 2. The headline: locked model against the lazy rule
# **Why:** the lazy rule is "next year looks like this year" (seasonal naive). Bars are the average error, whiskers the 95% range.

# %%
fig, ax = plt.subplots(1, 5, figsize=(15, 3.8)); names = ["seasonal naive", fin["overall_best"]]
H_ = {}
for a, p in zip(ax, POLS + ["mean of gases"]):
    for i, m in enumerate(names):
        mean, lo, hi = boot(m, None if p == "mean of gases" else p); H_[(m, p)] = (mean, lo, hi)
        a.bar(i, mean, color=["#bbbbbb", PC.get(p, "#4c78a8")][i]); a.errorbar(i, mean, yerr=[[mean - lo], [hi - mean]], color="k", capsize=4)
    a.set_xticks([0, 1]); a.set_xticklabels(["seasonal\nnaive", "locked\nmodel"]); a.set_title(p if p != "mean of gases" else "average of 4 gases")
ax[0].set_ylabel("error, % of level")
sk = {p: 1 - H_[(names[1], p)][0] / H_[("seasonal naive", p)][0] for p in POLS + ["mean of gases"]}
sep = H_[(names[1], "mean of gases")][2] < H_[("seasonal naive", "mean of gases")][1]
rep.fig(fig, "exam_headline", f"Exam error, naive against {names[1]}: " + ", ".join(f"{p} {H_[('seasonal naive',p)][0]:.1f} vs {H_[(names[1],p)][0]:.1f}" for p in POLS) + f"; averaged over gases {H_[('seasonal naive','mean of gases')][0]:.1f} vs {H_[(names[1],'mean of gases')][0]:.1f} ({sk['mean of gases']*100:+.0f}% skill). Ranges {'do not overlap' if sep else 'overlap'} on the four-gas average.", "1. The exam")
rep.result("EXAM naive error (%)", H_[("seasonal naive", "mean of gases")][0]); rep.result("EXAM locked model", names[1]); rep.result("EXAM locked model error (%)", H_[(names[1], "mean of gases")][0])
rep.result("EXAM locked model range", [H_[(names[1], "mean of gases")][1], H_[(names[1], "mean of gases")][2]]); rep.result("EXAM naive range", [H_[("seasonal naive", "mean of gases")][1], H_[("seasonal naive", "mean of gases")][2]])
rep.result("EXAM skill against naive (%)", sk["mean of gases"] * 100)
for p in POLS: rep.result(f"EXAM skill {p} (%)", sk[p] * 100); rep.result(f"EXAM locked error {p}", H_[(names[1], p)][0]); rep.result(f"EXAM naive error {p}", H_[("seasonal naive", p)][0])

# %% [markdown]
# ## 3. All nine forecasters on the exam
# **Why:** to see whether the ranking from development months survived.

# %%
bt = {m: boot(m) for m in MODELS}; order = sorted(MODELS, key=lambda m: bt[m][0])
fig, ax = plt.subplots(figsize=(8, 4.4))
ax.barh(range(len(order)), [bt[m][0] for m in order][::-1], color=["#4c78a8" if m == fin["overall_best"] else "#bbbbbb" for m in order][::-1])
ax.errorbar([bt[m][0] for m in order][::-1], range(len(order)), xerr=[[bt[m][0] - bt[m][1] for m in order][::-1], [bt[m][2] - bt[m][0] for m in order][::-1]], fmt="none", color="k", capsize=3)
ax.set_yticks(range(len(order))); ax.set_yticklabels(order[::-1], fontsize=8); ax.set_xlabel("exam error, % of level (average over gases)")
dev_rank = list(pd.Series(fin["dev_error"]).apply(lambda d: np.mean(list(d.values()))).sort_values().index)
from scipy.stats import spearmanr
rho = float(spearmanr([dev_rank.index(m) for m in MODELS], [order.index(m) for m in MODELS])[0])
rep.fig(fig, "exam_all_models", f"Exam ranking, best first: " + ", ".join(f"{m} {bt[m][0]:.1f}" for m in order[:3]) + f" ... worst {order[-1]} {bt[order[-1]][0]:.1f}. Rank correlation with the development ranking: {rho:+.2f}.", "1. The exam")
rep.result("EXAM rank correlation with dev ranking", rho); rep.result("EXAM errors by model", {m: round(bt[m][0], 2) for m in order})

# %% [markdown]
# ## 4. Did the future turn out harder than the past?
# **Why:** H18. Same model, same score, the dev tests against the exam.

# %%
dev = pd.Series(fin["dev_error"]).apply(pd.Series)
fig, ax = plt.subplots(figsize=(6.5, 5.2))
for m in MODELS:
    for p in POLS: ax.scatter(dev.loc[m, p], E.loc[m, p], color=PC[p], s=22, alpha=.8)
mx = max(dev.values.max(), E[POLS].values.max()) * 1.05; ax.plot([0, mx], [0, mx], color="grey", ls="--"); ax.set_xlabel("development error (%)"); ax.set_ylabel("exam error (%)")
for p in POLS: ax.scatter([], [], color=PC[p], label=p)
ax.legend(fontsize=8)
ratio = float(np.mean([E.loc[fin["overall_best"], p] / dev.loc[fin["overall_best"], p] for p in POLS])); all_r = float((E[POLS].values / dev[POLS].values).mean())
rep.fig(fig, "dev_vs_exam", f"Each dot is one forecaster and one gas. Points above the dashed line did worse on the exam than in development. For the locked model the exam error is {ratio:.2f} times the development error on average; across all forecasters {all_r:.2f} times.", "1. The exam")
rep.result("EXAM over dev error ratio (locked)", ratio); rep.result("EXAM over dev error ratio (all)", all_r)

# %% [markdown]
# ## 5. Skill against seasonal naive with ranges, gas by gas
# **Why:** one number per gas hides which gases the model really helps. Skill is `1 - error / naive error`; positive means better than naive. Paired bootstrap over monitors.

# %%
def skill_ci(m, p, n=1000):
    a = ERR[(p, m)].dropna(); b = ERR[(p, "seasonal naive")].reindex(a.index); r = np.random.default_rng(7); i = r.integers(0, len(a), (n, len(a)))
    s = 1 - a.values[i].mean(axis=1) / b.values[i].mean(axis=1); return float(1 - a.mean() / b.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
shown = ["climatology, last 3 years", "level + season", "plus plain state trend", "plus like-for-like trend", "plus own-monitor trend", "level + season since last break", "gradient boosting"]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.8), sharex=False)
SK = {}
for a, p in zip(ax, POLS):
    for i, m in enumerate(shown):
        s, lo, hi = skill_ci(m, p); SK[(m, p)] = (s, lo, hi); a.errorbar(s * 100, i, xerr=[[s * 100 - lo * 100], [hi * 100 - s * 100]], fmt="o", color=PC[p], capsize=3)
    a.axvline(0, color="k"); a.set_yticks(range(len(shown))); a.set_yticklabels(shown if p == POLS[0] else [""] * len(shown), fontsize=7); a.set_title(p); a.set_xlabel("skill against naive (%)")
pos = sum(SK[(fin["overall_best"], p)][1] > 0 for p in POLS)
rep.fig(fig, "exam_skill", f"{fin['overall_best']} beats seasonal naive with a 95% range fully above zero for {pos} of 4 gases (skill: " + ", ".join(f"{p} {SK[(fin['overall_best'],p)][0]*100:+.0f}%" for p in POLS) + ").", "1. The exam")
rep.result("EXAM gases where locked model clearly beats naive", int(pos))

# %% [markdown]
# ## 6. Plain slope against like-for-like slope on the exam (the central idea)
# **Why:** H19. Notebook 3 found a small edge for the like-for-like slope. Does it hold on new months?

# %%
dfx = pd.concat([(ERR[(p, "plus plain state trend")] - ERR[(p, "plus like-for-like trend")]).rename("d").to_frame().assign(pol=p) for p in POLS]).dropna()
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
for a, p in zip(ax, POLS):
    v = dfx[dfx.pol == p].d; a.hist(v.clip(-25, 25), bins=25, color=PC[p]); a.axvline(0, color="k"); a.axvline(v.mean(), color="crimson", ls="--"); a.set_title(f"{p}: mean {v.mean():+.2f}, wins {(v>0).mean()*100:.0f}%"); a.set_xlabel("plain minus like-for-like error (points)")
ax[0].set_ylabel("monitors")
lo_, hi_ = np.percentile([dfx.d.values[rng.integers(0, len(dfx), len(dfx))].mean() for _ in range(1000)], [2.5, 97.5]); wl = float((dfx.d > 0).mean())
rep.fig(fig, "exam_central_idea", f"On the exam the like-for-like slope is closer for {wl*100:.0f}% of monitor-gas pairs; mean gain {dfx.d.mean():+.2f} points (95% range {lo_:+.2f} to {hi_:+.2f}), per gas " + ", ".join(f"{p} {dfx[dfx.pol==p].d.mean():+.2f}" for p in POLS) + ".", "2. The central idea")
rep.result("EXAM like-for-like win share", wl); rep.result("EXAM like-for-like mean gain (points)", float(dfx.d.mean())); rep.result("EXAM like-for-like gain range", [float(lo_), float(hi_)])

# %% [markdown]
# ## 7. What the forecasts look like against the real months
# **Why:** pictures of the forecast against the truth. For each gas, the average over scored monitors of each month's value (in each monitor's own units divided by its level, so a big monitor does not dominate).

# %%
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True)
for a, p in zip(ax, POLS):
    hl = HL[p].reindex(TR[p].columns); tru = (TR[p] / hl).mean(axis=1)
    a.plot(tru.index, tru, color="k", lw=2, label="truth")
    for m, c in (("seasonal naive", "#999999"), ("plus like-for-like trend", "#4e79a7"), ("gradient boosting", "#e15759")):
        a.plot(tru.index, (np.exp(PR[p][m][TR[p].columns]) / hl).mean(axis=1), color=c, lw=1.3, label=m)
    a.set_title(p); a.tick_params(axis="x", rotation=30)
ax[0].set_ylabel("average of value / usual level"); ax[0].legend(fontsize=7)
tail = {p: float(((np.exp(PR[p]["gradient boosting"][TR[p].columns]) / HL[p].reindex(TR[p].columns)).mean(axis=1).iloc[-6:].mean()) / ((TR[p] / HL[p].reindex(TR[p].columns)).mean(axis=1).iloc[-6:].mean()) - 1) for p in POLS}
rep.fig(fig, "exam_forecast_vs_truth", "Average forecast against average truth. In the last 6 exam months the boosted forecast sits this far from the truth on average: " + ", ".join(f"{p} {tail[p]*100:+.0f}%" for p in POLS) + ".", "1. The exam")
for p in POLS: rep.result(f"EXAM last-6-month bias {p}", tail[p])

# %% [markdown]
# ## 8. Error by months ahead
# **Why:** the exam reaches 29 months, 5 more than we ever practised. Beyond month 24 the boosted model has never seen a horizon, so it is the one to watch.

# %%
def hz_curve(m, p):
    pr = np.exp(PR[p][m][TR[p].columns]); return ((pr - TR[p]).abs() / HL[p].reindex(TR[p].columns) * 100).mean(axis=1).values
fig, ax = plt.subplots(1, 4, figsize=(15, 3.5), sharex=True); HC = {}
for a, p in zip(ax, POLS):
    for m in ["seasonal naive", "level + season", "plus like-for-like trend", "gradient boosting"]: HC[(m, p)] = hz_curve(m, p); a.plot(range(1, HZ + 1), HC[(m, p)], label=m, lw=1.5)
    a.axvline(24.5, color="grey", ls="--"); a.set_title(p); a.set_xlabel("months ahead")
ax[0].set_ylabel("error, % of level"); ax[0].legend(fontsize=7)
late = {p: float(np.mean(HC[("gradient boosting", p)][24:]) / np.mean(HC[("gradient boosting", p)][:6])) for p in POLS}
rep.fig(fig, "exam_horizon", "Boosted error in months 25 to 29 divided by error in months 1 to 6: " + ", ".join(f"{p} {late[p]:.2f}" for p in POLS) + ". The dashed line marks the longest horizon seen in development.", "3. Where it fails")
for p in POLS: rep.result(f"EXAM late over early error ratio {p}", late[p])

# %% [markdown]
# ## 9. Which kind of monitor is forecast badly?
# **Why:** an average hides groups. Groups are fixed before looking: cities with one monitor against several, the cleanest third against the dirtiest third of monitors (by their own level), a short against a long record, and monitors with a level shift in the last 36 months of development against none.

# %%
meta = t.drop_duplicates("site").set_index("site"); ncity = meta.groupby("city").size()
rows = []
for p in POLS:
    L = logwide(t, p, months, FL)[TR[p].columns]; since = last_break_since(L, T, pen)
    e = ERR[(p, fin["overall_best"])]; 
    for s in TR[p].columns:
        rows.append((s, p, e[s], ERR[(p, "seasonal naive")][s], ncity[meta.loc[s, "city"]], HL[p][s], int(L[s].notna().sum()), bool(since[s] > T - pd.DateOffset(months=36)), meta.loc[s, "State"]))
Gp = pd.DataFrame(rows, columns=["site", "pol", "err", "naive", "ncity", "lvl", "rec", "recent_break", "state"])
Gp["tercile"] = Gp.groupby("pol").lvl.transform(lambda v: pd.qcut(v, 3, labels=["cleanest third", "middle third", "dirtiest third"]))
Gp["city_size"] = np.where(Gp.ncity >= 2, "city with 2+ monitors", "single-monitor city"); Gp["record"] = np.where(Gp.rec >= 120, "120+ months", "under 120 months"); Gp["shift"] = np.where(Gp.recent_break, "level shift in last 3 years", "no recent shift")
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6)); SG = {}
for a, col in zip(ax, ["city_size", "tercile", "record", "shift"]):
    g = Gp.groupby(col).agg(err=("err", "mean"), naive=("naive", "mean"), n=("err", "size")); SG[col] = g
    x = np.arange(len(g)); a.bar(x - .18, g.naive, .36, color="#bbbbbb", label="naive"); a.bar(x + .18, g.err, .36, color="#4c78a8", label="locked"); a.set_xticks(x); a.set_xticklabels([f"{i}\n(n={n})" for i, n in zip(g.index, g.n)], fontsize=7)
ax[0].set_ylabel("error, % of level"); ax[0].legend(fontsize=7)
spread = max(g.err.max() / g.err.min() for g in SG.values())
rep.fig(fig, "exam_subgroups", f"Error of the locked model by group: " + "; ".join(f"{i} {r.err:.1f} (n={int(r.n)})" for g in SG.values() for i, r in g.iterrows()) + f". The widest gap inside one grouping is a factor of {spread:.1f}.", "3. Where it fails")
rep.result("EXAM subgroup errors", {f"{col}: {i}": round(float(r.err), 2) for col, g in SG.items() for i, r in g.iterrows()})

# %% [markdown]
# ## 10. The ten worst monitors
# **Why:** see what the failures have in common.

# %%
w = Gp.sort_values("err", ascending=False).head(10)
fig, ax = plt.subplots(figsize=(8, 4)); lab = [f"{meta.loc[s,'city'][:22]} {p}" for s, p in zip(w.site, w.pol)]
ax.barh(range(10), w.err.values[::-1], color=[PC[p] for p in w.pol.values[::-1]]); ax.set_yticks(range(10)); ax.set_yticklabels(lab[::-1], fontsize=8); ax.set_xlabel("exam error, % of level")
sh = (w.pol == "SO2").mean(); rep.fig(fig, "worst_monitors", f"The ten worst monitor-gases have errors from {w.err.min():.0f}% to {w.err.max():.0f}% of level; {sh*100:.0f}% of them are SO2 and {(w.pol=='CO').mean()*100:.0f}% CO. Of the {len(Gp)} scored monitor-gases, {(Gp.err > 100).sum()} are off by more than 100% of their level.", "3. Where it fails")
rep.result("EXAM monitors off by more than 100%", int((Gp.err > 100).sum()))

# %% [markdown]
# ## 11. Prediction ranges: honest or too confident?
# **Why:** H20. A forecast without a range is a guess. We build an 80% range per gas from the development tests only: the 10th and 90th percentile of `log(truth / forecast)` over development monitor-months of the locked model. The range is the forecast times those two factors. We then count how often exam truth falls inside.
# The dev residuals are recomputed here from the same three development tests as in notebook 3, so nothing from the exam is used.

# %%
FOLDS = [pd.Timestamp(x) for x in fin["folds"]]; qs = {}
for f in FOLDS:
    tg = list(pd.date_range(f + pd.DateOffset(months=1), periods=24, freq="MS"))
    r_, e_, s_ = rule_models(t, f, tg, FL, CFG, C * np.log(len(pd.date_range(DEV_START, f, freq="MS"))), with_break=False)
    for p in POLS:
        tru = make_wide(t, p, DEV_MONTHS).loc[tg].reindex(columns=e_[p]); name = "plus like-for-like trend"
        z = np.log(tru.clip(lower=FL[p])) - r_[p][name]; qs.setdefault(p, []).append(z.stack())
band = {p: np.percentile(pd.concat(qs[p]).dropna(), [10, 90]) for p in POLS}
cov = {}; covh = {}
for p in POLS:
    z = np.log(TR[p].clip(lower=FL[p])) - PR[p]["plus like-for-like trend"][TR[p].columns]; ok = z.notna()
    inside = ((z >= band[p][0]) & (z <= band[p][1]))[ok]; cov[p] = float(inside.stack().mean()); covh[p] = inside.mean(axis=1).values
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
ax[0].bar(POLS, [cov[p] * 100 for p in POLS], color=[PC[p] for p in POLS]); ax[0].axhline(80, color="crimson", ls="--"); ax[0].set_ylabel("% of exam months inside the 80% range"); ax[0].set_ylim(0, 100)
for i, p in enumerate(POLS): ax[0].text(i, cov[p] * 100 + 1, f"{cov[p]*100:.0f}", ha="center")
for p in POLS: ax[1].plot(range(1, HZ + 1), covh[p] * 100, color=PC[p], label=p)
ax[1].axhline(80, color="crimson", ls="--"); ax[1].set_xlabel("months ahead"); ax[1].set_ylabel("% inside"); ax[1].legend(ncol=4, fontsize=8)
allc = float(np.mean(list(cov.values())))
rep.fig(fig, "exam_interval_coverage", f"An 80% range from development errors covered {allc*100:.0f}% of exam values on average; per gas " + ", ".join(f"{p} {cov[p]*100:.0f}%" for p in POLS) + ". Below 80% means the future was wider than the past.", "4. Ranges and refusing")
for p in POLS: rep.result(f"EXAM 80% range coverage {p}", cov[p])
rep.result("EXAM 80% range coverage mean", allc)

# %% [markdown]
# ## 12. Saying "I do not know" on the exam
# **Why:** H21. The cut-off for "too noisy" was fixed in notebook 3 (the 80th percentile of development noisiness per gas). We apply it to the exam monitors and compare error on the monitors we kept and the ones we refused.

# %%
thr = fin["abstain_vol_cut"]; rows = []
for p in POLS:
    L = logwide(t, p, months, FL)[TR[p].columns]; vol = L.iloc[-36:].sub(L.iloc[-36:].mean()).abs().mean(); e = ERR[(p, fin["overall_best"])]
    rows.append(pd.DataFrame({"vol": vol, "err": e, "pol": p, "keep": vol <= thr[p]}))
Ab = pd.concat(rows).dropna()
kept = Ab[Ab.keep].err.mean(); allm = Ab.err.mean(); ref = Ab[~Ab.keep].err.mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.7))
x = np.arange(4); kk = [Ab[(Ab.pol == p) & Ab.keep].err.mean() for p in POLS]; aa = [Ab[Ab.pol == p].err.mean() for p in POLS]; rr = [Ab[(Ab.pol == p) & ~Ab.keep].err.mean() for p in POLS]
ax[0].bar(x - .27, aa, .27, color="#bbbbbb", label="forecast everyone"); ax[0].bar(x, kk, .27, color="#4c78a8", label="calmest 80% only"); ax[0].bar(x + .27, rr, .27, color="#e15759", label="refused 20%"); ax[0].set_xticks(x); ax[0].set_xticklabels(POLS); ax[0].set_ylabel("exam error, % of level"); ax[0].legend(fontsize=7)
cv = np.linspace(.3, 1, 15); q = Ab.sort_values("vol")
for p in POLS:
    qq = Ab[Ab.pol == p].sort_values("vol"); ax[1].plot(cv * 100, [qq.err.iloc[:max(int(len(qq) * c), 1)].mean() for c in cv], color=PC[p], label=p)
ax[1].set_xlabel("share of monitors forecast (%)"); ax[1].set_ylabel("error, % of level"); ax[1].legend(ncol=4, fontsize=8)
rep.fig(fig, "exam_abstain", f"Refusing the noisiest 20% (cut-offs fixed in development) moves the exam error from {allm:.1f} to {kept:.1f}; the refused monitors had {ref:.1f}. Kept share: {Ab.keep.mean()*100:.0f}%.", "4. Ranges and refusing")
rep.result("EXAM abstain: error all", float(allm)); rep.result("EXAM abstain: error kept", float(kept)); rep.result("EXAM abstain: error refused", float(ref)); rep.result("EXAM abstain: kept share", float(Ab.keep.mean()))

# %% [markdown]
# ## 13. Reading the model, method 1: the ablation ladder
# **Why:** switch ingredients on one at a time and watch the exam error. Each rung adds one thing to the one below.

# %%
ladder = ["climatology, all years", "level + season", "plus like-for-like trend", "gradient boosting"]
lab = ["history average\nfor each calendar month", "last years' level\n+ season", "+ like-for-like\ntrend", "boosted model\n(all features)"]
lad = {p: [E.loc[m, p] for m in ladder] for p in POLS}
fig, ax = plt.subplots(figsize=(10, 3.8)); w = .2
for i, p in enumerate(POLS): ax.bar(np.arange(4) + (i - 1.5) * w, lad[p], w, color=PC[p], label=p)
ax.set_xticks(range(4)); ax.set_xticklabels(lab, fontsize=8); ax.set_ylabel("exam error, % of level"); ax.legend(ncol=4)
step = {p: (lad[p][1] - lad[p][2]) / lad[p][1] for p in POLS}
rep.fig(fig, "exam_ablation", "Adding a like-for-like trend to level + season changes the exam error by " + ", ".join(f"{p} {-step[p]*100:+.0f}%" for p in POLS) + f"; the boosted model changes it by a further " + ", ".join(f"{p} {(lad[p][3]/lad[p][2]-1)*100:+.0f}%" for p in POLS) + ".", "5. Reading the model")
for p in POLS: rep.result(f"EXAM trend step {p} (%)", float(-step[p] * 100))

# %% [markdown]
# ## 14. Reading the model, method 2: permutation importance
# **Why:** a second, different look. We take the exam rows, shuffle one feature across rows (so it keeps its distribution but loses its link to the row), predict again with the same trained model, and measure how much the exam error rises.

# %%
truth_rows = []
for p in POLS:
    s = TR[p].stack().rename("truth").reset_index(); s.columns = ["target_month", "site", "truth"]; s["p"] = p; truth_rows.append(s)
X = Fp.merge(pd.concat(truth_rows), on=["target_month", "site", "p"], how="inner")
X["hl"] = [HL[p].get(s, np.nan) for p, s in zip(X.p, X.site)]; X = X.dropna(subset=["hl"]).reset_index(drop=True)
def err_of(pred_log): return float((np.exp(pred_log) - X.truth).abs().div(X.hl).mean() * 100)
base_e = err_of(X.lvl + mdl.predict(X[GB_FEATS])); r = np.random.default_rng(1); pi = {}
for f_ in GB_FEATS:
    v = []
    for _ in range(5):
        Z = X[GB_FEATS].copy(); Z[f_] = r.permutation(Z[f_].values); v.append(err_of(X.lvl + mdl.predict(Z)) - base_e)
    pi[f_] = (float(np.mean(v)), float(np.std(v)))
pis = pd.Series({k: v[0] for k, v in pi.items()}).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.barh(pis.index, pis.values, xerr=[pi[k][1] for k in pis.index], color="#4c78a8"); ax.set_xlabel("rise in exam error when the feature is shuffled (points)")
ordab = list(pis.sort_values(ascending=False).index)
rep.fig(fig, "exam_permutation", f"Shuffling {ordab[0]} hurts most (+{pis[ordab[0]]:.1f} points on a base of {base_e:.1f}), then {ordab[1]} (+{pis[ordab[1]]:.1f}) and {ordab[2]} (+{pis[ordab[2]]:.1f}). Whiskers are the spread over 5 shuffles.", "5. Reading the model")
rep.result("EXAM permutation importance (points)", {k: round(v, 2) for k, v in pis.items()}); rep.result("EXAM boosted base error on rows", base_e)

# %% [markdown]
# ## 15. Error by calendar month
# **Why:** the season is half the story. Which months of the year are hard?

# %%
mon = {}
for p in POLS:
    pr = np.exp(PR[p][fin["overall_best"]][TR[p].columns]); e = ((pr - TR[p]).abs() / HL[p].reindex(TR[p].columns) * 100).mean(axis=1); mon[p] = e.groupby(e.index.month).mean()
Mn = pd.DataFrame(mon)
fig, ax = plt.subplots(figsize=(8, 3.6)); sns.heatmap(Mn.T, annot=True, fmt=".0f", cmap="YlOrRd", ax=ax, cbar=False); ax.set_xlabel("calendar month of the target"); ax.grid(False)
rep.fig(fig, "exam_by_month", "Hardest calendar month per gas: " + ", ".join(f"{p} month {int(Mn[p].idxmax())} ({Mn[p].max():.0f}%)" for p in POLS) + "; easiest: " + ", ".join(f"{p} month {int(Mn[p].idxmin())} ({Mn[p].min():.0f}%)" for p in POLS) + ".", "3. Where it fails")

# %% [markdown]
# ## 16. Verdicts and what goes to the report

# %%
best_exam = order[0]; loc = fin["overall_best"]
Hs = [("H17 dev winner still wins and clears naive", f"best on exam: {best_exam}; locked {bt[loc][0]:.1f} (range {bt[loc][1]:.1f} to {bt[loc][2]:.1f}) against naive {bt['seasonal naive'][0]:.1f} (range {bt['seasonal naive'][1]:.1f} to {bt['seasonal naive'][2]:.1f})", best_exam == loc and bt[loc][2] < bt["seasonal naive"][1]),
      ("H18 exam error 10% above dev error", f"ratio {ratio:.2f}", ratio > 1.10),
      ("H19 like-for-like slope still wins", f"mean gain {dfx.d.mean():+.2f} points, range {lo_:+.2f} to {hi_:+.2f}", dfx.d.mean() > 0),
      ("H20 80% range covers 70 to 90%", f"coverage {allc*100:.0f}%", .70 <= allc <= .90),
      ("H21 refusing the noisiest 20% lowers error", f"{allm:.1f} to {kept:.1f}", kept < allm)]
for h in Hs: rep.result("verdict: " + h[0], {"evidence": h[1], "held": bool(h[2])})
fig = verdict_fig(Hs)
rep.fig(fig, "verdicts_exam", f"{sum(h[2] for h in Hs)} of {len(Hs)} exam hypotheses held: " + ", ".join(f"{h[0].split()[0]} {'held' if h[2] else 'failed'}" for h in Hs) + ".", "6. Verdicts")
