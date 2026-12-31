# %% [markdown]
# # US air pollution, part 3: forecasting two years ahead, tested in time order
#
# Still only months before 2014. The final exam opens in notebook 4.
#
# **The task.** Stand at the end of a year, look at everything a monitor measured up to then, and forecast each of its next 24 monthly averages. That is the job of anyone who has to plan around next year's air.
#
# **How we test it (rolling origin).** We pretend to stand at three past dates (end of 2007, 2009 and 2011), forecast the next 24 months from data up to that date only, and compare with what happened. Three separate tests tell us how stable a method is; a single test could be luck.
#
# **Score.** For each monitor, the average of `|forecast - truth|` over the 24 months, divided by the monitor's own average level in its last 36 training months, times 100. A score of 20 means "off by about 20% of the usual level". It is computed in real units because the logs of tiny SO2 and CO values are too noisy to score on. Averages are taken over monitors, then over the three tests.
#
# **Who can be forecast.** A monitor needs at least 60 good months of history and a reading in the 24 months before the origin (`eligible` in `src/analysis.py`). Monitors that opened later cannot be forecast and are counted, not hidden.
#
# **The forecasters** (all work on log values; all use only data up to the origin):
# 1. **Seasonal naive**: the same month of the last year that had one.
# 2. **Climatology, all years**: average of that calendar month over all history.
# 3. **Climatology, last 3 years**.
# 4. **Level + season**: the monitor's average log level over the last 3 years plus the typical calendar-month deviation.
# 5. **Plus plain state trend**: level + season, plus the slope of the state's plain-average index extrapolated forward (capped at a number of years).
# 6. **Plus like-for-like trend**: the same, but with the slope of the state's like-for-like index. This is where the central idea of the study meets forecasting.
# 7. **Plus own-monitor trend**: the same with the monitor's own slope.
# 8. **Level + season since last break**: only the months after the monitor's last detected level shift (notebook 2) are used for the level.
# 9. **Gradient boosting**: a small LightGBM model that learns from earlier origins how far the real value ends up from the level + season guess, from the features above plus horizon, month and noisiness.
#
# ## Hypotheses written before looking
# * **H11.** Seasonal naive is the worst of the nine on average (one noisy year is a poor anchor).
# * **H12.** Adding a trend beats "level + season" for SO2, NO2 and CO but not for O3.
# * **H13.** Using the like-for-like slope beats using the plain state slope on average over gases and tests.
# * **H14.** Using the part of the history after the last break beats the plain 3-year window.
# * **H15.** Gradient boosting beats the best simple rule by at least 3% (relative) on average.
# * **H16.** Error grows with horizon: months 19 to 24 are worse than months 1 to 6 for every gas.

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report
from data import OUT_DIR, POLS, site_month, dev_exam
from analysis import *
sns.set_palette("deep")
rep = Report(OUT_DIR)
t, _sealed = dev_exam(site_month()); del _sealed
assert t.month.max() < pd.Timestamp("2014-01-01")
FL = floors(t); PC = dict(zip(POLS, sns.color_palette("deep", 4)))
C = rep.res["change points: penalty multiplier c"]
FOLDS = [pd.Timestamp(x) for x in ("2007-12-01", "2009-12-01", "2011-12-01")]; HZ = 24
TG = {f: list(pd.date_range(f + pd.DateOffset(months=1), periods=HZ, freq="MS")) for f in FOLDS}
t0 = time.time()
S = {}
for f in FOLDS:
    months = pd.date_range(DEV_START, f, freq="MS"); sl = slopes_at(t, f, FL); S[f] = {"sl": sl}
    for pol in POLS:
        L = logwide(t[t.month <= f], pol, months, FL); sites = eligible(L, f); L = L[sites]
        tru = make_wide(t, pol, DEV_MONTHS).loc[TG[f]].reindex(columns=sites)
        S[f][pol] = dict(L=L, sites=sites, truth=tru, hl=hist_levels(t, pol, f))
print("setup", round(time.time() - t0, 1), "s")

# %% [markdown]
# ## 1. The three tests and who can be forecast
# **Why:** to show exactly what is tested and how many monitors take part. Monitors that cannot be forecast (too short a record, or gone quiet) are left out of the scoring and reported.

# %%
tab = pd.DataFrame({str(f.date()): {pol: len(S[f][pol]["sites"]) for pol in POLS} for f in FOLDS})
alls = {f: int(t[t.month <= f].site.nunique()) for f in FOLDS}
fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
for i, f in enumerate(FOLDS): ax[0].barh(i, HZ, left=0, color="#9ecae1"); ax[0].text(.5, i, f"history up to {f:%Y-%m}, forecast next {HZ} months to {TG[f][-1]:%Y-%m}", va="center", fontsize=8)
ax[0].set_yticks(range(3)); ax[0].set_yticklabels([f"test {i+1}" for i in range(3)]); ax[0].set_xlabel("months forecast"); ax[0].invert_yaxis()
ns = tab.loc["NO2"]; ax[1].bar(range(3), [alls[f] for f in FOLDS], color="#d4d4d4", label="monitors seen so far"); ax[1].bar(range(3), ns.values, color="#4c78a8", label="can be forecast"); ax[1].set_xticks(range(3)); ax[1].set_xticklabels([f"{f:%Y}" for f in FOLDS]); ax[1].legend(fontsize=8); ax[1].set_ylabel("monitors")
rep.fig(fig, "fold_design", f"Three tests with {ns.min()} to {ns.max()} forecastable monitors each (of {min(alls.values())} to {max(alls.values())} seen so far). Each forecasts the next {HZ} months from history up to its origin only.", "1. Setup")
rep.result("backtest: forecastable monitors per test", {str(f.date()): int(ns[str(f.date())]) for f in FOLDS})

# %% [markdown]
# ## 2. Tuning the trend recipe (development months only)
# **Why:** the trend forecasters have three settings: how many years the slope is fitted on (`K`: 3, 5 or 8), how many years it is allowed to run forward (`cap`: 1, 2 or 3; a cap keeps a steep fall from running to zero), and how many years the level is averaged over (`years`: 2, 3 or 5). We try every combination for both the plain and the like-for-like slope and score each on the three tests. Gains are shown against the no-trend "level + season".

# %%
def fold_err(f, pol, pred):
    d = S[f][pol]; return rel_mae(pred, d["truth"], d["hl"])
cache = {}
def grid_err(kind, years, K, cap):
    key = (kind, years, K, cap)
    if key not in cache:
        r = {}
        for pol in POLS:
            v = []
            for f in FOLDS:
                d = S[f][pol]; sl = None if kind is None else S[f]["sl"][K][kind][pol].reindex(d["sites"])
                v.append(fold_err(f, pol, forecast_core(d["L"], f, TG[f], years, sl, 0 if kind is None else cap)).mean())
            r[pol] = float(np.mean(v))
        cache[key] = r
    return cache[key]
Ks, caps, ys = [3, 5, 8], [1.0, 2.0, 3.0], [2, 3, 5]
base = {y: grid_err(None, y, 5, 0) for y in ys}
best = {}
for kind in ("raw", "adj"):
    sc = {(y, K, c): np.mean([grid_err(kind, y, K, c)[p] / base[3][p] for p in POLS]) for y in ys for K in Ks for c in caps}
    best[kind] = min(sc, key=sc.get); best[kind + "_all"] = sc
fig, ax = plt.subplots(2, 3, figsize=(12, 7.4), sharey=True); fig.subplots_adjust(hspace=.45)
for i, kind in enumerate(("raw", "adj")):
    for j, y in enumerate(ys):
        m = pd.DataFrame([[ (best[kind + "_all"][(y, K, c)] - 1) * 100 for c in caps] for K in Ks], index=Ks, columns=caps)
        sns.heatmap(m, annot=True, fmt=".1f", cmap="RdYlGn_r", center=0, ax=ax[i, j], cbar=False, vmin=-8, vmax=8); ax[i, j].set_title(f"{'plain' if kind=='raw' else 'like-for-like'} slope, level window {y} years", fontsize=9); ax[i, j].set_xlabel("cap (years)"); ax[i, j].set_ylabel("slope fitted on K years")
bk = best["adj"]; bp = best["raw"]
rep.fig(fig, "trend_tuning", f"Change in error against no trend (level window 3 years), in percent, averaged over four gases and three tests; green is better. Best like-for-like setting: level window {bk[0]}, K={bk[1]}, cap={bk[2]} ({(best['adj_all'][bk]-1)*100:+.1f}%). Best plain setting: level window {bp[0]}, K={bp[1]}, cap={bp[2]} ({(best['raw_all'][bp]-1)*100:+.1f}%).", "2. Tuning")
rep.result("tuned like-for-like (years, K, cap)", list(map(float, bk))); rep.result("tuned plain (years, K, cap)", list(map(float, bp)))
CFG = dict(years=int(bk[0]), K=int(bk[1]), cap=float(bk[2]))

# %%
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
for a, p in zip(ax, POLS):
    v = [base[y][p] for y in ys]; a.bar([str(y) for y in ys], v, color=PC[p]); a.set_title(p); a.set_xlabel("level window (years)"); a.set_ylim(min(v) * .9, max(v) * 1.05)
    for i, x in enumerate(v): a.text(i, x, f"{x:.1f}", ha="center", va="bottom", fontsize=8)
ax[0].set_ylabel("error, % of level (no trend)")
bw = {p: ys[int(np.argmin([base[y][p] for y in ys]))] for p in POLS}
rep.fig(fig, "level_window", "Without a trend, the best level window in years is " + ", ".join(f"{p} {bw[p]}" for p in POLS) + ". Longer windows average out noise but lag behind a falling level.", "2. Tuning")
for p in POLS: rep.result(f"best level window {p}", bw[p])

# %% [markdown]
# ## 3. All nine forecasters on the three tests
# **Why:** the main comparison. The tuned like-for-like settings are used for the trend variants; the plain trend uses its own best settings so neither side is handicapped.

# %%
t0 = time.time(); ER = {}; PRED = {}; ELIG = {}
cfg_plain = dict(years=int(bp[0]), K=int(bp[1]), cap=float(bp[2]))
for f in FOLDS:
    res, el, sl = rule_models(t, f, TG[f], FL, CFG, C * np.log(len(pd.date_range(DEV_START, f, freq="MS"))))
    res_p, _, _ = rule_models(t, f, TG[f], FL, cfg_plain, C * np.log(len(pd.date_range(DEV_START, f, freq="MS"))), with_break=False)
    for pol in POLS:
        res[pol]["plus plain state trend"] = res_p[pol]["plus plain state trend"]
        for m, pr in res[pol].items(): ER[(f, pol, m)] = fold_err(f, pol, pr)
        PRED[(f, pol)] = res[pol]
print("rules", round(time.time() - t0, 1), "s")

# %%
t0 = time.time()
for f in FOLDS:
    origins = list(pd.date_range("2003-12-01", f - pd.DateOffset(months=12), freq="12MS"))
    Fp, mdl, ntr = gbm_fit_predict(t, f, HZ, FL, origins, sl_cache={f: S[f]["sl"]})
    S[f]["gbm_imp"] = dict(zip(GB_FEATS, mdl.booster_.feature_importance("gain"))); S[f]["gbm_rows"] = ntr
    for pi, pol in enumerate(POLS):
        q = Fp[Fp.p == pol].pivot_table(index="target_month", columns="site", values="pred").reindex(index=TG[f], columns=S[f][pol]["sites"])
        PRED[(f, pol)]["gradient boosting"] = q; ER[(f, pol, "gradient boosting")] = fold_err(f, pol, q)
print("gbm", round(time.time() - t0, 1), "s")
MODELS = list(PRED[(FOLDS[0], "NO2")].keys())
M = pd.DataFrame({pol: {m: np.mean([ER[(f, pol, m)].mean() for f in FOLDS]) for m in MODELS} for pol in POLS})
M["mean of gases"] = M.mean(axis=1)

# %%
fig, ax = plt.subplots(1, 4, figsize=(15, 4.2), sharex=False)
order = M["mean of gases"].sort_values().index
for a, p in zip(ax, POLS):
    v = M.loc[order, p]; a.barh(range(len(v)), v.values[::-1], color=[PC[p] if m != "seasonal naive" else "#bbbbbb" for m in order[::-1]]); a.set_yticks(range(len(v))); a.set_yticklabels(order[::-1] if p == POLS[0] else [""] * len(v), fontsize=7.5); a.set_title(p); a.set_xlabel("error, % of level")
rep.fig(fig, "all_models", f"Mean error over three tests, % of level. Best on average over the four gases: {order[0]} ({M.loc[order[0],'mean of gases']:.1f}); worst: {order[-1]} ({M.loc[order[-1],'mean of gases']:.1f}); seasonal naive {M.loc['seasonal naive','mean of gases']:.1f}.", "3. Forecasters")
rep.result("backtest: mean error by model", {m: round(float(M.loc[m, 'mean of gases']), 2) for m in M.index})
for p in POLS: rep.result(f"backtest: best model {p}", M[p].idxmin())

# %% [markdown]
# ## 4. Error by horizon
# **Why:** H16. A forecast one month out and 24 months out are different jobs.

# %%
def hz_curve(m, pol):
    out = []
    for f in FOLDS:
        d = S[f][pol]; p = np.exp(PRED[(f, pol)][m].reindex(columns=d["sites"])); e = ((p - d["truth"]).abs() / d["hl"].reindex(d["sites"]) * 100).mean(axis=1)
        out.append(e.values)
    return np.nanmean(out, axis=0)
show = ["seasonal naive", "level + season", "plus like-for-like trend", "gradient boosting"]
fig, ax = plt.subplots(1, 4, figsize=(15, 3.5), sharex=True)
HC = {}
for a, p in zip(ax, POLS):
    for m in show: c = hz_curve(m, p); HC[(m, p)] = c; a.plot(range(1, HZ + 1), c, label=m, lw=1.6)
    a.set_title(p); a.set_xlabel("months ahead")
ax[0].set_ylabel("error, % of level"); ax[0].legend(fontsize=7)
grow = {p: float(np.mean([HC[(m, p)][18:].mean() / HC[(m, p)][:6].mean() for m in show])) for p in POLS}
rep.fig(fig, "error_by_horizon", "Error in months 19 to 24 divided by error in months 1 to 6 (average of four methods): " + ", ".join(f"{p} {grow[p]:.2f}" for p in POLS) + ". A ratio near 1 means the horizon barely matters.", "3. Forecasters")
for p in POLS: rep.result(f"backtest: late over early error ratio {p}", grow[p])

# %% [markdown]
# ## 5. Plain slope against like-for-like slope, monitor by monitor
# **Why:** H13 and the central idea. If monitor churn hurts trend estimates, the like-for-like slope should win on average. Each point below is one monitor in one test; positive means the like-for-like forecast was closer.

# %%
dif = pd.concat([ (ER[(f, p, "plus plain state trend")] - ER[(f, p, "plus like-for-like trend")]).rename("d").to_frame().assign(pol=p, fold=f) for f in FOLDS for p in POLS]).dropna()
fig, ax = plt.subplots(1, 4, figsize=(14, 3.3))
for a, p in zip(ax, POLS):
    v = dif[dif.pol == p].d; a.hist(v.clip(-20, 20), bins=30, color=PC[p]); a.axvline(0, color="k"); a.axvline(v.mean(), color="crimson", ls="--"); a.set_title(f"{p}: mean {v.mean():+.2f}, wins {(v>0).mean()*100:.0f}%"); a.set_xlabel("plain error minus like-for-like error (points)")
ax[0].set_ylabel("monitor-tests")
wins = {p: float((dif[dif.pol == p].d > 0).mean()) for p in POLS}; mdif = {p: float(dif[dif.pol == p].d.mean()) for p in POLS}
rep.fig(fig, "plain_vs_like_for_like", "The like-for-like slope gives the closer forecast for this share of monitor-tests: " + ", ".join(f"{p} {wins[p]*100:.0f}%" for p in POLS) + "; mean difference in points: " + ", ".join(f"{p} {mdif[p]:+.2f}" for p in POLS) + ".", "4. The central idea")
for p in POLS: rep.result(f"backtest: like-for-like win share {p}", wins[p]); rep.result(f"backtest: like-for-like mean gain {p} (points)", mdif[p])

# %% [markdown]
# ## 6. Does it matter when the churn is big?
# **Why:** the like-for-like slope should help most where the plain slope is most distorted. For each state-gas in each test we measure how much the two slopes disagree (in log units per year) and see whether the forecast gain grows with the disagreement.

# %%
gp = []
for f in FOLDS:
    for p in POLS:
        d = S[f][p]; K = CFG["K"]; sr = S[f]["sl"][K]["raw"][p].reindex(d["sites"]); sa = S[f]["sl"][K]["adj"][p].reindex(d["sites"])
        x = (sr - sa).abs(); y = ER[(f, p, "plus plain state trend")] - ER[(f, p, "plus like-for-like trend")]
        gp.append(pd.DataFrame({"gap": x, "gain": y, "pol": p}).dropna())
gp = pd.concat(gp); gp["bin"] = pd.qcut(gp.gap, 5, duplicates="drop")
g = gp.groupby("bin").gain.agg(["mean", "count"])
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.bar(range(len(g)), g["mean"], color="#4c78a8"); ax.axhline(0, color="k"); ax.set_xticks(range(len(g))); ax.set_xticklabels([f"{b.left:.3f} to {b.right:.3f}" for b in g.index], rotation=20, fontsize=8); ax.set_xlabel("slope disagreement (log units per year), five equal groups"); ax.set_ylabel("mean gain of like-for-like (points)")
rho = float(gp[["gap", "gain"]].corr(method="spearman").iloc[0, 1])
rep.fig(fig, "gain_vs_disagreement", f"Mean forecast gain of like-for-like over plain, by how far the two slopes disagree: {g['mean'].iloc[0]:+.2f} points in the lowest fifth and {g['mean'].iloc[-1]:+.2f} in the highest fifth (rank correlation {rho:+.2f}).", "4. The central idea")
rep.result("gain vs disagreement rank correlation", rho)

# %% [markdown]
# ## 7. Level since the last break
# **Why:** H14. If a monitor's level jumped two years ago, averaging three years of history mixes two different levels.

# %%
bd = pd.concat([(ER[(f, p, "level + season")] - ER[(f, p, "level + season since last break")]).rename("d").to_frame().assign(pol=p) for f in FOLDS for p in POLS]).dropna()
nz = bd[bd.d.abs() > 1e-9]
fig, ax = plt.subplots(figsize=(7, 3.8))
sns.boxplot(data=nz, x="pol", y="d", order=POLS, palette=PC, ax=ax, showfliers=False); ax.axhline(0, color="k"); ax.set_ylabel("level+season error minus since-break error (points)"); ax.set_xlabel("")
same = [p for p in POLS if not (nz.pol == p).any()]
for p in same: ax.text(POLS.index(p), 0, "no monitor\nhad a break\nto cut at", ha="center", va="bottom", fontsize=8)
chg_share = float((bd.d.abs() > 1e-9).mean()); mb = float(bd.d.mean())
rep.fig(fig, "since_break_gain", f"The since-break forecast differs from the plain 3-year level for {chg_share*100:.0f}% of monitor-tests (the rest had no break to cut at). Mean gain over all monitor-tests {mb:+.2f} points; among the monitors it changed {nz.d.mean():+.2f}." + (f" {', '.join(same)} had no monitor with a break to cut at, so there is no box." if same else ""), "3. Forecasters")
rep.result("backtest: since-break share changed", chg_share); rep.result("backtest: since-break mean gain (points)", mb)

# %% [markdown]
# ## 8. What the boosted model uses
# **Why:** it is the only model we cannot read at a glance. Importance here means how much each feature reduced the training error, summed over trees (average over the three tests, as a share).

# %%
imp = pd.DataFrame({f: S[f]["gbm_imp"] for f in FOLDS}).mean(axis=1); imp = (imp / imp.sum()).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8)); ax.barh(imp.index, imp.values * 100, color="#4c78a8"); ax.set_xlabel("share of total gain (%)")
rep.fig(fig, "gbm_importance", f"The boosted model leans most on {imp.index[-1]} ({imp.iloc[-1]*100:.0f}%), then {imp.index[-2]} ({imp.iloc[-2]*100:.0f}%) and {imp.index[-3]} ({imp.iloc[-3]*100:.0f}%). The three slope features together carry {imp[['s_raw','s_adj','s_own']].sum()*100:.0f}%.", "5. Reading the model")
rep.result("gbm importance", {k: float(v) for k, v in imp.items()}); rep.result("gbm training rows (last test)", int(S[FOLDS[-1]]["gbm_rows"]))

# %% [markdown]
# ## 9. Stability across the three tests
# **Why:** a method that wins in one test and loses in another is not one to trust.

# %%
fig, ax = plt.subplots(1, 4, figsize=(15, 3.6), sharex=True)
for a, p in zip(ax, POLS):
    for m in ["seasonal naive", "climatology, last 3 years", "level + season", "plus like-for-like trend", "gradient boosting"]:
        a.plot([f.year for f in FOLDS], [ER[(f, p, m)].mean() for f in FOLDS], marker="o", label=m)
    a.set_title(p); a.set_xticks([f.year for f in FOLDS]); a.set_xlabel("origin year")
ax[0].set_ylabel("error, % of level"); ax[0].legend(fontsize=6.5)
rk = pd.DataFrame({(f, p): pd.Series({m: ER[(f, p, m)].mean() for m in MODELS}).rank() for f in FOLDS for p in POLS}).T
rep.fig(fig, "fold_stability", f"Average rank of each method across the 12 gas-test cells (1 is best): " + ", ".join(f"{m} {rk[m].mean():.1f}" for m in rk.mean().sort_values().index[:4]) + f". The method that is best most often is {rk.idxmin(axis=1).value_counts().index[0]} ({rk.idxmin(axis=1).value_counts().iloc[0]} of 12 cells).", "3. Forecasters")
rep.result("backtest: best-in-cell counts", {k: int(v) for k, v in rk.idxmin(axis=1).value_counts().items()})

# %% [markdown]
# ## 10. An "I do not know" option
# **Why:** some monitors are simply noisy. If we can tell in advance which ones, a forecaster can refuse them and be right more often on the rest. The rule is chosen on development months only: noisiness (average absolute wobble of the monitor's last 36 months of logs around its own average); refuse the noisiest fraction.

# %%
fin_name = M["mean of gases"].idxmin()
rows = []
for f in FOLDS:
    for p in POLS:
        d = S[f][p]; vol = d["L"].iloc[-36:].sub(d["L"].iloc[-36:].mean()).abs().mean()
        e = ER[(f, p, fin_name)]; rows.append(pd.DataFrame({"vol": vol.reindex(e.index), "err": e, "pol": p, "fold": f}))
V = pd.concat(rows).dropna()
V["vrank"] = V.groupby("pol").vol.rank(pct=True)
cov = np.linspace(.3, 1, 15)
fig, ax = plt.subplots(figsize=(7, 3.8))
RC = {}
for p in POLS:
    q = V[V.pol == p].sort_values("vol"); RC[p] = [q.err.iloc[:max(int(len(q) * c), 1)].mean() for c in cov]; ax.plot(cov * 100, RC[p], marker="o", ms=3, color=PC[p], label=p)
ax.set_xlabel("share of monitors we agree to forecast (%)"); ax.set_ylabel("error, % of level"); ax.legend(ncol=4)
red = {p: 1 - RC[p][list(cov).index(min(cov, key=lambda c: abs(c - .8)))] / RC[p][-1] for p in POLS}
rep.fig(fig, "abstain_curve", f"Error of the best forecaster ({fin_name}) when it forecasts only the calmest monitors. Keeping the calmest 80% cuts the error by " + ", ".join(f"{p} {red[p]*100:.0f}%" for p in POLS) + " against forecasting everyone.", "6. Saying 'I do not know'")
thr = {p: float(V[V.pol == p].vol.quantile(.8)) for p in POLS}
for p in POLS: rep.result(f"abstain: error cut at 80% coverage {p}", float(red[p]))

# %% [markdown]
# ## 11. Choosing what goes to the exam
# **Why:** the exam is opened once. We lock in the rule now: for each gas, the forecaster with the lowest average development error, plus the model best on average over the four gases. The tuned settings and the noisiness cut-offs are saved in `reports/finalists.json`.

# %%
best_per = {p: M[p].idxmin() for p in POLS}; overall = M["mean of gases"].idxmin()
H = [("H11 seasonal naive is worst", f"worst is {order[-1]}; naive rank {list(order).index('seasonal naive')+1} of {len(order)}", order[-1] == "seasonal naive"),
     ("H12 trend helps SO2, NO2, CO but not O3", ", ".join(f"{p} {(M.loc['plus like-for-like trend',p]/M.loc['level + season',p]-1)*100:+.1f}%" for p in POLS), all(M.loc["plus like-for-like trend", p] < M.loc["level + season", p] for p in ["SO2", "NO2", "CO"]) and M.loc["plus like-for-like trend", "O3"] >= M.loc["level + season", "O3"]),
     ("H13 like-for-like slope beats plain slope", f"mean gain {np.mean(list(mdif.values())):+.2f} points, mean error {M.loc['plus like-for-like trend','mean of gases']:.2f} against {M.loc['plus plain state trend','mean of gases']:.2f}", M.loc["plus like-for-like trend", "mean of gases"] < M.loc["plus plain state trend", "mean of gases"]),
     ("H14 since-break level beats 3-year window", f"mean error {M.loc['level + season since last break','mean of gases']:.2f} against {M.loc['level + season','mean of gases']:.2f}", M.loc["level + season since last break", "mean of gases"] < M.loc["level + season", "mean of gases"]),
     ("H15 boosting beats best simple rule by 3%", f"boosting {M.loc['gradient boosting','mean of gases']:.2f} against best rule {M.drop('gradient boosting')['mean of gases'].min():.2f}", M.loc["gradient boosting", "mean of gases"] < .97 * M.drop("gradient boosting")["mean of gases"].min()),
     ("H16 error grows with horizon for every gas", ", ".join(f"{p} {grow[p]:.2f}" for p in POLS), all(grow[p] > 1 for p in POLS))]
for h in H: rep.result("verdict: " + h[0], {"evidence": h[1], "held": bool(h[2])})
json.dump({"cfg": CFG, "cfg_plain": cfg_plain, "penalty_c": C, "best_per_gas": best_per, "overall_best": overall, "dev_error": {m: {p: float(M.loc[m, p]) for p in POLS} for m in M.index}, "abstain_vol_cut": thr, "folds": [str(f.date()) for f in FOLDS]}, open(PROJ / "reports" / "finalists.json", "w"), indent=1)
fig = verdict_fig(H)
rep.fig(fig, "verdicts_forecast", f"{sum(h[2] for h in H)} of {len(H)} hypotheses held: " + ", ".join(f"{h[0].split()[0]} {'held' if h[2] else 'failed'}" for h in H) + f". Locked for the exam: {overall} overall, and per gas " + ", ".join(f"{p} {best_per[p]}" for p in POLS) + ".", "7. Verdicts")
