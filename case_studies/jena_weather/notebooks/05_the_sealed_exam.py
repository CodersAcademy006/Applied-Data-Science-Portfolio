# %% [markdown]
# # Jena weather, part 5: the sealed year
#
# Everything so far used years up to 24 May 2023. This notebook opens the last 12 months (25 May 2023 to 24 May 2024, 8,775 hours) **once**, with settings frozen in notebook 03 (120 trees, 15 leaves, 20,000 training hours, 5% bar for the predictability horizon). Every model is trained on all hours older than the exam minus 7 days and then scored on the exam year. Nothing is retuned.
#
# **Words used here**
# * **Bootstrap range**: I resample whole days with replacement 1,000 times and recompute the number each time; the middle 95% of those numbers is the range. Whole days are resampled because the 24 hours of a day are not independent of each other.
# * **Gain over the damped rule**: 1 minus (average miss of the model / average miss of the damped rule), as in notebooks 02 and 03.
#
# ## Guesses, written before opening the exam
# * **X1** The exam gain over the damped rule for temperature at 24 hours is within 3 percentage points of its development value (the average of folds A, B and C).
# * **X2** Across the 54 cells the median of (exam gain minus development gain) is within plus or minus 1 percentage point.
# * **X3** The whole-year predictability horizon (5% bar) on the exam equals the development value for at least 4 of the 6 variables.
# * **X4** At 24 hours the 95% range of the gain over the damped rule stays above zero for temperature, pressure, humidity and specific humidity.
# * **X5** At 168 hours no variable has a gain over the damped rule whose 95% range sits entirely above 2%.
# * **X6** The worst temperature days at 24 hours (largest average miss) fall in the cold season (November to February).

# %%
import sys, pathlib, warnings, json, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from reportkit import Report, stage
import jw
from notes import verdict
sns.set_palette("deep")
plt.rcParams["figure.constrained_layout.use"] = True          # keeps titles and axis labels of neighbouring panels apart
rep = Report(jw.OUT_DIR)
H = jw.load(); B = jw.base_features(H)
LAB = {"T": "temperature (C)", "p": "pressure (mbar)", "rh": "humidity (%)", "sh": "specific humidity (g/kg)", "wv": "wind speed (m/s)", "SWDR": "sunlight (W/m2)"}
HZ = jw.HORIZONS; RULES = ["persistence", "climatology", "damped"]
END = H.index[-1] + pd.Timedelta(hours=1)
S = jw.Setup(H, B, jw.SEALED_START, END)
DEV = pd.read_parquet(jw.DATA / "atlas_dev.parquet")
print("exam origins:", int(S.test_ok.sum()), "from", H.index[S.test_ok][0], "to", H.index[S.test_ok][-1], "; training origins end", S.fit_end)

# %%
EX = {}
with stage("exam fits", 200):
    t0 = time.time()
    for v in jw.VARS:
        for h in HZ: EX[(v, h)] = jw.run_cell(S, v, h, kinds=("ridge", "lgbm"), n_train=12000 if jw.SMOKE else 20000)
print(round(time.time() - t0), "s")
pd.concat({k: d.drop(columns="season") for k, d in EX.items()}, names=["var", "h"]).reset_index().to_parquet(jw.DATA / "exam_preds.parquet")
n_ex = len(EX[("T", 24)]); rep.result("exam hours scored (T, 24 h)", int(n_ex))
rep.result("exam first origin", str(EX[("T", 24)].index[0])); rep.result("exam last origin", str(EX[("T", 24)].index[-1]))

# %%
nd = (END - jw.SEALED_START).days + 1; BREP = 1000 if not jw.SMOKE else 200
rng = np.random.default_rng(0); IX = rng.integers(0, nd, (BREP, nd))
def daysum(df, col, mask=None):
    d = (df.index.normalize() - jw.SEALED_START.normalize()).days.values; e = np.abs(df["y"] - df[col]).values
    if mask is not None: d, e = d[mask], e[mask]
    return np.bincount(d, e, nd)
def boot(df, model, ref, mask=None):
    a, b = daysum(df, model, mask), daysum(df, ref, mask); return 1 - a[IX].sum(1) / b[IX].sum(1), 1 - a.sum() / b.sum()
GB, GP = {}, {}                                      # replicates and point values: gain over damped, over persistence (all-year view)
for (v, h), df in EX.items():
    GB[(v, h)] = boot(df, "lgbm", "damped"); GP[(v, h)] = boot(df, "lgbm", "persistence")
pt = pd.DataFrame({v: {h: GB[(v, h)][1] for h in HZ} for v in jw.VARS}).T
lo = pd.DataFrame({v: {h: np.percentile(GB[(v, h)][0], 2.5) for h in HZ} for v in jw.VARS}).T
hi = pd.DataFrame({v: {h: np.percentile(GB[(v, h)][0], 97.5) for h in HZ} for v in jw.VARS}).T
for v in jw.VARS:
    rep.result(f"EXAM gain over damped, {v} at 24 h (%)", round(100 * float(pt.loc[v, 24]), 2)); rep.result(f"EXAM gain 95% low, {v} at 24 h (%)", round(100 * float(lo.loc[v, 24]), 2)); rep.result(f"EXAM gain 95% high, {v} at 24 h (%)", round(100 * float(hi.loc[v, 24]), 2))

# %% [markdown]
# ## 1. The exam atlas

# %%
fig, axs = plt.subplots(1, 2, figsize=(14, 3.8), sharey=True)
sns.heatmap(pt * 100, annot=(pt * 100).round().astype(int), fmt="d", cmap="YlGnBu", vmin=0, ax=axs[0], cbar=False); axs[0].set_title("Exam: gain over the damped rule (%)"); axs[0].set_xlabel("hours ahead")
sns.heatmap(lo * 100, annot=(lo * 100).round().astype(int), fmt="d", cmap="YlGnBu", vmin=0, ax=axs[1], cbar=False); axs[1].set_title("Lower end of the 95% range (%)"); axs[1].set_xlabel("hours ahead")
nz = int((lo.values > 0).sum())
rep.fig(fig, "exam_atlas", f"On the sealed year the trees beat the damped rule with a 95% range above zero in {nz} of 54 cells. Whole-year gains at 24 hours: " + ", ".join(f"{v} {100*pt.loc[v,24]:.1f}% ({100*lo.loc[v,24]:.1f} to {100*hi.loc[v,24]:.1f})" for v in jw.VARS) + ".", "1. The exam atlas")
rep.result("exam cells with range above zero (of 54)", nz)

# %%
D0 = DEV[DEV.season == "all"]; dev = jw.skill_table(D0, "lgbm", "damped", by=("var", "h")).unstack("h").loc[jw.VARS]
x, y = dev.values.ravel() * 100, pt.values.ravel() * 100
fig, ax = plt.subplots(figsize=(5.6, 5)); cols = np.repeat(np.arange(6), len(HZ)); ax.scatter(x, y, color=plt.get_cmap("tab10")(cols), s=26); lim = [min(x.min(), y.min()) - 1, max(x.max(), y.max()) + 1]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("development gain (%, mean of folds A to C)"); ax.set_ylabel("exam gain (%)"); ax.set_title("Did the development numbers carry over?")
from matplotlib.lines import Line2D
ax.legend([Line2D([0], [0], marker="o", color="w", markerfacecolor=plt.get_cmap("tab10")(i), ms=6) for i in range(6)], jw.VARS, fontsize=7, loc="upper left")
diff = (pt.values - dev.values) * 100; med = float(np.median(diff)); r = float(np.corrcoef(x, y)[0, 1])
rep.fig(fig, "dev_vs_exam", f"Across the 54 cells the correlation between development and exam gain is {r:.2f}; the median change is {med:+.2f} points, and the largest drop is {diff.min():.1f} points ({jw.VARS[np.unravel_index(diff.argmin(), diff.shape)[0]]} at {HZ[np.unravel_index(diff.argmin(), diff.shape)[1]]} hours) while the largest rise is {diff.max():+.1f} points.", "1. The exam atlas")
rep.result("dev vs exam correlation of gains", round(r, 3)); rep.result("median exam minus dev gain (points)", round(med, 3))

# %%
SE = {s: pd.DataFrame({v: {h: 1 - np.mean(np.abs(EX[(v, h)].loc[EX[(v, h)].season == s, "y"] - EX[(v, h)].loc[EX[(v, h)].season == s, "lgbm"])) / np.mean(np.abs(EX[(v, h)].loc[EX[(v, h)].season == s, "y"] - EX[(v, h)].loc[EX[(v, h)].season == s, "damped"])) for h in HZ} for v in jw.VARS}).T for s in jw.SEASONS}
fig, axs = plt.subplots(2, 3, figsize=(13.5, 5.8))
for ax, v in zip(axs.ravel(), jw.VARS):
    m = pd.DataFrame({s: SE[s].loc[v] for s in jw.SEASONS}).T; sns.heatmap(m * 100, annot=(m * 100).round().astype(int), fmt="d", cmap="YlGnBu", vmin=0, vmax=40, ax=ax, cbar=False); ax.set_title(LAB[v] + ", % gain", fontsize=9); ax.set_xlabel("hours ahead")
rep.fig(fig, "exam_atlas_by_season", f"The exam year by season. Temperature at 24 hours gains " + ", ".join(f"{100*SE[s].loc['T',24]:.0f}% in {s}" for s in jw.SEASONS) + "; sunlight at 6 hours " + ", ".join(f"{100*SE[s].loc['SWDR',6]:.0f}% in {s}" for s in jw.SEASONS) + ". Each season holds about 2,200 origin hours, so a single season has wider ranges than the whole year.", "1. The exam atlas")

# %% [markdown]
# ## 2. The predictability horizon on the exam

# %%
def ph_rep(v, g):
    out = np.zeros(BREP, int)
    for h in HZ: out = np.where(g[(v, h)][0] >= .05, h, out)
    return out
PHR = {v: ph_rep(v, GB) for v in jw.VARS}
ph_pt = {v: jw.predictability_horizon({h: GB[(v, h)][1] for h in HZ}, .05) for v in jw.VARS}
ph_dev = {v: jw.predictability_horizon(dev.loc[v].to_dict(), .05) for v in jw.VARS}
pos = {0: 0, **{h: i + 1 for i, h in enumerate(HZ)}}; ticks = [0] + HZ
lo_h = {v: int(np.percentile(PHR[v], 2.5, method="lower")) for v in jw.VARS}; hi_h = {v: int(np.percentile(PHR[v], 97.5, method="higher")) for v in jw.VARS}
fig, ax = plt.subplots(figsize=(8, 4)); xs = np.arange(6)
for i, v in enumerate(jw.VARS): ax.vlines(i, pos[lo_h[v]], pos[hi_h[v]], color="#4c78a8", lw=7, alpha=.35)
ax.scatter(xs, [pos[ph_pt[v]] for v in jw.VARS], color="#4c78a8", zorder=3, s=45, label="exam"); ax.scatter(xs, [pos[ph_dev[v]] for v in jw.VARS], color="#e45756", marker="D", zorder=3, s=30, label="development")
ax.set_yticks([pos[t] for t in ticks]); ax.set_yticklabels(["never"] + HZ); ax.set_xticks(xs); ax.set_xticklabels(jw.VARS); ax.set_ylabel("predictability horizon (hours)"); ax.legend(); ax.set_title("Predictability horizon at the 5% level, with 95% range")
same = sum(ph_pt[v] == ph_dev[v] for v in jw.VARS)
rep.fig(fig, "exam_horizon_ranges", "Exam horizon (95% range, hours): " + "; ".join(f"{v} {ph_pt[v]} ({lo_h[v]} to {hi_h[v]})" for v in jw.VARS) + f". It matches the development value for {same} of 6 variables.", "2. Horizon")
for v in jw.VARS: rep.result(f"EXAM predictability horizon {v} (hours)", int(ph_pt[v]))

# %%
fig, axs = plt.subplots(2, 3, figsize=(13, 5.8))
for ax, v in zip(axs.ravel(), jw.VARS):
    for (G, col, lab) in [(GP, "#9d9d9d", "against persistence"), (GB, "#4c78a8", "against damped rule")]:
        l = [np.percentile(G[(v, h)][0], 2.5) for h in HZ]; u = [np.percentile(G[(v, h)][0], 97.5) for h in HZ]; ax.fill_between(HZ, l, u, color=col, alpha=.25); ax.plot(HZ, [G[(v, h)][1] for h in HZ], color=col, marker="o", ms=3, label=lab)
    ax.axhline(0, color="k", lw=.8); ax.axhline(.05, color="grey", ls="--", lw=1); ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ, fontsize=7); ax.set_title(LAB[v], fontsize=10)
axs[0, 0].legend(fontsize=8)
gap24 = {v: 100 * (GP[(v, 24)][1] - GB[(v, 24)][1]) for v in jw.VARS}
rep.fig(fig, "exam_two_rivals", f"The same trees scored against two rivals on the exam year (bands are 95% ranges). At 24 hours the two numbers differ by " + ", ".join(f"{v} {gap24[v]:.0f} points" for v in jw.VARS) + ". The dashed line is the 5% bar.", "2. Horizon")
rep.result("EXAM two-rival gap, T at 24 h (points)", round(float(gap24["T"]), 2))

# %% [markdown]
# ## 3. Real units, months and bad days

# %%
fig, axs = plt.subplots(2, 3, figsize=(13, 5.8))
for ax, v in zip(axs.ravel(), jw.VARS):
    for c, col in zip(["persistence", "climatology", "damped", "ridge", "lgbm"], ["#9d9d9d", "#f58518", "#4c78a8", "#e45756", "#54a24b"]): ax.plot(HZ, [np.mean(np.abs(EX[(v, h)]["y"] - EX[(v, h)][c])) for h in HZ], marker="o", ms=3, color=col, label=c)
    ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ, fontsize=7); ax.set_title(LAB[v], fontsize=10); ax.set_xlabel("hours ahead")
axs[0, 0].legend(fontsize=7); axs[0, 0].set_ylabel("average miss")
e = {c: np.mean(np.abs(EX[("T", 24)]["y"] - EX[("T", 24)][c])) for c in ["persistence", "damped", "lgbm"]}
rep.fig(fig, "exam_mae_by_horizon", f"Exam year, temperature 24 hours ahead: persistence misses by {e['persistence']:.2f} C, the damped rule {e['damped']:.2f} C and the trees {e['lgbm']:.2f} C. Compare with the development numbers in notebook 03 (same plot, other years).", "3. Months and bad days")
rep.result("EXAM T 24 h MAE persistence (C)", round(float(e["persistence"]), 3)); rep.result("EXAM T 24 h MAE damped (C)", round(float(e["damped"]), 3)); rep.result("EXAM T 24 h MAE trees (C)", round(float(e["lgbm"]), 3))

# %%
d = EX[("T", 24)]; mon = d.assign(p=np.abs(d.y - d.persistence), q=np.abs(d.y - d.damped), t=np.abs(d.y - d.lgbm)).groupby(d.index.to_period("M"))[["p", "q", "t"]].mean()
fig, ax = plt.subplots(figsize=(10, 3.8)); xs = np.arange(len(mon)); ax.bar(xs - .27, mon.p, .27, label="persistence", color="#9d9d9d"); ax.bar(xs, mon.q, .27, label="damped rule", color="#4c78a8"); ax.bar(xs + .27, mon.t, .27, label="trees", color="#54a24b")
ax.set_xticks(xs); ax.set_xticklabels([str(i) for i in mon.index], rotation=45, fontsize=8); ax.set_ylabel("average miss at 24 h (C)"); ax.legend(); ax.set_title("Temperature miss by month of the exam year")
better = int((mon.t < mon.q).sum())
rep.fig(fig, "exam_monthly_miss", f"The trees beat the damped rule in {better} of {len(mon)} months. The month with the biggest trees' miss is {mon.t.idxmax()} ({mon.t.max():.2f} C) and the smallest {mon.t.idxmin()} ({mon.t.min():.2f} C).", "3. Months and bad days")

# %%
dd = (d.y - d.lgbm).abs().groupby(d.index.normalize()).mean(); top = dd.sort_values(ascending=False).head(8)
fig, ax = plt.subplots(figsize=(10, 3.6)); ax.bar(dd.index, dd.values, width=1, color="#9ecae1"); ax.bar(top.index, top.values, width=1.6, color="#e45756")
ax.set_ylabel("day's average miss at 24 h (C)"); ax.set_title("Worst days for the 24-hour temperature forecast (red)")
cold = int(sum(i.month in (11, 12, 1, 2) for i in top.index))
rep.fig(fig, "exam_worst_days", f"The 8 worst days have an average miss of {top.min():.1f} to {top.max():.1f} C (typical day {dd.median():.1f} C); the worst is {top.index[0]:%d %b %Y}. {cold} of the 8 fall in November to February.", "3. Months and bad days")
rep.result("EXAM worst day T 24 h miss (C)", round(float(top.iloc[0]), 2))

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4.2)); axs[0].hexbin(d.lgbm, d.y, gridsize=45, cmap="Blues", mincnt=1, bins="log"); lim = [d[["y", "lgbm"]].min().min(), d[["y", "lgbm"]].max().max()]; axs[0].plot(lim, lim, "r--", lw=1); axs[0].set_xlabel("forecast (C)"); axs[0].set_ylabel("what happened (C)"); axs[0].set_title("Temperature 24 h ahead, exam year")
res = d.y - d.lgbm
for s in jw.SEASONS: axs[1].hist(res[d.season == s], bins=np.arange(-12, 12.5, .5), histtype="step", density=True, label=s)
axs[1].set_xlabel("miss (truth minus forecast, C)"); axs[1].legend(fontsize=8); axs[1].set_title("Miss by season")
slope = float(np.polyfit(d.lgbm, d.y, 1)[0]); bias = res.groupby(d.season).mean()
rep.fig(fig, "exam_calibration_residuals", f"A line through truth against forecast has slope {slope:.2f} (1 would be perfect calibration). Average miss with sign by season: " + ", ".join(f"{s} {bias[s]:+.2f} C" for s in jw.SEASONS) + f". Positive means the truth was warmer than the forecast. The 5th to 95th percentile of the miss is {res.quantile(.05):.1f} to {res.quantile(.95):.1f} C.", "3. Months and bad days")
rep.result("EXAM T 24 h calibration slope", round(slope, 3))

# %% [markdown]
# ## 4. Added after the first exam run: does a stale calendar average inflate the gain?
# **Disclosure.** My first run of this notebook used a calendar average fitted on all training years with no refresh. The exam year came out +1.9 C warmer than that average (figure in notebook 06), which made me suspect that part of the trees' gain was just them correcting a stale rule. I then added the refresh (shift the calendar average by the last training year's average anomaly) to every rule, in all notebooks, and reran everything. The refresh has one setting (365 days) and I tried no other. So the exam was opened twice, and the second time the reference rule had been changed because of what the first run showed. The written guess below was added at that point and is not a pre-registered one.
# * **X7** Against the stale rule the temperature gain at 72 hours on the exam is at least 2 points larger than against the refreshed rule.

# %%
S0 = jw.Setup(H, B, jw.SEALED_START, END, refresh=False)
stale = {(v, h): jw.skill(jw.run_cell(S0, v, h, kinds=("lgbm",), n_train=12000 if jw.SMOKE else 20000), "lgbm", "damped") for v in jw.VARS for h in HZ}
ST = pd.DataFrame({v: {h: stale[(v, h)] for h in HZ} for v in jw.VARS}).T
fig, axs = plt.subplots(2, 3, figsize=(13, 5.6))
for ax, v in zip(axs.ravel(), jw.VARS):
    ax.plot(HZ, ST.loc[v] * 100, marker="o", ms=3, color="#e45756", label="against the stale rule"); ax.plot(HZ, pt.loc[v] * 100, marker="o", ms=3, color="#4c78a8", label="against the refreshed rule"); ax.axhline(0, color="k", lw=.8)
    ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ, fontsize=7); ax.set_title(LAB[v], fontsize=10)
axs[0, 0].legend(fontsize=8); axs[0, 0].set_ylabel("exam gain (%)")
inf = (ST - pt) * 100
rep.fig(fig, "stale_vs_refreshed", f"Measured against a stale calendar average the trees look better: the exam gain is higher by up to {inf.stack().max():.1f} points ({inf.stack().idxmax()[0]} at {inf.stack().idxmax()[1]} hours). For temperature at 72 hours it is {100*ST.loc['T',72]:.1f}% against {100*pt.loc['T',72]:.1f}% once the rule is refreshed.", "4. Stale rule")
rep.result("EXAM stale-rule inflation, T at 72 h (points)", round(float(inf.loc["T", 72]), 2)); rep.result("EXAM stale-rule inflation, max (points)", round(float(inf.stack().max()), 2))

# %% [markdown]
# ## 5. Verdicts

# %%
x1 = abs(100 * (pt.loc["T", 24] - dev.loc["T", 24])); verdict("X1", x1 <= 3, f"exam gain for temperature at 24 h is {100*pt.loc['T',24]:.1f}% and the development value is {100*dev.loc['T',24]:.1f}% (difference {x1:.1f} points, needed 3 or less).")
verdict("X2", abs(med) <= 1, f"median of exam minus development gain over 54 cells is {med:+.2f} points (needed within 1).")
verdict("X3", same >= 4, f"horizons match for {same} of 6 variables (exam " + ", ".join(f"{v} {ph_pt[v]}" for v in jw.VARS) + "; development " + ", ".join(f"{v} {ph_dev[v]}" for v in jw.VARS) + ").")
x4 = {v: float(lo.loc[v, 24]) > 0 for v in ["T", "p", "rh", "sh"]}; verdict("X4", all(x4.values()), "lower ends at 24 h: " + ", ".join(f"{v} {100*lo.loc[v,24]:.1f}%" for v in x4) + ".")
x5 = {v: float(lo.loc[v, 168]) > .02 for v in jw.VARS}; verdict("X5", not any(x5.values()), "lower ends at 168 h: " + ", ".join(f"{v} {100*lo.loc[v,168]:.1f}%" for v in jw.VARS) + ".")
verdict("X6", cold >= 6, f"{cold} of the 8 worst days are in November to February (needed 6 or more).")
verdict("X7", inf.loc["T", 72] >= 2, f"temperature at 72 hours: {100*ST.loc['T',72]:.1f}% against the stale rule and {100*pt.loc['T',72]:.1f}% against the refreshed one, a difference of {inf.loc['T',72]:.1f} points (needed 2).")
okx = {"X7": inf.loc["T", 72] >= 2, "X1": x1 <= 3, "X2": abs(med) <= 1, "X3": same >= 4, "X4": all(x4.values()), "X5": not any(x5.values()), "X6": cold >= 6}
rep.result("notebook 05 guesses confirmed", f"{sum(okx.values())} of 7 ({', '.join(k for k, v in sorted(okx.items()) if not v) or 'none'} rejected)")
print(okx)
