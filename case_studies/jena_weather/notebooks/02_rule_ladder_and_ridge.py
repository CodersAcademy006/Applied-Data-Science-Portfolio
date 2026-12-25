# %% [markdown]
# # Jena weather, part 2: the ladder of simple rules, and a plain linear model on top
#
# A weather forecast only means something next to a rival. The usual rival is **persistence** ("same as now"). That is a weak rival for variables with a daily cycle, so this study climbs a ladder of simple rules and measures skill against each rung:
# 1. **Persistence**: tomorrow's value equals today's reading.
# 2. **Climatology**: the average for that hour of the day and day of year, fitted on training years only, then shifted by the average anomaly of the last 365 training days (I call this the refresh; notebook 01 showed that an average fitted on old years runs cold because the climate has warmed; sunlight is left unshifted because it is exactly zero at night).
# 3. **Damped persistence**: climatology plus a fading share of today's anomaly: `forecast = climatology(later) + rho * (reading now - climatology(now))`. The fade factor `rho` is a single number per variable and horizon, learned on training years (it is the best straight-line fit between the anomaly now and the anomaly later). This is the best simple rule I know: it needs no model, only a calendar average and one number.
# 4. **Ridge regression** on the 40 features (own value and changes over the last 1, 3, 6 and 24 hours of all six variables, wind parts, gust, rain, calendar waves, anomalies). Ridge is a straight-line model with a penalty that keeps the weights small and stable. It learns the gap between the damped rule and the truth.
#
# **How the testing works.** Three validation years (folds A, B, C from notebook 00). Each fold fits the calendar average, the fade factors and the ridge only on rows older than the fold minus 7 days. Every forecast origin is an hour; "h hours ahead" means the hourly average that sits h hours after the last hour the model has seen. All methods are scored on exactly the same rows. Average errors are in each variable's own units (MAE, the average absolute miss), and skill is 1 minus the ratio of misses.
#
# ## Guesses, written before running anything in this notebook
# * **B1** Persistence beats climatology at 1 hour for every variable, and climatology beats persistence at 72 hours for every variable except pressure.
# * **B2** The damped rule cuts the temperature miss against persistence by at least 15% at 12 hours.
# * **B3** The damped rule is never worse than the better of persistence and climatology by more than 2%, in any variable and horizon.
# * **B4** Ridge beats the damped rule by at least 10% for temperature at 6 hours.
# * **B5** Skill measured against persistence overstates skill against the damped rule by at least 10 percentage points for temperature at 24 hours.
# * **B6** At 168 hours ridge gains less than 2% over the damped rule for pressure.
# * **B7** For sunlight at 6 hours the ridge gain over the damped rule is larger in summer than in winter.
# * **B8** A random train and test split flatters the 24-hour temperature score by at least 5 percentage points.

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
SMOKE = jw.SMOKE
folds = {k: jw.Setup(H, B, *v) for k, v in jw.FOLDS.items()}

# %%
rows, RHO, PRED = [], {}, {}
with stage("ladder over folds", 240):
    t0 = time.time()
    for fk, S in folds.items():
        for v in jw.VARS:
            for h in HZ:
                o = jw.run_cell(S, v, h, kinds=("ridge",), n_train=12000 if SMOKE else 20000)
                rows += jw.score_rows(o, fk, v, h, RULES + ["ridge"]); RHO[(fk, v, h)] = o.attrs["rho"]
                if fk == "C": PRED[(v, h)] = o
T = pd.DataFrame(rows); T.to_parquet(jw.DATA / "ladder.parquet")
print(len(T), "rows,", round(time.time() - t0), "s")
A = T[T.season == "all"]
rep.result("test rows per fold (T, 24h)", int(A[(A["var"] == "T") & (A.h == 24)].n.iloc[0]))
display(A[(A["var"] == "T")].groupby("h")[["mae_persistence", "mae_climatology", "mae_damped", "mae_ridge"]].mean().round(3))

# %% [markdown]
# ## 1. How far does each rule get?

# %%
M = A.groupby(["var", "h"])[["mae_" + c for c in RULES + ["ridge"]]].mean()
fig, axs = plt.subplots(2, 3, figsize=(13, 6.2))
for ax, v in zip(axs.ravel(), jw.VARS):
    for c, col in zip(RULES + ["ridge"], ["#9d9d9d", "#f58518", "#4c78a8", "#e45756"]):
        ax.plot(HZ, M.loc[v]["mae_" + c], marker="o", ms=3, label=c, color=col)
    ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ, fontsize=7); ax.set_title(LAB[v], fontsize=10); ax.set_xlabel("hours ahead")
axs[0, 0].legend(fontsize=8); axs[0, 0].set_ylabel("average miss")
m12 = M.loc[("T", 12)]; m24 = M.loc[("T", 24)]
rep.fig(fig, "mae_by_horizon", f"Temperature persistence misses by {m12['mae_persistence']:.2f} C at 12 hours but by {m24['mae_persistence']:.2f} C at 24 hours, because a day later the sun is back at the same point of its cycle. The damped rule misses by {m12['mae_damped']:.2f} C at 12 hours and ridge by {m12['mae_ridge']:.2f} C. Averages over three validation years.", "1. The ladder")

# %%
SK = {c: jw.skill_table(A, c, "persistence", by=("var", "h")).unstack(0) for c in ["climatology", "damped", "ridge"]}
fig, axs = plt.subplots(2, 3, figsize=(13, 6.2))
for ax, v in zip(axs.ravel(), jw.VARS):
    for c, col in zip(["climatology", "damped", "ridge"], ["#f58518", "#4c78a8", "#e45756"]): ax.plot(HZ, SK[c][v], marker="o", ms=3, color=col, label=c)
    ax.axhline(0, color="k", lw=.8); ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ, fontsize=7); ax.set_title(LAB[v], fontsize=10); ax.set_xlabel("hours ahead")
axs[0, 0].legend(fontsize=8); axs[0, 0].set_ylabel("skill against persistence")
rep.fig(fig, "skill_vs_persistence", f"Against the usual rival the skill looks large and keeps growing: ridge reaches {SK['ridge']['T'].loc[72]:.2f} for temperature at 72 hours and {SK['ridge']['SWDR'].loc[168]:.2f} for sunlight at 168 hours. Part of that comes from persistence getting worse with the horizon, which says little about the model. Next the same models are measured against the damped rule.", "1. The ladder")

# %%
SKD = jw.skill_table(A, "ridge", "damped", by=("var", "h")).unstack(0)
SKM = SKD.max().sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(8, 4.4))
for v in jw.VARS: ax.plot(HZ, SKD[v], marker="o", ms=4, label=v)
ax.axhline(0, color="k", lw=.8); ax.axhline(.05, color="grey", ls="--", lw=1); ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ); ax.set_xlabel("hours ahead"); ax.set_ylabel("ridge skill against the damped rule"); ax.legend(ncol=3, fontsize=8); ax.set_title("What ridge adds on top of the best simple rule")
rep.fig(fig, "ridge_vs_damped", f"Measured against the damped rule, ridge adds at most {SKM.iloc[0]:.2f} ({SKM.index[0]}, at {int(SKD[SKM.index[0]].idxmax())} hours) and the curves fall toward zero with the horizon: at 168 hours the gains are " + ", ".join(f"{v} {SKD[v].loc[168]:+.3f}" for v in jw.VARS) + ".", "1. The ladder")

# %%
OV = (SK["ridge"] - SKD) * 100
fig, ax = plt.subplots(figsize=(7.6, 4)); sns.heatmap(OV.T, annot=True, fmt=".0f", cmap="Reds", ax=ax, cbar_kws={"label": "percentage points"}); ax.set_xlabel("hours ahead"); ax.set_title("How much skill against persistence overstates skill against the damped rule")
mx = OV.stack().idxmax()
rep.fig(fig, "overstatement", f"The gap between the two skill scores reaches {OV.stack().max():.0f} percentage points for {mx[1]} at {mx[0]} hours. For temperature at 24 hours the persistence score is {100*SK['ridge']['T'].loc[24]:.0f}% against {100*SKD['T'].loc[24]:.0f}% for the damped rule. Quoting the first number alone would make the model look {SK['ridge']['T'].loc[24]/SKD['T'].loc[24]:.1f} times better than it is.", "1. The ladder")
rep.result("overstatement max (percentage points)", round(float(OV.stack().max()), 1))

# %%
cross = {}
for v in jw.VARS:
    d = SK["climatology"][v]; cross[v] = next((h for h in HZ if d.loc[h] > 0), None)
fig, ax = plt.subplots(figsize=(6.2, 3.6)); ax.bar(list(cross.keys()), [cross[v] if cross[v] else 200 for v in cross], color="#f58518"); ax.set_ylabel("first horizon where the calendar average beats persistence (hours)"); ax.set_title("When does the calendar average beat 'same as now'?")
for i, v in enumerate(cross): ax.text(i, (cross[v] or 200) + 2, str(cross[v]) if cross[v] else "never", ha="center", fontsize=8)
rep.fig(fig, "climatology_crossover", "First horizon where climatology beats persistence: " + ", ".join(f"{v} {cross[v] if cross[v] else 'never (up to 168)'}" for v in jw.VARS) + ".", "1. The ladder")
rep.result("crossover horizon T (hours)", cross["T"] or 999)

# %%
fig, ax = plt.subplots(figsize=(8, 4)); RH = pd.DataFrame({v: [np.mean([RHO[(f, v, h)] for f in jw.FOLDS]) for h in HZ] for v in jw.VARS}, index=HZ)
for v in jw.VARS: ax.plot(HZ, RH[v], marker="o", ms=4, label=v)
ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ); ax.set_xlabel("hours ahead"); ax.set_ylabel("rho, the share of today's anomaly that is kept"); ax.legend(ncol=3, fontsize=8); ax.set_title("The damping factor of the damped rule")
rep.fig(fig, "rho_curves", f"The share of today's anomaly that survives is {RH['T'].loc[1]:.2f} for temperature after 1 hour and {RH['T'].loc[168]:.2f} after a week; pressure keeps {RH['p'].loc[24]:.2f} after a day and {RH['p'].loc[168]:.2f} after a week, sunlight keeps {RH['SWDR'].loc[1]:.2f} after 1 hour and {RH['SWDR'].loc[24]:.2f} after a day.", "1. The ladder")

# %%
B3rows = A.groupby(["var", "h"])[["mae_persistence", "mae_climatology", "mae_damped"]].mean()
worse = (B3rows["mae_damped"] / B3rows[["mae_persistence", "mae_climatology"]].min(axis=1) - 1) * 100
fig, ax = plt.subplots(figsize=(7.6, 3.8)); sns.heatmap(worse.unstack(0).T, annot=True, fmt=".0f", cmap="RdBu", center=0, ax=ax, cbar_kws={"label": "% change in miss"}); ax.set_xlabel("hours ahead"); ax.set_title("Damped rule against the better of its two parents")
rep.fig(fig, "damped_vs_parents", f"The damped rule is better than both parents nearly everywhere: its miss is {worse.min():.0f}% to {worse.max():+.1f}% against the better parent, and the largest case where it is worse is {worse.idxmax()[0]} at {worse.idxmax()[1]} hours ({worse.max():+.1f}%).", "1. The ladder")

# %% [markdown]
# ## 2. The atlas, first version: season by horizon
# Same skill of ridge against the damped rule, split by the season of the forecast origin.

# %%
AS = jw.skill_table(T[T.season != "all"], "ridge", "damped")
fig, axs = plt.subplots(2, 3, figsize=(13, 5.6), sharey=True)
for ax, v in zip(axs.ravel(), jw.VARS):
    m = AS.loc[v].unstack(0).loc[jw.SEASONS]; sns.heatmap(m * 100, annot=(m * 100).round().astype(int), fmt="d", cmap="YlGnBu", vmin=0, vmax=40, ax=ax, cbar=False); ax.set_title(LAB[v] + ", % gain", fontsize=9); ax.set_xlabel("hours ahead"); ax.set_ylabel("")
bs = AS.idxmax(); bv = AS.max()
rep.fig(fig, "ridge_atlas_by_season", f"Best seasonal gain over the damped rule: {bv*100:.0f}% for {bs[0]} at {bs[1]} hours in {bs[2]}. Where the squares are close to 0 the damped rule is already as good as ridge.", "2. Atlas v1")

# %%
def gain_season(v, h): return AS.loc[(v, h)]
e = AS.xs("SWDR", level="var").xs(6, level="h"); 
sp = AS.xs("T", level="var").unstack("season").loc[:, jw.SEASONS]
fig, ax = plt.subplots(figsize=(7, 4))
for s in jw.SEASONS: ax.plot(HZ, sp[s], marker="o", ms=3, label=s)
ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ); ax.axhline(0, color="k", lw=.8); ax.set_xlabel("hours ahead"); ax.set_ylabel("ridge gain over damped rule"); ax.legend(); ax.set_title("Temperature gain by season")
rep.fig(fig, "temperature_gain_by_season", f"For temperature at 24 hours the gain is {100*sp.loc[24,'DJF']:.0f}% in winter, {100*sp.loc[24,'MAM']:.0f}% in spring, {100*sp.loc[24,'JJA']:.0f}% in summer and {100*sp.loc[24,'SON']:.0f}% in autumn.", "2. Atlas v1")

# %%
byfold = jw.skill_table(A.assign(), "ridge", "damped", by=("fold", "var", "h")) if False else None
G = A.set_index(["fold", "var", "h"]); gf = (1 - G["mae_ridge"] / G["mae_damped"]).unstack("fold")
fig, axs = plt.subplots(2, 3, figsize=(13, 5.8), sharey=False)
for ax, v in zip(axs.ravel(), jw.VARS):
    for f in jw.FOLDS: ax.plot(HZ, gf.loc[v][f], marker="o", ms=3, label=f"fold {f}")
    ax.axhline(0, color="k", lw=.8); ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ, fontsize=7); ax.set_title(LAB[v], fontsize=10)
axs[0, 0].legend(fontsize=8)
sd = gf.std(axis=1).groupby("var").mean()
rep.fig(fig, "gain_by_fold", f"The three validation years agree well: the gain over the damped rule differs between folds by {sd.min():.3f} to {sd.max():.3f} on average (standard deviation of skill), largest for {sd.idxmax()}.", "2. Atlas v1")
rep.result("fold spread of gain, largest (skill units)", round(float(sd.max()), 4))

# %% [markdown]
# ## 3. How much history does the calendar average need, and when does a random split lie?

# %%
SC = folds["C"]; res = {}
yrs_list = [1, 2, 4, 8, 16]
for v in ["T", "p", "wv", "SWDR"]:
    res[v] = []
    for y in yrs_list:
        mask = (H.index < SC.fit_end) & (H.index >= SC.fit_end - pd.Timedelta(days=365.25 * y)); c = jw.Clim(H, mask, vars=[v]); cl = c.at(H.index)[v].values
        te = SC.test_ok & H[v].notna().values; res[v].append(float(np.mean(np.abs(H[v].values[te] - cl[te]))))
fig, ax = plt.subplots(figsize=(7.4, 4)); R = pd.DataFrame(res, index=yrs_list)
for v in R: ax.plot(R.index, R[v] / R[v].iloc[-1], marker="o", label=v)
ax.set_xscale("log", base=2); ax.set_xticks(yrs_list); ax.set_xticklabels(yrs_list); ax.set_xlabel("years of training history"); ax.set_ylabel("calendar-average miss, divided by the 16-year value"); ax.legend(); ax.set_title("How many years does the calendar average need?")
need = {v: next((y for y in yrs_list if R[v].loc[y] <= 1.02 * R[v].iloc[-1]), 16) for v in R}
rep.fig(fig, "years_for_calendar", f"With 1 year of history the calendar average misses {100*(R['T'].iloc[0]/R['T'].iloc[-1]-1):+.1f}% (temperature) and {100*(R['SWDR'].iloc[0]/R['SWDR'].iloc[-1]-1):+.1f}% (sunlight) compared with 16 years of history; a negative number means the short, recent history does better which would fit a climate that has warmed (notebook 01). The years needed to be within 2% of the 16-year value: " + ", ".join(f"{v} {need[v]}" for v in need) + ".", "3. History and leaks")
rep.result("years of history T within 2%", need["T"])

# %%
def random_split(v, h, frac=.7, seed=0):
    c = SC.cell(v, h); ok = c["train"] | c["test"] if False else (SC.valid & np.isfinite(c["y"]) & (SC.H.index >= pd.Timestamp("2020-05-25")) & (SC.H.index < SC.end))
    ix = np.flatnonzero(ok); rng = np.random.default_rng(seed); perm = rng.permutation(len(ix)); k = int(frac * len(ix)); tr, te = ix[perm[:k]], ix[perm[k:]]
    resid = c["y"] - c["rules"]["damped"]
    rho = float(((c["X"]["a_" + v].values[tr]) * (c["y"][tr] - c["rules"]["climatology"][tr])).sum() / (c["X"]["a_" + v].values[tr] ** 2).sum())
    d = c["rules"]["climatology"] + rho * c["X"]["a_" + v].values
    pr, _ = jw.fit_predict("ridge", c["X"].iloc[tr], (c["y"] - d)[tr], c["X"].iloc[te])
    return 1 - np.mean(np.abs(c["y"][te] - (d[te] + pr))) / np.mean(np.abs(c["y"][te] - d[te]))
rs = pd.DataFrame({h: {v: random_split(v, h) for v in jw.VARS} for h in [6, 24, 72]})
ts = pd.DataFrame({h: {v: float(SKD.loc[h, v]) for v in jw.VARS} for h in [6, 24, 72]})
fig, ax = plt.subplots(figsize=(8, 3.9)); xs = np.arange(len(jw.VARS)); w = .13
for i, h in enumerate([6, 24, 72]):
    ax.bar(xs + (i - 1) * 2 * w - w / 2, ts[h], w, color=["#a6c8e0", "#6aa4cf", "#2b6ca3"][i], label=f"time-ordered, {h} h"); ax.bar(xs + (i - 1) * 2 * w + w / 2, rs[h], w, color=["#f5c6a5", "#f08b45", "#c4551a"][i], label=f"random split, {h} h")
ax.set_xticks(xs); ax.set_xticklabels(jw.VARS); ax.set_ylabel("ridge gain over the damped rule"); ax.legend(fontsize=7, ncol=3); ax.set_title("Random split against time-ordered split")
infl = (rs - ts) * 100
rep.fig(fig, "random_split_flatters", f"A random split of the same 3 years lifts the temperature gain at 24 hours from {100*ts.loc['T',24]:.1f}% to {100*rs.loc['T',24]:.1f}% (+{infl.loc['T',24]:.1f} points); the largest inflation anywhere is {infl.stack().max():.1f} points ({infl.stack().idxmax()[0]} at {infl.stack().idxmax()[1]} h). Neighbouring hours sit in both train and test, which is the leak; a straight-line model has too few weights to memorise them, so the lift is small here. Notebook 03 repeats the check with boosted trees.", "3. History and leaks")
rep.result("random split inflation, T 24h (points)", round(float(infl.loc["T", 24]), 2)); rep.result("random split inflation, max (points)", round(float(infl.stack().max()), 2))

# %% [markdown]
# ## 4. Where the rules fail, and what ridge uses

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
for ax, (v, h) in zip(axs, [("T", 24), ("T", 6), ("SWDR", 6)]):
    o = PRED[(v, h)]; hr = o.index.hour
    for c, col in zip(["persistence", "damped", "ridge"], ["#9d9d9d", "#4c78a8", "#e45756"]): ax.plot(sorted(set(hr)), np.abs(o["y"] - o[c]).groupby(hr).mean(), label=c, color=col)
    ax.set_xlabel("hour of the forecast origin"); ax.set_title(f"{v}, {h} h ahead", fontsize=10)
axs[0].set_ylabel("average miss"); axs[0].legend(fontsize=8)
o = PRED[("T", 6)]; hrm = np.abs(o["y"] - o["persistence"]).groupby(o.index.hour).mean()
rep.fig(fig, "error_by_hour", f"Six-hour temperature persistence is worst for origins at hour {hrm.idxmax()} ({hrm.max():.2f} C) and best at hour {hrm.idxmin()} ({hrm.min():.2f} C), because a six-hour step from there crosses the fast morning and evening changes. The damped rule and ridge flatten that pattern.", "4. Where it fails")

# %%
o, models, c, tr_idx, te_idx = jw.run_cell(folds["C"], "T", 24, kinds=("ridge",), keep_models=True)
m = models["ridge"]; coef = pd.Series(m[-1].coef_, index=c["X"].columns); top = coef.abs().sort_values(ascending=False).head(12).index
fig, ax = plt.subplots(figsize=(7, 4.4)); coef[top].iloc[::-1].plot.barh(ax=ax, color=["#e45756" if x < 0 else "#4c78a8" for x in coef[top].iloc[::-1]]); ax.set_xlabel("weight on the standardised feature (C)"); ax.set_title("Ridge for temperature, 24 h: biggest weights")
rep.fig(fig, "ridge_weights", f"The largest ridge weight is on {top[0]} ({coef[top[0]]:+.2f} C per standard deviation). The top 12 features include {sum(t.startswith('a_') for t in top)} anomalies, {sum('_d' in t for t in top)} recent changes and {sum(t in ('hod_s','hod_c','doy_s','doy_c') for t in top)} calendar waves. This is the plain-language story the boosted trees must beat in notebook 03.", "4. Where it fails")

# %% [markdown]
# ## 5. Verdicts

# %%
Pm = A.groupby(["var", "h"])[["mae_persistence", "mae_climatology", "mae_damped", "mae_ridge"]].mean()
b1a = all(Pm.loc[(v, 1), "mae_persistence"] < Pm.loc[(v, 1), "mae_climatology"] for v in jw.VARS)
b1b = {v: Pm.loc[(v, 72), "mae_climatology"] < Pm.loc[(v, 72), "mae_persistence"] for v in jw.VARS if v != "p"}
verdict("B1", b1a and all(b1b.values()), f"persistence beats climatology at 1 h for all six: {b1a}; climatology beats persistence at 72 h for: " + ", ".join(f"{v} {b}" for v, b in b1b.items()) + f"; pressure at 72 h: climatology {Pm.loc[('p',72),'mae_climatology']:.2f} against persistence {Pm.loc[('p',72),'mae_persistence']:.2f}.")
g12 = 1 - Pm.loc[("T", 12), "mae_damped"] / Pm.loc[("T", 12), "mae_persistence"]
verdict("B2", g12 >= .15, f"the damped rule cuts the temperature miss at 12 h by {100*g12:.1f}% (needed 15%).")
verdict("B3", worse.max() <= 2, f"the largest excess over the better parent is {worse.max():+.2f}% ({worse.idxmax()[0]} at {int(worse.idxmax()[1])} h).")
g6 = SKD.loc[6, "T"]; verdict("B4", g6 >= .10, f"ridge gain over the damped rule for temperature at 6 h is {100*g6:.1f}% (needed 10%).")
ov = 100 * (SK["ridge"].loc[24, "T"] - SKD.loc[24, "T"]); verdict("B5", ov >= 10, f"skill against persistence is {100*SK['ridge'].loc[24,'T']:.1f}% and against the damped rule {100*SKD.loc[24,'T']:.1f}%: a gap of {ov:.1f} points (needed 10).")
verdict("B6", SKD.loc[168, "p"] < .02, f"ridge gain for pressure at 168 h is {100*SKD.loc[168,'p']:.2f}% (needed under 2%).")
sw = AS.xs("SWDR", level="var").xs(6, level="h"); verdict("B7", sw["JJA"] > sw["DJF"], f"sunlight gain at 6 h is {100*sw['JJA']:.1f}% in summer and {100*sw['DJF']:.1f}% in winter.")
verdict("B8", infl.loc["T", 24] >= 5, f"random split lifts the temperature gain at 24 h by {infl.loc['T',24]:.1f} points (needed 5).")
okb = {"B1": b1a and all(b1b.values()), "B2": g12 >= .15, "B3": worse.max() <= 2, "B4": g6 >= .10, "B5": ov >= 10, "B6": SKD.loc[168, "p"] < .02, "B7": sw["JJA"] > sw["DJF"], "B8": infl.loc["T", 24] >= 5}
rep.result("notebook 02 guesses confirmed", f"{sum(okb.values())} of 8 ({', '.join(k for k, v in okb.items() if not v) or 'none'} rejected)")
print(okb)
