# %% [markdown]
# # Jena weather, part 3: boosted trees, and the skill atlas
#
# Notebook 02 stopped at a straight-line model. Here I add **boosted trees** (LightGBM): many small decision trees added one after another, each fixing what the earlier ones got wrong. They can pick up bends and thresholds that a straight line cannot (for example "sunlight changes a lot when humidity is already high").
# Like ridge, the trees learn the gap between the damped rule and the truth, so a tree that learns nothing returns exactly the damped rule. Same three validation folds, same rows, same rules. Settings are fixed in `src/jw.py` (120 trees, 15 leaves, learning rate 0.07, 20,000 randomly drawn training hours); notebook 04 checks that tuning them changes little.
#
# The main product of the study is here: the **atlas**, a map of the skill over the best simple rule for every variable, every horizon (1 hour to 7 days) and every season, plus the **predictability horizon**: the longest horizon at which a model still beats the damped rule by at least 5%.
#
# ## Guesses, written before running
# * **C1** Trees beat ridge by at least 2 percentage points for sunlight at 6 hours (clouds are a threshold effect).
# * **C2** No variable has a predictability horizon above 72 hours for the whole year at the 5% level.
# * **C3** Wind speed has the shortest predictability horizon of the six variables (whole year, 5% level).
# * **C4** Temperature has a longer predictability horizon in winter than in summer.
# * **C5** In every cell where a model beats the damped rule by 5% or more, the trees beat ridge as well.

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
folds = {k: jw.Setup(H, B, *v) for k, v in jw.FOLDS.items()}
T0 = pd.read_parquet(jw.DATA / "ladder.parquet")

# %%
rows = []
with stage("trees over folds", 300):
    t0 = time.time()
    for fk, S in folds.items():
        for v in jw.VARS:
            for h in HZ:
                o = jw.run_cell(S, v, h, kinds=("lgbm",), n_train=12000 if jw.SMOKE else 20000)
                rows += jw.score_rows(o, fk, v, h, ["lgbm"])
print(round(time.time() - t0), "s")
TL = pd.DataFrame(rows); T = T0.merge(TL[["fold", "var", "h", "season", "mae_lgbm"]], on=["fold", "var", "h", "season"]); T.to_parquet(jw.DATA / "atlas_dev.parquet")
A = T[T.season == "all"]
M = A.groupby(["var", "h"])[["mae_" + c for c in RULES + ["ridge", "lgbm"]]].mean()

# %% [markdown]
# ## 1. The atlas

# %%
G = jw.skill_table(A, "lgbm", "damped", by=("var", "h")).unstack("h").loc[jw.VARS]
fig, ax = plt.subplots(figsize=(8, 3.9)); sns.heatmap(G * 100, annot=(G * 100).round().astype(int), fmt="d", cmap="YlGnBu", ax=ax, cbar_kws={"label": "% smaller miss than the damped rule"}, vmin=0); ax.set_xlabel("hours ahead"); ax.set_title("Atlas: what the trees add over the best simple rule (whole year)")
best = G.stack().idxmax()
rep.fig(fig, "atlas_all_year", f"The largest gain is {100*G.stack().max():.0f}% ({best[0]} at {best[1]} hours). At 168 hours the gains are " + ", ".join(f"{v} {100*G.loc[v,168]:+.1f}%" for v in jw.VARS) + ". Every number averages the three validation years.", "1. The atlas")
for v in jw.VARS: rep.result(f"dev gain over damped, {v} at 24 h (%)", round(100 * float(G.loc[v, 24]), 2))

# %%
AS = jw.skill_table(T[T.season != "all"], "lgbm", "damped")
fig, axs = plt.subplots(2, 3, figsize=(13.5, 5.8))
for ax, v in zip(axs.ravel(), jw.VARS):
    m = AS.loc[v].unstack(0).loc[jw.SEASONS]; sns.heatmap(m * 100, annot=(m * 100).round().astype(int), fmt="d", cmap="YlGnBu", vmin=0, vmax=40, ax=ax, cbar=False); ax.set_title(LAB[v] + ", % gain", fontsize=9); ax.set_xlabel("hours ahead"); ax.set_ylabel("")
bs = AS.idxmax()
sp = {v: AS.loc[v].unstack(0).loc[jw.SEASONS] for v in jw.VARS}
rep.fig(fig, "atlas_by_season", f"The seasonal spread of the gain at 24 hours (largest minus smallest season) is " + ", ".join(f"{v} {100*(sp[v][24].max()-sp[v][24].min()):.0f} points" for v in jw.VARS) + f". Sunlight at 6 hours gains {100*sp['SWDR'].loc['JJA',6]:.0f}% in summer and {100*sp['SWDR'].loc['DJF',6]:.0f}% in winter; temperature at 24 hours gains {100*sp['T'].loc['DJF',24]:.0f}% in winter, {100*sp['T'].loc['MAM',24]:.0f}% in spring, {100*sp['T'].loc['JJA',24]:.0f}% in summer and {100*sp['T'].loc['SON',24]:.0f}% in autumn.", "1. The atlas")

# %%
PH = pd.DataFrame({s: {v: jw.predictability_horizon(AS.loc[v].xs(s, level="season").to_dict(), .05) for v in jw.VARS} for s in jw.SEASONS})
PH["whole year"] = {v: jw.predictability_horizon(G.loc[v].to_dict(), .05) for v in jw.VARS}
fig, ax = plt.subplots(figsize=(6.8, 4)); sns.heatmap(PH, annot=True, fmt="d", cmap="viridis", ax=ax, cbar_kws={"label": "hours (0 = never 5% better)"}); ax.set_title("Predictability horizon at the 5% level")
rep.fig(fig, "predictability_horizon", "Longest horizon (hours) with a gain of at least 5% over the damped rule: " + "; ".join(f"{v} {int(PH.loc[v,'whole year'])} (range over seasons {int(PH.loc[v,jw.SEASONS].min())} to {int(PH.loc[v,jw.SEASONS].max())})" for v in jw.VARS) + ". Horizons are on the grid 1, 3, 6, 12, 24, 48, 72, 120, 168 hours.", "1. The atlas")
for v in jw.VARS: rep.result(f"dev predictability horizon {v} (hours, 5%)", int(PH.loc[v, "whole year"]))

# %%
thr = [.02, .05, .10]
PHt = pd.DataFrame({f"{int(t*100)}%": {v: jw.predictability_horizon(G.loc[v].to_dict(), t) for v in jw.VARS} for t in thr})
fig, ax = plt.subplots(figsize=(7.6, 3.8)); PHt.plot.bar(ax=ax, width=.8); ax.set_ylabel("predictability horizon (hours)"); ax.tick_params(axis="x", rotation=0); ax.set_title("The answer depends on the threshold you pick"); ax.legend(title="gain needed")
rep.fig(fig, "threshold_sensitivity", f"Changing the required gain from 2% to 10% moves the horizon from {int(PHt['2%'].mean())} to {int(PHt['10%'].mean())} hours on average (mean over the six variables); for temperature it moves from {PHt.loc['T','2%']} to {PHt.loc['T','10%']} hours. The 5% level is a choice, so the exam notebook reports ranges around it.", "1. The atlas")

# %% [markdown]
# ## 2. Do the trees earn their keep over ridge?

# %%
GR = jw.skill_table(A, "lgbm", "ridge", by=("var", "h")).unstack("var")
fig, ax = plt.subplots(figsize=(8, 4.2))
for v in jw.VARS: ax.plot(HZ, GR[v], marker="o", ms=4, label=v)
ax.axhline(0, color="k", lw=.8); ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ); ax.set_xlabel("hours ahead"); ax.set_ylabel("trees' skill against ridge"); ax.legend(ncol=3, fontsize=8); ax.set_title("Trees against the straight-line model")
mxg = GR.stack().idxmax()
rep.fig(fig, "trees_vs_ridge", f"Trees beat ridge most for {mxg[1]} at {mxg[0]} hours ({100*GR.stack().max():.1f}%); in {int((GR.stack() < 0).sum())} of {GR.size} cells ridge is better. At 24 hours the trees' edge over ridge is " + ", ".join(f"{v} {100*GR.loc[24,v]:.1f}%" for v in jw.VARS) + ".", "2. Trees and ridge")

# %%
wins = pd.DataFrame({v: {h: ["damped", "ridge", "lgbm"][int(np.argmin([M.loc[(v, h), "mae_damped"], M.loc[(v, h), "mae_ridge"], M.loc[(v, h), "mae_lgbm"]]))] for h in HZ} for v in jw.VARS}).T
code = wins.replace({"damped": 0, "ridge": 1, "lgbm": 2}).astype(int)
fig, ax = plt.subplots(figsize=(7.6, 3.6)); sns.heatmap(code, annot=wins, fmt="", cmap=["#d9d9d9", "#f5c6a5", "#9ecae1"], cbar=False, ax=ax, linewidths=.5); ax.set_xlabel("hours ahead"); ax.set_title("Which of the three is best in each cell")
cnt = wins.stack().value_counts()
rep.fig(fig, "best_method_map", f"Trees are best in {cnt.get('lgbm', 0)} of 54 cells, ridge in {cnt.get('ridge', 0)} and the damped rule in {cnt.get('damped', 0)}. The damped rule wins mainly at long horizons, where no model has information the calendar does not.", "2. Trees and ridge")

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, h in zip(axs, [6, 24]):
    sub = M.xs(h, level="h")[["mae_persistence", "mae_climatology", "mae_damped", "mae_ridge", "mae_lgbm"]]; rel = sub.div(sub["mae_persistence"], axis=0)
    rel.plot.bar(ax=ax, width=.85, color=["#9d9d9d", "#f58518", "#4c78a8", "#e45756", "#54a24b"], legend=(h == 6)); ax.set_title(f"{h} hours ahead"); ax.tick_params(axis="x", rotation=0); ax.axhline(1, color="k", lw=.8)
axs[0].set_ylabel("average miss / persistence miss")
r24 = M.xs(24, level="h"); 
rep.fig(fig, "ladder_at_6_and_24", f"At 24 hours the trees miss {100*r24.loc['T','mae_lgbm']/r24.loc['T','mae_persistence']:.0f}% as much as persistence for temperature and {100*r24.loc['SWDR','mae_lgbm']/r24.loc['SWDR','mae_persistence']:.0f}% for sunlight, while the damped rule alone reaches {100*r24.loc['T','mae_damped']/r24.loc['T','mae_persistence']:.0f}% and {100*r24.loc['SWDR','mae_damped']/r24.loc['SWDR','mae_persistence']:.0f}%. The damped rule alone delivers {100*(1-r24.loc['T','mae_damped']/r24.loc['T','mae_persistence'])/(1-r24.loc['T','mae_lgbm']/r24.loc['T','mae_persistence']):.0f}% of the trees' improvement over persistence for temperature and {100*(1-r24.loc['SWDR','mae_damped']/r24.loc['SWDR','mae_persistence'])/(1-r24.loc['SWDR','mae_lgbm']/r24.loc['SWDR','mae_persistence']):.0f}% for sunlight.", "2. Trees and ridge")

# %% [markdown]
# ## 3. Stability and real units

# %%
gm = A.set_index(["fold", "var", "h"]); gl = (1 - gm["mae_lgbm"] / gm["mae_damped"]).unstack("fold")
fig, axs = plt.subplots(2, 3, figsize=(13, 5.6))
for ax, v in zip(axs.ravel(), jw.VARS):
    for f in jw.FOLDS: ax.plot(HZ, gl.loc[v][f], marker="o", ms=3, label=f"fold {f}")
    ax.axhline(.05, color="grey", ls="--", lw=1); ax.axhline(0, color="k", lw=.8); ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ, fontsize=7); ax.set_title(LAB[v], fontsize=10)
axs[0, 0].legend(fontsize=8)
phf = {f: {v: jw.predictability_horizon(gl.loc[v][f].to_dict(), .05) for v in jw.VARS} for f in jw.FOLDS}
flip = [v for v in jw.VARS if len({phf[f][v] for f in jw.FOLDS}) > 1]
rep.fig(fig, "trees_gain_by_fold", f"Dashed line is the 5% bar. The predictability horizon is the same in all three folds for {6-len(flip)} of 6 variables; it differs for " + (", ".join(f"{v} ({'/'.join(str(phf[f][v]) for f in jw.FOLDS)} hours)" for v in flip) if flip else "none") + ".", "3. Stability and real units")

# %%
o = T[(T.season != "all")].groupby(["season", "var", "h"])[["mae_damped", "mae_lgbm"]].mean(); ab = (o["mae_damped"] - o["mae_lgbm"]).unstack("var")
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
for ax, v, u in zip(axs, ["T", "wv"], ["C", "m/s"]):
    for s in jw.SEASONS: ax.plot(HZ, ab.xs(s, level="season")[v], marker="o", ms=3, label=s)
    ax.set_xscale("log"); ax.set_xticks(HZ); ax.set_xticklabels(HZ, fontsize=7); ax.set_xlabel("hours ahead"); ax.set_ylabel(f"miss removed by trees ({u})"); ax.set_title(LAB[v]); ax.axhline(0, color="k", lw=.8)
axs[0].legend(fontsize=8)
mx = ab["T"].idxmax()
rep.fig(fig, "absolute_gain_by_season", f"In real units the trees remove up to {ab['T'].max():.2f} C of average temperature miss ({mx[0]} at {mx[1]} hours) and up to {ab['wv'].max():.2f} m/s of wind speed miss. A percentage gain and an absolute gain can rank the seasons differently; this panel shows the absolute one.", "3. Stability and real units")

# %% [markdown]
# ## 4. Verdicts

# %%
c1 = jw.skill_table(A, "lgbm", "ridge", by=("var", "h")).loc[("SWDR", 6)]
verdict("C1", c1 >= .02, f"trees beat ridge for sunlight at 6 h by {100*c1:.1f}% (needed 2%).")
c2 = PH["whole year"].max(); verdict("C2", c2 <= 72, f"the longest whole-year predictability horizon is {int(c2)} hours ({PH['whole year'].idxmax()}).")
c3 = PH["whole year"].idxmin(); verdict("C3", PH.loc["wv", "whole year"] == PH["whole year"].min() and (PH["whole year"] == PH.loc["wv", "whole year"]).sum() == 1, f"horizons: " + ", ".join(f"{v} {int(PH.loc[v,'whole year'])}" for v in jw.VARS) + ".")
verdict("C4", PH.loc["T", "DJF"] > PH.loc["T", "JJA"], f"temperature: {int(PH.loc['T','DJF'])} hours in winter and {int(PH.loc['T','JJA'])} in summer.")
big = (G >= .05); beaten = [(v, h) for v in jw.VARS for h in HZ if big.loc[v, h] and M.loc[(v, h), "mae_lgbm"] >= M.loc[(v, h), "mae_ridge"]]
verdict("C5", len(beaten) == 0, f"{int(big.values.sum())} cells have a 5% gain and ridge is better than the trees in {len(beaten)} of them" + (f" (for example {beaten[0][0]} at {beaten[0][1]} h)." if beaten else "."))
okc = {"C1": c1 >= .02, "C2": c2 <= 72, "C3": bool(PH.loc["wv", "whole year"] == PH["whole year"].min() and (PH["whole year"] == PH.loc["wv", "whole year"]).sum() == 1), "C4": bool(PH.loc["T", "DJF"] > PH.loc["T", "JJA"]), "C5": len(beaten) == 0}
rep.result("notebook 03 guesses confirmed", f"{sum(okc.values())} of 5 ({', '.join(k for k, v in okc.items() if not v) or 'none'} rejected)")
print(okc)
