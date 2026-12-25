# %% [markdown]
# # Jena weather, part 4: how fragile is the gain?
#
# Notebook 03 gave the atlas. Before I open the sealed year I want to know which parts of it are solid. This notebook pokes at the trees on the validation folds only:
# * does tuning the trees change the answer?
# * how many training years and training rows does the gain need?
# * does the answer move with the random seed?
# * does a random train and test split flatter the trees (they can memorise neighbouring hours, a straight line cannot)?
# * where does the gain come from: the variable's own history, the other five variables, the calendar, or wind and rain?
#
# **Words used here**
# * **Seed**: the starting number of the random choices (which hours are drawn for training, which rows each tree sees). Different seeds should give nearly the same score; if they do not, a single run cannot be trusted.
# * **Permutation importance**: shuffle one group of features among the test rows and see how much worse the forecast gets. A big loss means the model leaned on that group.
#
# ## Guesses, written before running
# * **D1** Tuning (best of a small grid chosen on folds A and B) beats the default settings by less than 1 percentage point of skill on fold C for temperature at 24 hours.
# * **D2** Eight years of training history beat one year by at least 1 percentage point of gain for temperature at 24 hours.
# * **D3** A random train and test split flatters the trees by at least 3 percentage points for temperature at 24 hours.
# * **D4** Trees that see only temperature's own history and the calendar lose at least half of the 24-hour gain.
# * **D5** The standard deviation of the gain over 5 seeds is under 0.5 percentage points for temperature at 24 hours.
# * **D6** 5,000 training rows reach at least 90% of the gain that 40,000 rows reach for temperature at 24 hours.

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
folds = {k: jw.Setup(H, B, *v) for k, v in jw.FOLDS.items()}
SC = folds["C"]; SMOKE = jw.SMOKE
def gain(o, m="lgbm", ref="damped"): return jw.skill(o, m, ref)

# %% [markdown]
# ## 1. Does tuning matter?
# Grid: number of leaves per tree (7 or 31 next to the default 15) times number of trees (60 or 240 next to the default 120). I choose by the average gain on folds A and B and report fold C, which played no part in the choice.

# %%
grid = [(15, 120)] + [(l, n) for l in (7, 31) for n in (60, 240)]
cells = [("T", 24), ("SWDR", 6), ("wv", 6)]
tune = {}
with stage("tuning", 150):
    for (v, h) in cells:
        for (l, n) in grid:
            for fk in "ABC":
                o = jw.run_cell(folds[fk], v, h, kinds=("lgbm",), params=dict(num_leaves=l, n_estimators=n), n_train=12000 if SMOKE else 20000)
                tune[(v, h, l, n, fk)] = gain(o)
TU = pd.Series(tune)
fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
pick = {}
for ax, (v, h) in zip(axs, cells):
    t = TU.xs((v, h), level=(0, 1)); ab = t.xs("A", level=2).add(t.xs("B", level=2)) / 2; pick[(v, h)] = ab.idxmax()
    lab = [f"{l} leaves\n{n} trees" for (l, n) in ab.index]; xs = np.arange(len(ab))
    ax.bar(xs - .2, ab.values * 100, .4, label="folds A, B (chosen on)", color="#9ecae1"); ax.bar(xs + .2, t.xs("C", level=2).loc[ab.index].values * 100, .4, label="fold C (not used)", color="#e45756")
    ax.set_xticks(xs); ax.set_xticklabels(lab, fontsize=7); ax.set_title(f"{v}, {h} h ahead", fontsize=10)
axs[0].set_ylabel("gain over damped rule (%)"); axs[0].legend(fontsize=7)
dC = {k: 100 * (TU.loc[(*k, *pick[k], "C")] - TU.loc[(*k, 15, 120, "C")]) for k in cells}
rep.fig(fig, "tuning_grid", f"Best grid settings chosen on folds A and B: " + "; ".join(f"{k[0]} {k[1]} h: {pick[k][0]} leaves, {pick[k][1]} trees" for k in cells) + f". On fold C the tuned settings change the gain by " + ", ".join(f"{k[0]} {dC[k]:+.2f} points" for k in cells) + " against the default.", "1. Is the gain fragile?")
rep.result("tuning change on fold C, T 24 h (points)", round(float(dC[("T", 24)]), 3))

# %% [markdown]
# ## 2. How much history, how many rows, which seed?

# %%
yrs = [1, 2, 4, 8, 16]; hist = {}
with stage("history", 120):
    for (v, h) in cells:
        for y in yrs:
            hist[(v, h, y)] = gain(jw.run_cell(SC, v, h, kinds=("lgbm",), train_years=y, n_train=12000 if SMOKE else 20000))
HS = pd.Series(hist)
fig, ax = plt.subplots(figsize=(7.4, 4))
for (v, h) in cells: ax.plot(yrs, HS.loc[(v, h)].values * 100, marker="o", label=f"{v}, {h} h")
ax.set_xscale("log", base=2); ax.set_xticks(yrs); ax.set_xticklabels(yrs); ax.set_xlabel("years of training history before the test year"); ax.set_ylabel("gain over damped rule (%)"); ax.legend(); ax.set_title("More years, more gain?")
rep.fig(fig, "history_curve", f"For temperature at 24 hours the gain goes from {100*HS.loc[('T',24,1)]:.1f}% with 1 year of history to {100*HS.loc[('T',24,8)]:.1f}% with 8 and {100*HS.loc[('T',24,16)]:.1f}% with 16. Sunlight at 6 hours: {100*HS.loc[('SWDR',6,1)]:.1f}%, {100*HS.loc[('SWDR',6,8)]:.1f}%, {100*HS.loc[('SWDR',6,16)]:.1f}%. The damped rule is always refitted on all years before the test year, so only the trees see less history here.", "2. Is the gain fragile?")

# %%
ns = [1000, 3000, 5000, 10000, 20000, 40000]; sam = {}
with stage("sample size", 120):
    for (v, h) in cells[:2]:
        for n in ns: sam[(v, h, n)] = gain(jw.run_cell(SC, v, h, kinds=("lgbm",), n_train=n))
SS = pd.Series(sam)
fig, ax = plt.subplots(figsize=(7.4, 4))
for (v, h) in cells[:2]: ax.plot(ns, SS.loc[(v, h)].values * 100, marker="o", label=f"{v}, {h} h")
ax.set_xscale("log"); ax.set_xticks(ns); ax.set_xticklabels([f"{n:,}" for n in ns]); ax.set_xlabel("training hours drawn"); ax.set_ylabel("gain over damped rule (%)"); ax.legend(); ax.set_title("How many training rows does the gain need?")
frac = SS.loc[("T", 24, 10000)] / SS.loc[("T", 24, 40000)]
rep.fig(fig, "sample_size_curve", f"For temperature at 24 hours, 3,000 rows give {100*SS.loc[('T',24,3000)]:.1f}% gain, 10,000 give {100*SS.loc[('T',24,10000)]:.1f}% and 40,000 give {100*SS.loc[('T',24,40000)]:.1f}%. The study's default of 20,000 rows ({100*SS.loc[('T',24,20000)]:.1f}%) sits {'near the flat part' if SS.loc[('T',24,40000)] - SS.loc[('T',24,20000)] < .01 else 'before the curve flattens'}.", "2. Is the gain fragile?")

# %%
seeds = list(range(5)); sd = {}
with stage("seeds", 90):
    for (v, h) in cells:
        sd[(v, h)] = [gain(jw.run_cell(SC, v, h, kinds=("lgbm",), seed=s, n_train=12000 if SMOKE else 20000)) for s in seeds]
fig, ax = plt.subplots(figsize=(6.8, 3.8))
for i, (k, vals) in enumerate(sd.items()): ax.scatter([i] * len(vals), np.array(vals) * 100, color="#4c78a8", s=26); ax.hlines(np.mean(vals) * 100, i - .25, i + .25, color="#e45756")
ax.set_xticks(range(len(sd))); ax.set_xticklabels([f"{k[0]}, {k[1]} h" for k in sd]); ax.set_ylabel("gain over damped rule (%)"); ax.set_title("Five seeds, same data")
spread = {k: float(np.std(v) * 100) for k, v in sd.items()}
rep.fig(fig, "seed_spread", f"Over 5 seeds the gain varies with a standard deviation of " + ", ".join(f"{k[0]} {k[1]} h: {spread[k]:.2f}" for k in sd) + " percentage points. The seed changes which hours are drawn and how each tree samples rows.", "2. Is the gain fragile?")
rep.result("seed spread, T 24 h (points)", round(spread[("T", 24)], 3))

# %% [markdown]
# ## 3. Does a random split flatter trees?
# Same recipe as notebook 02: train and test hours are drawn at random from the same three years (fold C period plus the two before it), so neighbouring hours land on both sides. The time-ordered number comes from the proper fold C run.

# %%
def random_split(v, h, kind="lgbm", frac=.7, seed=0):
    c = SC.cell(v, h); ok = SC.valid & np.isfinite(c["y"]) & (SC.H.index >= pd.Timestamp("2020-05-25")) & (SC.H.index < SC.end)
    ix = np.flatnonzero(ok); rng = np.random.default_rng(seed); perm = rng.permutation(len(ix)); k = int(frac * len(ix)); tr, te = ix[perm[:k]], ix[perm[k:]]
    X = c["X"]; rho = float((X["a_" + v].values[tr] * (c["y"][tr] - c["rules"]["climatology"][tr])).sum() / (X["a_" + v].values[tr] ** 2).sum())
    d = c["rules"]["climatology"] + rho * X["a_" + v].values
    if len(tr) > 20000: tr = np.sort(rng.choice(tr, 20000, replace=False))
    pr, _ = jw.fit_predict(kind, X.iloc[tr], (c["y"] - d)[tr], X.iloc[te])
    return 1 - np.mean(np.abs(c["y"][te] - (d[te] + pr))) / np.mean(np.abs(c["y"][te] - d[te]))
rs = pd.DataFrame({h: {v: random_split(v, h) for v in jw.VARS} for h in [6, 24, 72]})
ts = pd.DataFrame({h: {v: gain(jw.run_cell(SC, v, h, kinds=("lgbm",), n_train=12000 if SMOKE else 20000)) for v in jw.VARS} for h in [6, 24, 72]})
infl = (rs - ts) * 100
fig, ax = plt.subplots(figsize=(8.6, 3.8)); sns.heatmap(infl, annot=True, fmt=".1f", cmap="Reds", ax=ax, cbar_kws={"label": "points of skill added by the shortcut"}); ax.set_xlabel("hours ahead"); ax.set_title("What a random split adds to the trees' gain")
mx = infl.stack().idxmax()
rep.fig(fig, "random_split_trees", f"A random split lifts temperature at 24 hours from {100*ts.loc['T',24]:.1f}% to {100*rs.loc['T',24]:.1f}% ({infl.loc['T',24]:+.1f} points). The largest inflation is {infl.stack().max():.1f} points ({mx[0]} at {mx[1]} hours). Ridge in notebook 02 showed {rep.res['random split inflation, T 24h (points)']:+.1f} points for temperature at 24 hours, so the leak only pays off for a model that can memorise.", "3. Leaks")
rep.result("random split inflation trees, T 24h (points)", round(float(infl.loc["T", 24]), 2)); rep.result("random split inflation trees, max (points)", round(float(infl.stack().max()), 2))

# %% [markdown]
# ## 4. Where does the gain come from?

# %%
def groups(v, cols):
    own = [c for c in cols if c == v or c.startswith(v + "_d") or c in (f"a_{v}", "clim_target")]
    cal = [c for c in cols if c in ("hod_s", "hod_c", "doy_s", "doy_c")]
    wind = [c for c in cols if c in ("u", "v", "rain1h", "gust")]
    other = [c for c in cols if c not in own + cal + wind]
    return {"own history": own, "other five variables": other, "calendar": cal, "wind and rain": wind}
own_only = {}
with stage("own only", 150):
    for v in jw.VARS:
        cols = list(B.columns) + ["clim_target"] + ["a_" + x for x in jw.VARS]; g = groups(v, cols)
        o_all = jw.run_cell(SC, v, 24, kinds=("lgbm",), n_train=12000 if SMOKE else 20000)
        o_own = jw.run_cell(SC, v, 24, kinds=("lgbm",), cols=g["own history"] + g["calendar"], n_train=12000 if SMOKE else 20000)
        own_only[v] = (gain(o_all), gain(o_own))
OO = pd.DataFrame(own_only, index=["all features", "own history + calendar"]).T
fig, ax = plt.subplots(figsize=(7.8, 3.9)); (OO * 100).plot.bar(ax=ax, color=["#4c78a8", "#f58518"]); ax.set_ylabel("gain over damped rule at 24 h (%)"); ax.tick_params(axis="x", rotation=0); ax.axhline(0, color="k", lw=.8); ax.set_title("Is the variable's own past enough?")
lost = (1 - OO.iloc[:, 1] / OO.iloc[:, 0]) * 100
rep.fig(fig, "own_history_only", f"Trees that see only the variable's own history and the calendar keep {100-lost['T']:.0f}% of the temperature gain at 24 hours, {100-lost['p']:.0f}% for pressure, {100-lost['wv']:.0f}% for wind speed and {100-lost['SWDR']:.0f}% for sunlight. Removing the other five variables, wind and rain costs the most for {lost.idxmax()} ({lost.max():.0f}% of its gain).", "4. Where the gain comes from")

# %%
perm = {}
rng = np.random.default_rng(0)
for (v, h) in [("T", 24), ("p", 24), ("wv", 6), ("SWDR", 6)]:
    o, models, c, tr_idx, te_idx = jw.run_cell(SC, v, h, kinds=("lgbm",), keep_models=True, n_train=12000 if SMOKE else 20000)
    m = models["lgbm"]; X = c["X"].iloc[te_idx]; y = c["y"][te_idx]; base = c["rules"]["damped"][te_idx]
    def sk(Xp): return 1 - np.mean(np.abs(y - (base + m.predict(Xp)))) / np.mean(np.abs(y - base))
    s0 = sk(X); g = groups(v, list(X.columns)); perm[(v, h)] = {}
    for name, cols in g.items():
        loss = []
        for r in range(2):
            Xp = X.copy(); ix = rng.permutation(len(Xp)); Xp[cols] = X[cols].values[ix]; loss.append(s0 - sk(Xp))
        perm[(v, h)][name] = float(np.mean(loss))
PI = pd.DataFrame(perm)
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True)
for ax, k in zip(axs, PI.columns): (PI[k] * 100).plot.barh(ax=ax, color="#4c78a8"); ax.set_title(f"{k[0]}, {k[1]} h", fontsize=10); ax.set_xlabel("skill lost when shuffled (points)")
rep.fig(fig, "group_permutation", "Skill lost (in percentage points of gain over the damped rule) when a feature group is shuffled: " + "; ".join(f"{k[0]} {k[1]} h: top group is {PI[k].idxmax()} ({100*PI[k].max():.1f})" for k in PI.columns) + ".", "4. Where the gain comes from")

# %% [markdown]
# ## 5. Verdicts

# %%
d1 = dC[("T", 24)]; verdict("D1", abs(d1) < 1, f"tuned settings change the fold C gain for temperature at 24 h by {d1:+.2f} points (needed under 1).")
d2 = 100 * (HS.loc[("T", 24, 8)] - HS.loc[("T", 24, 1)]); verdict("D2", d2 >= 1, f"8 years against 1 year: {d2:+.2f} points.")
d3 = infl.loc["T", 24]; verdict("D3", d3 >= 3, f"random split adds {d3:+.2f} points for temperature at 24 h (needed 3).")
d4 = lost["T"]; verdict("D4", d4 >= 50, f"trees with only own history and calendar lose {d4:.0f}% of the 24-hour temperature gain (needed 50%).")
d5 = spread[("T", 24)]; verdict("D5", d5 < .5, f"seed standard deviation is {d5:.2f} points (needed under 0.5).")
d6 = SS.loc[("T", 24, 5000)] / SS.loc[("T", 24, 40000)]; verdict("D6", d6 >= .9, f"5,000 rows reach {100*d6:.0f}% of the 40,000-row gain (needed 90%).")
okd = {"D1": abs(d1) < 1, "D2": d2 >= 1, "D3": d3 >= 3, "D4": d4 >= 50, "D5": d5 < .5, "D6": d6 >= .9}
rep.result("notebook 04 guesses confirmed", f"{sum(okd.values())} of 6 ({', '.join(k for k, v in okd.items() if not v) or 'none'} rejected)")
print(okd)
