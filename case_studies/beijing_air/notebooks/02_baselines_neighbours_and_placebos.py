# %% [markdown]
# # Beijing air, part 2: simple rules, neighbours, and the placebo tests
#
# Part 1 showed that wind really does carry changes from one station to the next (the compass check). This notebook asks the practical question: **does that make a better forecast?**
#
# **The experiment in one picture.** Take the same boosted-tree model and give it more and more columns:
# 1. `own`: the station's own past readings, its weather, and the clock.
# 2. `city`: plus the plain average of the other 11 stations right now (no wind used at all).
# 3. `any`: plus the average of all other stations weighted by closeness only.
# 4. `up`: plus the average of the stations upwind right now, weighted by how well the wind lines them up and by closeness.
# 5. **Placebos that must NOT help if wind transport is the reason:** `down` (same recipe with the wind turned round, so it picks the downwind stations) and `shuf` (the upwind recipe, but with the station positions shuffled so the geometry is wrong).
# 6. `arr`: a horizon-aware upwind feature that looks at the station about `wind speed x hours ahead` kilometres upwind, because that is the air that will be overhead when the forecast comes due, with its own `arrdn` and `arrsh` placebos.
# If `up` beats `down` and `shuf`, the wind direction carries real information. If `city` already gets all the gain, the neighbours only help because the whole city moves together.
#
# **How scoring works.** Three folds (see part 0): each fold trains on everything older than 7 days before its six-month block and scores that block. Errors are reported in ug/m3 (MAE: the average size of the miss) and on the log scale (`mae_log`: roughly the average percentage miss, which is fairer between clean and dirty hours). The final exam year is not touched here.
#
# **Words used here**
# * **Horizon**: how many hours ahead we forecast (1, 3, 6, 12, 24).
# * **Persistence**: the simplest rule, "it will be what it is now".
# * **Placebo**: a copy of the treatment that should do nothing if the theory is right. If it also helps, the theory is not what is making the gain.
# * **Boosted trees (LightGBM)**: many small decision trees added one after another, each correcting the last. It is trained on every 4th hour, because neighbouring hours are nearly copies of each other, and it learns the change from the current level (so a model that knows nothing just says 'no change').
# * **PR-AUC**: for alarms, the area under the precision-recall curve. Precision is the share of alarms that were right, recall the share of real events caught.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score
from reportkit import Report, stage
import bj
from notes import verdict
pd.set_option("display.width", 170, "display.max_columns", 30)
sns.set_palette("deep")
rep = Report(bj.OUT_DIR)
D = bj.load(); S = bj.STATIONS
with stage("features", 120):
    df = bj.build_all(D)
HZ = bj.HORIZONS; FO = bj.FOLDS; STRIDE = bj.knob(4, 12)
print(df.shape, f"{df.memory_usage().sum()/1e6:.0f} MB")

ROWS = []
def run(h, g, stride=STRIDE, folds=FO, keep=False, model=None, cols=None):
    """Fit group g at horizon h on each fold; append results; optionally return per-fold predictions."""
    out = []
    for f, val in enumerate(folds):
        m, vak, y, p = bj.fit_predict(df, D, h, cols or bj.GROUPS[g], val, stride, model=model() if model else None)
        sc = bj.score(y, p); ROWS.append(dict(h=h, group=g, fold=f + 1, n=len(y), **sc))
        if keep: out.append((vak, y, p))
    return out
def table(): return pd.DataFrame(ROWS)

# %% [markdown]
# ## 1. The simple rules first
# **Guess B1 (written before the test):** at 1 hour ahead persistence is very hard to beat (the boosted model improves it by under 20%); at 24 hours ahead persistence is poor and the boosted model improves it by more than 25%.

# %%
def rule_scores():
    Lm = np.log1p(D["PM2.5"]); out = []
    for h in HZ:
        y = bj.target(D, df, h)
        yest = df.pm.values if h == 24 else bj.lag(Lm, 24 - h).reshape(-1)          # the reading at the same clock hour as the target, one day earlier
        cand = {"persistence (now)": df.pm.values, "same hour yesterday": yest, "average of last 24 h": df.pm_m24.values}
        for f, val in enumerate(FO):
            _, va = bj.masks(D, df, h, val); va = va & np.isfinite(y)
            for nm, p in cand.items():
                ok = va & np.isfinite(p); out.append(dict(h=h, group=nm, fold=f + 1, n=int(ok.sum()), **bj.score(y[ok], p[ok])))
    return out
ROWS += rule_scores()
for h in HZ: run(h, "own")
R = table(); base = R.groupby(["h", "group"])[["mae", "mae_log"]].mean().reset_index()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
for nm, g in base.groupby("group"):
    if nm in ("persistence (now)", "same hour yesterday", "average of last 24 h", "own"):
        for a, c in zip(ax, ["mae", "mae_log"]): a.plot(g.h, g[c], marker="o", label="boosted trees, own columns" if nm == "own" else nm)
ax[0].set_ylabel("average miss (ug/m3)"); ax[1].set_ylabel("average miss on the log scale"); [a.set_xlabel("hours ahead") for a in ax]; ax[0].legend(fontsize=8); fig.suptitle("Simple rules against boosted trees (mean of 3 folds)")
bp = base.pivot(index="h", columns="group", values="mae"); gain = (1 - bp["own"] / bp["persistence (now)"]) * 100
rep.fig(fig, "baselines_by_horizon", f"Persistence misses by {bp.loc[1,'persistence (now)']:.1f} ug/m3 at 1 hour and {bp.loc[24,'persistence (now)']:.1f} at 24 hours; boosted trees on the station's own columns improve on it by {gain[1]:.0f}% at 1 hour, {gain[6]:.0f}% at 6 hours and {gain[24]:.0f}% at 24 hours.", "1. Simple rules")
verdict("B1", gain[1] < 20 and gain[24] > 25, f"gain over persistence is {gain[1]:.0f}% at 1 h and {gain[24]:.0f}% at 24 h.")
rep.result("dev MAE persistence 1h (ug/m3)", round(float(bp.loc[1, "persistence (now)"]), 2)); rep.result("dev MAE persistence 24h (ug/m3)", round(float(bp.loc[24, "persistence (now)"]), 2))
rep.result("dev MAE boosted own 1h (ug/m3)", round(float(bp.loc[1, "own"]), 2)); rep.result("dev MAE boosted own 24h (ug/m3)", round(float(bp.loc[24, "own"]), 2))

# %%
pf = R[R.group.isin(["persistence (now)", "own"])].pivot_table(index=["h", "fold"], columns="group", values="mae").reset_index()
pf["gain"] = (1 - pf.own / pf["persistence (now)"]) * 100
fig, ax = plt.subplots(figsize=(7.5, 3.8)); sns.barplot(data=pf, x="h", y="gain", hue="fold", ax=ax, palette="Blues"); ax.set_xlabel("hours ahead"); ax.set_ylabel("improvement over persistence (%)"); ax.set_title("Boosted trees over persistence, each fold")
rep.fig(fig, "gain_by_fold", f"The improvement over persistence at 24 hours runs from {pf[pf.h==24].gain.min():.0f}% to {pf[pf.h==24].gain.max():.0f}% across the three folds, and at 1 hour from {pf[pf.h==1].gain.min():.0f}% to {pf[pf.h==1].gain.max():.0f}%; {'the sign never flips' if (pf.gain>0).all() or (pf.gain<0).all() else 'the sign changes between folds'}, and the size depends on the season being scored.", "1. Simple rules")

# %% [markdown]
# ## 2. How much a random split would flatter the score
# Many public notebooks shuffle all rows and hold out 20%. Neighbouring hours are nearly copies of each other, so a shuffled test row has its previous and next hour sitting in the training data. I measure that leak: train on a random 80% of all development rows and score the other 20%, but only on the same hours the time-ordered folds score, so the two numbers describe the same weather.
# **Guess B2:** the random split shows a clearly smaller error than the time-ordered scheme, by more than 15% at 6 hours ahead.

# %%
def random_split(h, g, seed=0):
    y = bj.target(D, df, h); t = D["t"].values[df.ti.values]
    inb = np.zeros(len(df), bool)
    for a, b in FO: inb |= (t >= np.datetime64(pd.Timestamp(a))) & (t <= np.datetime64(pd.Timestamp(b)))
    dev = (t <= np.datetime64(pd.Timestamp(FO[-1][1]))) & np.isfinite(y) & (df.ti.values >= 24)
    rng = np.random.default_rng(seed); r = rng.random(len(df))
    tr = dev & (r < .8) & (df.ti.values % STRIDE == 0); te = dev & (r >= .8) & inb
    a = df.anchor.values; m = bj.lgbm(); m.fit(df.loc[tr, bj.GROUPS[g]].to_numpy(np.float32), y[tr] - a[tr]); p = a[te] + m.predict(df.loc[te, bj.GROUPS[g]].to_numpy(np.float32))
    return bj.score(y[te], p)
rs = []
for h in (1, 6, 24):
    for g in ("own", "city+up"):
        run(h, g) if not ((table().h == h) & (table().group == g)).any() else None
        tm = table().query("h==@h and group==@g")[["mae", "mae_log"]].mean()
        rr = random_split(h, g); rs.append(dict(h=h, group=g, time_mae=tm.mae, random_mae=rr["mae"], time_log=tm.mae_log, random_log=rr["mae_log"]))
rs = pd.DataFrame(rs); rs["inflation_%"] = (1 - rs.random_log / rs.time_log) * 100
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(len(rs)); ax.bar(x - .2, rs.time_log, .4, label="time-ordered folds", color="#4c78a8"); ax.bar(x + .2, rs.random_log, .4, label="random 80/20 split", color="#e15759")
ax.set_xticks(x); ax.set_xticklabels([f"{h} h\n{g}" for h, g in zip(rs.h, rs.group)], fontsize=8); ax.set_ylabel("average miss on the log scale"); ax.legend(); ax.set_title("The same model scored two ways")
r6 = rs[(rs.h == 6) & (rs.group == "own")]["inflation_%"].iloc[0]
rep.fig(fig, "random_split_inflation", f"On the same hours, a random split reports an error {rs['inflation_%'].min():.0f}% to {rs['inflation_%'].max():.0f}% smaller than the honest time-ordered scheme (6 hours ahead, own columns: {r6:.0f}% smaller). The flattery is largest at {int(rs.loc[rs['inflation_%'].idxmax(),'h'])} hours ahead and smallest at {int(rs.loc[rs['inflation_%'].idxmin(),'h'])} hours ahead.", "2. The random-split mistake")
verdict("B2", r6 > 15, f"the random split flatters the 6-hour own-column model by {r6:.0f}% (needed more than 15%).")
rep.result("random split flatters 6h own-column error (%)", round(float(r6), 1)); rep.result("random split flatters error, largest case (%)", round(float(rs['inflation_%'].max()), 1))
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar([f"{h} h" for h in rs[rs.group == "own"].h], rs[rs.group == "own"]["inflation_%"], color="#e15759"); ax.set_ylabel("random split looks this % better"); ax.set_xlabel("horizon")
rep.fig(fig, "random_split_by_horizon", f"With own columns the random split flatters the error by {rs[(rs.group=='own')&(rs.h==1)]['inflation_%'].iloc[0]:.0f}% at 1 hour, {rs[(rs.group=='own')&(rs.h==6)]['inflation_%'].iloc[0]:.0f}% at 6 hours and {rs[(rs.group=='own')&(rs.h==24)]['inflation_%'].iloc[0]:.0f}% at 24 hours.", "2. The random-split mistake")

# %% [markdown]
# ## 3. The neighbour ladder (the main experiment)
# **Guess N1:** adding the city-wide average (`city`) cuts the 6-hour error by at least 3% against `own`.
# **Guess N2:** the upwind feature `up` beats `down` and `shuf` at every horizon from 1 to 12 hours (smaller error in the fold average).
# **Guess N3:** wind weighting adds something on top of closeness only: `up` beats `any` at 3 and 6 hours.

# %%
t0 = time.time()
for h in HZ:
    for g in ["city", "any", "up", "down", "shuf", "city+up"]: run(h, g)
print(f"ladder done in {time.time()-t0:.0f}s")
R = table(); lad = R[R.group.isin(["own", "city", "any", "up", "down", "shuf", "city+up"])].groupby(["h", "group"]).mae_log.mean().unstack()
order = ["own", "city", "any", "up", "down", "shuf", "city+up"]
fig, ax = plt.subplots(figsize=(9, 4)); f6 = R[(R.h == 6) & R.group.isin(order)]
sns.barplot(data=f6, x="group", y="mae_log", order=order, ax=ax, color="#9ecae9", errorbar=None); sns.stripplot(data=f6, x="group", y="mae_log", order=order, ax=ax, color="k", size=4)
ax.set_ylim(f6.mae_log.min() * .9, f6.mae_log.max() * 1.03); ax.set_xlabel("columns given to the model"); ax.set_ylabel("average miss, log scale (bars = mean, dots = folds)"); ax.set_title("6 hours ahead")
g6 = (1 - lad.loc[6] / lad.loc[6, "own"]) * 100
rep.fig(fig, "ladder_6h", f"At 6 hours ahead the error drops {g6['city']:.1f}% with the city average, {g6['any']:.1f}% with closeness-only weighting, {g6['up']:.1f}% with the upwind feature, {g6['down']:.1f}% with the downwind placebo and {g6['shuf']:.1f}% with the shuffled-map placebo; the best of all is city plus upwind ({g6['city+up']:.1f}%).", "3. The neighbour ladder")
gains = (1 - lad.div(lad["own"], axis=0)) * 100
fig, ax = plt.subplots(figsize=(8.5, 4.2))
for g in ["city", "any", "up", "down", "shuf", "city+up"]: ax.plot(gains.index, gains[g], marker="o", label=g, ls="--" if g in ("down", "shuf") else "-")
ax.set_xlabel("hours ahead"); ax.set_ylabel("error cut against own columns (%)"); ax.legend(fontsize=8, ncol=2); ax.set_title("What neighbours add, by horizon (dashed = placebos)")
rep.fig(fig, "ladder_by_horizon", f"Neighbour information cuts the error most at 1 to 3 hours ahead (up to {gains.loc[[1,3]].max().max():.1f}%) and fades with the horizon; at 24 hours the best group changes the error by only {gains.loc[24].max():+.1f}% to {gains.loc[24].min():+.1f}%.", "3. The neighbour ladder")
n1 = gains.loc[6, "city"] >= 3; n2 = all(lad.loc[h, "up"] < lad.loc[h, "down"] and lad.loc[h, "up"] < lad.loc[h, "shuf"] for h in (1, 3, 6, 12)); n3 = all(lad.loc[h, "up"] < lad.loc[h, "any"] for h in (3, 6))
verdict("N1", n1, f"city-average cuts the 6-hour error by {gains.loc[6,'city']:.1f}% (needed 3%).")
verdict("N2", n2, "up vs down vs shuf, mean of folds: " + "; ".join(f"{h} h: {lad.loc[h,'up']:.4f} / {lad.loc[h,'down']:.4f} / {lad.loc[h,'shuf']:.4f}" for h in (1, 3, 6, 12)) + ".")
verdict("N3", n3, f"up vs any at 3 h: {lad.loc[3,'up']:.4f} vs {lad.loc[3,'any']:.4f}; at 6 h: {lad.loc[6,'up']:.4f} vs {lad.loc[6,'any']:.4f}.")
for h in (1, 3, 6): rep.result(f"dev error cut by city average, {h}h (%)", round(float(gains.loc[h, "city"]), 2)); rep.result(f"dev error cut by upwind, {h}h (%)", round(float(gains.loc[h, "up"]), 2)); rep.result(f"dev error cut by downwind placebo, {h}h (%)", round(float(gains.loc[h, "down"]), 2))

# %%
edge = pd.DataFrame({"closeness-only minus upwind": lad["any"] - lad["up"], "downwind placebo minus upwind": lad["down"] - lad["up"], "shuffled-map placebo minus upwind": lad["shuf"] - lad["up"]})
fig, ax = plt.subplots(figsize=(9, 4)); edge.plot.bar(ax=ax, rot=0, color=["#59a14f", "#e15759", "#f28e2b"]); ax.axhline(0, color="k", lw=.8); ax.set_xlabel("hours ahead"); ax.set_ylabel("difference in average log-scale miss (positive = upwind is better)"); ax.legend(fontsize=8); ax.set_title("What the wind direction adds")
rep.fig(fig, "wind_edge", f"The upwind feature beats the downwind placebo by {edge['downwind placebo minus upwind'].loc[[1,3,6]].mean():.4f} and the shuffled-map placebo by {edge['shuffled-map placebo minus upwind'].loc[[1,3,6]].mean():.4f} on average at 1 to 6 hours, but against closeness-only weighting the difference is {edge['closeness-only minus upwind'].loc[[1,3,6]].mean():+.4f}: wind direction helps against wrong directions and adds little over simply averaging nearby stations.", "3. The neighbour ladder")
fd = R[R.group.isin(["up", "down", "shuf", "any"])].pivot_table(index=["h", "fold"], columns="group", values="mae_log").reset_index()
fd["up_beats_down"] = fd.up < fd.down; fd["up_beats_shuf"] = fd.up < fd.shuf; fd["up_beats_any"] = fd.up < fd["any"]
cnt = fd.groupby("h")[["up_beats_down", "up_beats_shuf", "up_beats_any"]].sum()
fig, ax = plt.subplots(figsize=(7.5, 3.8)); cnt.plot.bar(ax=ax, rot=0, color=["#e15759", "#f28e2b", "#59a14f"]); ax.set_ylabel("folds (of 3) where upwind has the smaller error"); ax.set_xlabel("hours ahead"); ax.set_ylim(0, 3.4); ax.legend(["beats downwind placebo", "beats shuffled map", "beats closeness-only"], fontsize=8)
rep.fig(fig, "fold_wins", f"Fold by fold, the upwind feature beats the downwind placebo in {int(cnt.up_beats_down.sum())} of {3*len(cnt)} horizon-fold cells, the shuffled map in {int(cnt.up_beats_shuf.sum())} and closeness-only weighting in {int(cnt.up_beats_any.sum())}.", "3. The neighbour ladder")
rep.result("upwind beats downwind placebo (cells of 15)", int(cnt.up_beats_down.sum())); rep.result("upwind beats shuffled map (cells of 15)", int(cnt.up_beats_shuf.sum())); rep.result("upwind beats closeness-only (cells of 15)", int(cnt.up_beats_any.sum()))

# %% [markdown]
# ## 4. The horizon-aware version
# Air that is `speed x h` kilometres upwind now will be over the target in h hours. So for horizon h the `arr` feature puts its weight on the station near that distance. At 3 m/s and 3 hours that is about 32 km, inside the network; at 6 hours it is 65 km, near the edge, so only 1, 3 and 6 hours are tested.
# **Guess A1:** `arr` beats `arrdn` and `arrsh` at 1, 3 and 6 hours (fold averages).

# %%
for h in (1, 3, 6):
    bj.add_arrival(df, D, h)
    for g in ["arr", "arrdn", "arrsh", "city+arr"]: run(h, g)
R = table(); ar = R[R.group.isin(["own", "arr", "arrdn", "arrsh", "city", "city+arr"]) & R.h.isin([1, 3, 6])].groupby(["h", "group"]).mae_log.mean().unstack()
fig, ax = plt.subplots(figsize=(8.5, 4)); (1 - ar.div(ar["own"], axis=0)).mul(100)[["city", "arr", "arrdn", "arrsh", "city+arr"]].plot.bar(ax=ax, rot=0); ax.set_ylabel("error cut against own columns (%)"); ax.set_xlabel("hours ahead"); ax.legend(["city average", "arrival upwind", "arrival downwind (placebo)", "arrival shuffled map (placebo)", "city + arrival"], fontsize=7); ax.set_title("Horizon-aware upwind feature and its placebos")
a1 = all(ar.loc[h, "arr"] < ar.loc[h, "arrdn"] and ar.loc[h, "arr"] < ar.loc[h, "arrsh"] for h in (1, 3, 6))
rep.fig(fig, "arrival_vs_placebos", f"The arrival feature cuts the error {(1-ar.loc[1,'arr']/ar.loc[1,'own'])*100:.1f}%, {(1-ar.loc[3,'arr']/ar.loc[3,'own'])*100:.1f}% and {(1-ar.loc[6,'arr']/ar.loc[6,'own'])*100:.1f}% at 1, 3 and 6 hours, while its downwind placebo cuts {(1-ar.loc[1,'arrdn']/ar.loc[1,'own'])*100:.1f}%, {(1-ar.loc[3,'arrdn']/ar.loc[3,'own'])*100:.1f}%, {(1-ar.loc[6,'arrdn']/ar.loc[6,'own'])*100:.1f}%; the city average alone gives {(1-ar.loc[3,'city']/ar.loc[3,'own'])*100:.1f}% at 3 hours.", "4. The horizon-aware version")
verdict("A1", a1, "arrival vs downwind vs shuffled map (mean log-scale miss): " + "; ".join(f"{h} h: {ar.loc[h,'arr']:.4f} / {ar.loc[h,'arrdn']:.4f} / {ar.loc[h,'arrsh']:.4f}" for h in (1, 3, 6)) + ".")
rep.result("dev error cut by arrival feature, 3h (%)", round(float((1 - ar.loc[3, "arr"] / ar.loc[3, "own"]) * 100), 2)); rep.result("dev error cut by arrival downwind placebo, 3h (%)", round(float((1 - ar.loc[3, "arrdn"] / ar.loc[3, "own"]) * 100), 2))

# %% [markdown]
# ## 5. Tuning, on the development folds only
# I tune two things: how far the wind weights reach (the `radius` in km and the sharpness `power` of the alignment), and the size of the boosted model. Both on 3-hour-ahead errors, fold average. **Decision:** the study's question is what wind selectivity adds, so the main `up` feature keeps the default (25 km, power 2) even if a wider, flatter setting is slightly more accurate; the grid shows the price of that choice.

# %%
grid = []
for Rk in (10, 25, 50, 100):
    for pw in (1, 2, 4):
        cols_ = {}
        for tag, mode in (("u", "up"), ("d", "down")):
            F = bj.neighbour_frame(D, tag, mode, Rk, power=pw)
            for k, v in F.items(): df["t_" + k] = v.reshape(-1)
            cols_[tag] = bj.OWN + [f"t_{tag}_{x}" for x in ("mean", "trend3", "gap", "w")]
        r = {tag: np.mean([bj.score(*bj.fit_predict(df, D, 3, c, val, STRIDE)[2:])["mae_log"] for val in FO]) for tag, c in cols_.items()}
        grid.append((Rk, pw, r["u"], r["d"] - r["u"]))
G = pd.DataFrame(grid, columns=["radius_km", "power", "mae_log", "edge"])
gr = G.pivot(index="power", columns="radius_km", values="mae_log"); ge = G.pivot(index="power", columns="radius_km", values="edge")
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8)); sns.heatmap(gr, annot=True, fmt=".4f", cmap="viridis_r", ax=ax[0], cbar_kws={"label": "log-scale miss"}); ax[0].set_title("Upwind feature error (lower is better)")
sns.heatmap(ge, annot=True, fmt=".4f", cmap="viridis", ax=ax[1], cbar_kws={"label": "downwind error minus upwind error"}); ax[1].set_title("Edge over the downwind placebo (higher is better)")
bestR, bestP = gr.stack().idxmin()[1], gr.stack().idxmin()[0]; eR, eP = ge.stack().idxmax()[1], ge.stack().idxmax()[0]
rep.fig(fig, f"radius_power_grid", f"The lowest error is at radius {bestR} km with power {bestP} ({gr.stack().min():.4f}), but the biggest edge over the downwind placebo ({ge.stack().max():.4f}) is at radius {eR} km with power {eP}. The default (25 km, power 2) has error {gr.loc[2,25]:.4f}, {100*(gr.loc[2,25]/gr.stack().min()-1):.1f}% above the best, and an edge of {ge.loc[2,25]:.4f}. The most accurate setting is the least wind-selective one, which is already a hint that the plain neighbour average does most of the work.", "5. Tuning")
rep.result("best upwind radius for error (km)", int(bestR)); rep.result("best upwind power for error", int(bestP)); rep.result("default upwind setting error above best (%)", round(float(100 * (gr.loc[2, 25] / gr.stack().min() - 1)), 2))
tune = []
cols = bj.GROUPS["city+up"]
for n in (60, 150, 300):
    for lv in (7, 15, 31):
        r = [bj.score(*bj.fit_predict(df, D, 6, cols, val, STRIDE, model=bj.lgbm(n=n, leaves=lv))[2:])["mae_log"] for val in FO]; tune.append((n, lv, np.mean(r)))
tu = pd.DataFrame(tune, columns=["trees", "leaves", "mae_log"]).pivot(index="leaves", columns="trees", values="mae_log")
fig, ax = plt.subplots(figsize=(6, 3.6)); sns.heatmap(tu, annot=True, fmt=".4f", cmap="viridis_r", ax=ax); ax.set_title("Model size (6 h ahead, city + upwind)")
bt = tu.stack().idxmin()
rep.fig(fig, "model_size_grid", f"The best size is {bt[1]} trees with {bt[0]} leaves ({tu.stack().min():.4f}); going from the smallest to the default (150 trees, 15 leaves) changes the error by {100*(tu.loc[7,60]/tu.loc[15,150]-1):+.1f}%, and the default is within {100*(tu.loc[15,150]/tu.stack().min()-1):.2f}% of the best, so I keep the default.", "5. Tuning")
rep.result("best trees", int(bt[1])); rep.result("best leaves", int(bt[0]))

# %% [markdown]
# ## 6. Where the gain lives (development folds, 3 hours ahead)
# **Guess W1:** the upwind feature helps most when the wind is strong (4 m/s or more) and least when the air is nearly calm: the gain over `own` in the strong-wind bin is at least twice the gain in the under-1-m/s bin.

# %%
keep = {}
for g in ("own", "city", "any", "up", "city+up"): keep[g] = run(3, g, keep=True)
def pooled(g):
    return np.concatenate([np.flatnonzero(v) for v, _, _ in keep[g]]), np.concatenate([y for _, y, _ in keep[g]]), np.concatenate([p for _, _, p in keep[g]])
idx, yy, _ = pooled("own"); P = {g: pooled(g)[2] for g in keep}
ws = df.wspm.values[idx]; si = df.si.values[idx]; month = D["t"].values[df.ti.values[idx]].astype("datetime64[M]").astype(int) % 12 + 1
E = {g: np.abs(yy - P[g]) for g in P}
bins = [0, 1, 2, 4, 20]; lb = ["under 1", "1 to 2", "2 to 4", "4 and over"]; wb = pd.cut(ws, bins, labels=lb, right=False)
tabw = pd.DataFrame({g: pd.Series(E["own"] - E[g]).groupby(wb, observed=False).mean() / pd.Series(E["own"]).groupby(wb, observed=False).mean() * 100 for g in ("city", "any", "up", "city+up")})
fig, ax = plt.subplots(figsize=(8.5, 4)); tabw.plot.bar(ax=ax, rot=0); ax.set_xlabel("wind speed at the target (m/s)"); ax.set_ylabel("error cut against own columns (%)"); ax.set_title("Neighbour gain by wind strength (3 h ahead)")
rep.fig(fig, "gain_by_wind_speed", f"The upwind feature cuts the error {tabw.loc['under 1','up']:.1f}% in near-calm air and {tabw.loc['4 and over','up']:.1f}% when the wind is 4 m/s or more; the plain city average cuts {tabw.loc['under 1','city']:.1f}% and {tabw.loc['4 and over','city']:.1f}% in the same bins.", "6. Where the gain lives")
verdict("W1", tabw.loc["4 and over", "up"] >= 2 * tabw.loc["under 1", "up"], f"strong-wind gain {tabw.loc['4 and over','up']:.1f}% against {tabw.loc['under 1','up']:.1f}% in calm air (needed at least 2 times).")
rep.result("upwind gain in strong wind (%)", round(float(tabw.loc["4 and over", "up"]), 2)); rep.result("upwind gain in calm air (%)", round(float(tabw.loc["under 1", "up"]), 2))
st = pd.DataFrame({g: pd.Series(E["own"] - E[g]).groupby(si).mean() / pd.Series(E["own"]).groupby(si).mean() * 100 for g in ("city", "up")}); st.index = S
fig, ax = plt.subplots(figsize=(9, 4)); st.plot.bar(ax=ax, rot=45); ax.set_ylabel("error cut against own columns (%)"); ax.set_title("Neighbour gain by station (3 h ahead)")
rep.fig(fig, "gain_by_station", f"The upwind feature helps {st.up.idxmax()} most ({st.up.max():.1f}%) and {st.up.idxmin()} least ({st.up.min():.1f}%); the city average helps {st.city.idxmax()} most ({st.city.max():.1f}%).", "6. Where the gain lives")
seas = pd.Series(np.select([np.isin(month, [12, 1, 2]), np.isin(month, [3, 4, 5]), np.isin(month, [6, 7, 8])], ["winter", "spring", "summer"], "autumn"))
ss = pd.DataFrame({g: pd.Series(E["own"] - E[g]).groupby(seas).mean() / pd.Series(E["own"]).groupby(seas).mean() * 100 for g in ("city", "up", "city+up")}).reindex(["winter", "spring", "summer", "autumn"])
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ss.plot.bar(ax=ax, rot=0); ax.set_ylabel("error cut against own columns (%)"); ax.set_title("Neighbour gain by season (3 h ahead)")
rep.fig(fig, "gain_by_season", f"The gain from the upwind feature is largest in {ss.up.idxmax()} ({ss.up.max():.1f}%) and smallest in {ss.up.idxmin()} ({ss.up.min():.1f}%).", "6. Where the gain lives")

# %% [markdown]
# ## 7. Is a boosted model needed? And how much history?
# **Guess L1:** a ridge regression (a straight-line model) on the same `city+up` columns is clearly worse than boosted trees (error at least 10% larger at 6 hours).

# %%
mk = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10))
lin = [np.mean([bj.score(*bj.fit_predict(df, D, 6, bj.GROUPS[g], val, STRIDE, model=mk())[2:])["mae_log"] for val in FO]) for g in ("own", "city+up")]
bo = [lad.loc[6, "own"], lad.loc[6, "city+up"]]
fig, ax = plt.subplots(figsize=(6.5, 3.8)); x = np.arange(2); ax.bar(x - .2, lin, .4, label="ridge (straight line)", color="#bab0ab"); ax.bar(x + .2, bo, .4, label="boosted trees", color="#4c78a8"); ax.set_xticks(x); ax.set_xticklabels(["own", "city + upwind"]); ax.set_ylabel("average miss, log scale"); ax.legend(); ax.set_title("6 hours ahead")
rep.fig(fig, "ridge_vs_trees", f"The straight-line model misses by {lin[0]:.3f} and {lin[1]:.3f} (own, city+upwind); boosted trees by {bo[0]:.3f} and {bo[1]:.3f}, which is {100*(lin[1]/bo[1]-1):.0f}% worse for the straight line with the neighbour columns. Both models gain from the neighbours ({100*(1-lin[1]/lin[0]):.1f}% for the line, {100*(1-bo[1]/bo[0]):.1f}% for trees).", "7. Model choice")
verdict("L1", lin[1] / bo[1] >= 1.10, f"ridge is {100*(lin[1]/bo[1]-1):.0f}% worse than trees at 6 h with the neighbour columns (needed 10%).")
rep.result("ridge worse than trees at 6h with neighbours (%)", round(float(100 * (lin[1] / bo[1] - 1)), 1))
sz = []
for months in (3, 6, 12, 18, 30):
    val = FO[2]; tr_start = pd.Timestamp(val[0]) - pd.Timedelta(days=7) - pd.DateOffset(months=months)
    t_ = D["t"].values[df.ti.values]; y = bj.target(D, df, 6); tr, va = bj.masks(D, df, 6, val, STRIDE); tr &= (t_ >= np.datetime64(tr_start)) & np.isfinite(y); va &= np.isfinite(y)
    a = df.anchor.values; m = bj.lgbm(); m.fit(df.loc[tr, bj.GROUPS["city+up"]].to_numpy(np.float32), y[tr] - a[tr]); sz.append((months, bj.score(y[va], a[va] + m.predict(df.loc[va, bj.GROUPS["city+up"]].to_numpy(np.float32)))["mae_log"]))
sz = pd.DataFrame(sz, columns=["months", "mae_log"])
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.plot(sz.months, sz.mae_log, marker="o"); ax.set_xlabel("months of training history before fold 3"); ax.set_ylabel("average miss, log scale"); ax.set_title("How much history does the model need?")
rep.fig(fig, "history_length", f"With 3 months of history the 6-hour miss is {sz.mae_log.iloc[0]:.3f}; with {sz.months.iloc[-1]} months it is {sz.mae_log.iloc[-1]:.3f} ({100*(1-sz.mae_log.iloc[-1]/sz.mae_log.iloc[0]):.0f}% lower), and the curve {'is still falling' if sz.mae_log.iloc[-1] < sz.mae_log.iloc[-2] - .002 else 'has flattened'} at the end.", "7. Model choice")

# %% [markdown]
# ## 8. Early warning: will a clean hour turn into a surge?
# A **surge label** for a station-hour: PM2.5 is under 75 now (clean), and it reaches 150 or more within the next 6 hours (1), or stays under 150 (0). Only clean station-hours are labelled. A classifier says how likely a surge is; I compare feature groups by PR-AUC (1 is perfect; a model that guesses scores about the share of surges).
# **Guess E1:** the `city+up` classifier has a higher PR-AUC than `own` in at least 2 of the 3 folds.

# %%
lab = bj.surge_label(D, 6).reshape(-1); res_e = []
for g in ("own", "city", "up", "down", "shuf", "city+up"):
    for f, val in enumerate(FO):
        tr, va = bj.masks(D, df, 6, val, STRIDE); trk = tr & np.isfinite(lab); vak = va & np.isfinite(lab)
        import lightgbm as lgb
        c = lgb.LGBMClassifier(n_estimators=150, num_leaves=15, learning_rate=.08, min_child_samples=50, subsample=.8, subsample_freq=1, colsample_bytree=.8, max_bin=63, n_jobs=1, random_state=bj.SEED, verbose=-1)
        c.fit(df.loc[trk, bj.GROUPS[g]].to_numpy(np.float32), lab[trk]); p = c.predict_proba(df.loc[vak, bj.GROUPS[g]].to_numpy(np.float32))[:, 1]
        res_e.append(dict(group=g, fold=f + 1, prauc=average_precision_score(lab[vak], p), rate=lab[vak].mean(), n=int(vak.sum())))
E_ = pd.DataFrame(res_e); em = E_.groupby("group").prauc.mean()
fig, ax = plt.subplots(figsize=(8, 4)); order = ["own", "city", "up", "down", "shuf", "city+up"]
sns.barplot(data=E_, x="group", y="prauc", order=order, errorbar=None, color="#9ecae9", ax=ax); sns.stripplot(data=E_, x="group", y="prauc", order=order, color="k", size=4, ax=ax); ax.axhline(E_.rate.mean(), color="#e15759", ls="--", label=f"guessing ({E_.rate.mean():.3f})"); ax.legend(); ax.set_ylabel("PR-AUC (dots = folds)"); ax.set_xlabel("columns given to the classifier"); ax.set_title("Surge alarm, 6 hours ahead")
rep.fig(fig, "surge_prauc", f"Surges are {100*E_.rate.mean():.1f}% of clean station-hours; PR-AUC is {em['own']:.3f} with own columns, {em['city']:.3f} with the city average, {em['up']:.3f} with upwind, {em['down']:.3f} with the downwind placebo, {em['shuf']:.3f} with the shuffled map and {em['city+up']:.3f} with city plus upwind.", "8. Early warning")
e1 = (E_[E_.group == "city+up"].prauc.values > E_[E_.group == "own"].prauc.values).sum() >= 2
verdict("E1", e1, f"city+up beats own in {(E_[E_.group=='city+up'].prauc.values > E_[E_.group=='own'].prauc.values).sum()} of 3 folds ({em['city+up']:.3f} against {em['own']:.3f}).")
rep.result("surge PR-AUC own (dev)", round(float(em["own"]), 3)); rep.result("surge PR-AUC city+up (dev)", round(float(em["city+up"]), 3)); rep.result("surge PR-AUC downwind placebo (dev)", round(float(em["down"]), 3)); rep.result("surge share of clean hours (%)", round(float(100 * E_.rate.mean()), 2))

# %% [markdown]
# ## 9. What the model uses
# Gain importance from one fitted model (fold 3, 6 hours ahead, city+up). This is a first look; part 3 repeats it on the exam with two other methods.

# %%
m, vak, y, p = bj.fit_predict(df, D, 6, bj.GROUPS["city+up"], FO[2], STRIDE, model=bj.lgbm(importance_type="gain"))
imp = pd.Series(m.feature_importances_, index=bj.GROUPS["city+up"]).sort_values(ascending=False); imp = imp / imp.sum() * 100
fig, ax = plt.subplots(figsize=(7, 5.2)); imp.head(14)[::-1].plot.barh(ax=ax, color="#4c78a8"); ax.set_xlabel("share of total gain (%)"); ax.set_title("Top columns, fold 3, 6 h ahead")
nb = imp[[c for c in imp.index if c.startswith(("city", "up_"))]].sum()
rep.fig(fig, "dev_importance", f"The top column is {imp.index[0]} ({imp.iloc[0]:.0f}% of the gain); the seven neighbour columns together hold {nb:.1f}% and the wind-aware ones (up_*) {imp[[c for c in imp.index if c.startswith('up_')]].sum():.1f}%.", "9. What the model uses")
rep.result("dev gain share of neighbour columns (%)", round(float(nb), 1))
R.to_csv(bj.OUT_DIR + "/reports/dev_results.csv", index=False)
print(rep.count(), "figures so far")
