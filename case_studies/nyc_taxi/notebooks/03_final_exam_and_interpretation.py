# %% [markdown]
# # NYC yellow taxis, part 3: the sealed exam week, errors on the map, and what the models learned
#
# Everything so far used the training weeks and the tune week. The **exam week** (the last 7 days in the data) has stayed sealed. In this notebook I refit every model on training plus tune weeks with the settings chosen in part 2, then open the exam week **one time** and score everything on it. No setting is changed after the numbers appear.
#
# **What I report**
# * Scores with **bootstrap ranges**: redraw the exam trips with replacement 200 times and rescore, so each number comes with a 95% range.
# * Where the model is wrong: by hour, by zone (on a real zone map and on a grid), by borough pair, and for under or over prediction.
# * Whether the likely range for duration is honest, and whether the tip and fare checks agree with part 2.
# * Interpretation by two different methods: **permutation importance** (shuffle one group of columns and see how much worse the model gets) and **SHAP** (each prediction split into a contribution per feature; I use LightGBM's built-in tree SHAP). Then **partial dependence** (the average prediction when one feature is set to each value), computed by hand.
#
# **Words I use**
# * **Bootstrap**: redraw the same number of trips at random with replacement, rescore, repeat. The spread of the repeated scores shows how much luck is in the number.
# * **Signed error**: predicted minus actual (as a share of actual). Positive means the model predicts too long (over prediction), negative means too short (under prediction).
# * **Paired difference**: the model's score minus the baseline's score on the same redraw, so luck in which trips were drawn cancels out.

# %%
import sys, pathlib, warnings, json, os, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D, features as F, zones as Z, models as M
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/nyc_smoke" if D.SMOKE else PROJ); SEED = 42
S1, S2, S3, S4, S5, S6, S7 = "1. Exam: duration", "2. Where the errors live", "3. Duration ranges", "4. Exam: tips", "5. Exam: fares", "6. Interpretation", "7. Summary"
N_FIT = int(os.environ.get("NYC_NFIT", "120000")); N_SHAP = 2000; B = 200; N_TREES = 200
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
pf_ = PROJ / "data" / ("params_smoke.json" if D.SMOKE else "params.json")
BEST = json.loads(pf_.read_text()) if pf_.exists() else {"num_leaves": 63, "min_child_samples": 40}
print("settings from part 2:", BEST)
with stage("build", 900): d, zt = F.build(exam=True)
_, polys = Z.load_zones(); zname = zt.set_index("id").zone
trn, ex = d[d.split != "exam"].reset_index(drop=True), d[d.split == "exam"].reset_index(drop=True)
assert ex.tpep_pickup_datetime.min() >= trn.tpep_pickup_datetime.max(), "exam must come after every training trip"
print(f"fit on {len(trn):,} trips up to {trn.tpep_pickup_datetime.max():%d %b %H:%M}; exam week holds {len(ex):,} trips from {ex.tpep_pickup_datetime.min():%d %b} to {ex.tpep_pickup_datetime.max():%d %b}")
rep.result("exam rows", len(ex)); rep.result("exam first day", str(ex.tpep_pickup_datetime.min().date())); rep.result("exam last day", str(ex.tpep_pickup_datetime.max().date()))
P = dict(n_estimators=N_TREES, **BEST)
def fitm(rows, feats, y="y_log", obj="regression", **kw): return M.lgbm(obj, **{**P, **kw}).fit(F.as_model_frame(rows, feats), rows[y])
def pr(m, rows, feats, **kw): return m.predict(F.as_model_frame(rows, feats), **kw)
fit_s = trn.sample(min(len(trn), N_FIT), random_state=SEED)
mae_min = lambda y, p: float(np.mean(np.abs(np.exp(p) - np.exp(y))))
mdape = lambda y, p: float(100 * np.median(np.abs(np.exp(p) - np.exp(y)) / np.exp(y)))
yx = ex.y_log.values

# %% [markdown]
# ## 1. Open the exam once: duration
# One cell fits everything on the training and tune weeks and predicts the exam week. Later cells only analyse these saved predictions.

# %%
EXAM = {}
t0 = time.time()
with stage("final fits and exam predictions", 1800):
    base = M.baselines()
    for name, b in base.items():
        b.fit(trn, trn.y_log.values); EXAM[name] = b.predict(ex)
    ll_c = M.LogLine("dist_c").fit(trn.dropna(subset=["dist_c"]), trn.dropna(subset=["dist_c"]).y_log.values); EXAM["line on log zone-centre miles (at booking)"] = ll_c.predict(ex.assign(dist_c=ex.dist_c.fillna(ex.dist_c.median())))
    ll_m = M.LogLine("trip_distance").fit(trn, trn.y_log.values); EXAM["line on log meter miles (after the ride)"] = ll_m.predict(ex)
    m_book = fitm(fit_s, F.BOOK); EXAM["trees at booking"] = pr(m_book, ex, F.BOOK)
    AFT = F.BOOK + F.AFTER
    m_after = fitm(fit_s, AFT); EXAM["trees after the ride"] = pr(m_after, ex, AFT)
    mq = {a: fitm(fit_s, F.BOOK, obj="quantile", alpha=a) for a in (.1, .5, .9)}
    q10, q90 = (pr(mq[a], ex, F.BOOK) for a in (.1, .9)); lo_, hi_ = np.minimum(q10, q90), np.maximum(q10, q90)
    EXAM["median model"] = pr(mq[.5], ex, F.BOOK)
    resid_tr = fit_s.y_log.values - m_book.predict(F.as_model_frame(fit_s, F.BOOK)); b10, b90 = np.percentile(resid_tr, [10, 90])
print(f"exam opened and scored in {time.time()-t0:.0f}s")
sc = pd.DataFrame([{"model": k, "MAE min": mae_min(yx, v), "median % error": mdape(yx, v)} for k, v in EXAM.items() if k != "median model"]).sort_values("MAE min").reset_index(drop=True)
display(sc.style.format(precision=3))
best_book_base = sc[~sc.model.str.contains("after the ride|trees")].iloc[0].model
print("best at-booking simple rule on the exam week:", best_book_base)

# %%
pb = EXAM["trees at booking"]; pbase = EXAM[best_book_base]; paf = EXAM["trees after the ride"]
with stage("bootstrap", 600):
    r_book = M.bootstrap(mae_min, len(ex), B, seed=1, y=yx, p=pb); r_base = M.bootstrap(mae_min, len(ex), B, seed=1, y=yx, p=pbase); r_aft = M.bootstrap(mae_min, len(ex), B, seed=1, y=yx, p=paf)
    r_same = M.bootstrap(mae_min, len(ex), B, seed=1, y=yx, p=EXAM["same guess for everyone (median)"])
    r_dif = M.bootstrap(lambda y, a, b: mae_min(y, a) - mae_min(y, b), len(ex), B, seed=2, y=yx, a=pb, b=pbase)
    m_book_pct = M.bootstrap(mdape, len(ex), B, seed=3, y=yx, p=pb); m_base_pct = M.bootstrap(mdape, len(ex), B, seed=3, y=yx, p=pbase)
for k, r in (("duration exam MAE trees at booking", r_book), ("duration exam MAE best at-booking baseline", r_base), ("duration exam MAE trees after the ride", r_aft), ("duration exam MAE same guess", r_same)):
    rep.result(k, round(r[0], 3)); rep.result(k + " low", round(r[1], 3)); rep.result(k + " high", round(r[2], 3))
rep.result("duration exam paired difference (trees minus baseline) MAE", round(r_dif[0], 3)); rep.result("duration exam paired difference low", round(r_dif[1], 3)); rep.result("duration exam paired difference high", round(r_dif[2], 3))
rep.result("duration exam best at-booking baseline", best_book_base)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2))
names = ["same guess", best_book_base[:28], "trees at booking", "trees after the ride"]; rs = [r_same, r_base, r_book, r_aft]
axs[0].bar(names, [r[0] for r in rs], yerr=[[np.clip(r[0] - r[1], 0, None) for r in rs], [np.clip(r[2] - r[0], 0, None) for r in rs]], color=["#999", "#c0504d", "#4472c4", "#70ad47"], capsize=5)
axs[0].set_ylabel("MAE minutes on the exam week (95% range)"); axs[0].tick_params(axis="x", rotation=15, labelsize=8); axs[0].set_title("Exam week average miss")
axs[1].bar(["best baseline", "trees at booking"], [m_base_pct[0], m_book_pct[0]], yerr=[[np.clip(m_base_pct[0] - m_base_pct[1], 0, None), np.clip(m_book_pct[0] - m_book_pct[1], 0, None)], [np.clip(m_base_pct[2] - m_base_pct[0], 0, None), np.clip(m_book_pct[2] - m_book_pct[0], 0, None)]], color=["#c0504d", "#4472c4"], capsize=5)
axs[1].set_ylabel("median % error (95% range)"); axs[1].set_title("Typical % error")
rep.fig(fig, "exam_duration", f"On the exam week, trees at booking miss by {r_book[0]:.2f} minutes (95% range {r_book[1]:.2f} to {r_book[2]:.2f}); the best simple at-booking rule misses by {r_base[0]:.2f} ({r_base[1]:.2f} to {r_base[2]:.2f}). With the meter distance the trees reach {r_aft[0]:.2f}. The typical error is {m_book_pct[0]:.1f}% against {m_base_pct[0]:.1f}% for the rule.", S1)

# %%
dist = []
rng = np.random.default_rng(5)
for _ in range(B):
    i = rng.integers(0, len(ex), len(ex)); dist.append(mae_min(yx[i], pb[i]) - mae_min(yx[i], pbase[i]))
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.hist(dist, bins=30, color="#4472c4"); ax.axvline(0, color="k", lw=1); ax.set_xlabel("trees minus best baseline, MAE minutes (negative = trees better)"); ax.set_ylabel("bootstrap redraws"); ax.set_title("Paired difference over 200 redraws")
wins = float(np.mean(np.array(dist) < 0))
rep.result("share of bootstrap redraws where trees beat the baseline", round(wins, 3))
rep.fig(fig, "exam_paired_diff", f"The trees beat the best at-booking rule on {100*wins:.0f}% of the 200 redraws; the gap is {r_dif[0]:+.2f} minutes (95% range {r_dif[1]:+.2f} to {r_dif[2]:+.2f}). " + ("The range excludes zero, so the gain is larger than the luck in which trips were drawn." if r_dif[2] < 0 or r_dif[1] > 0 else "The range includes zero, so luck in which trips were drawn could explain it."), S1)

# %%
prev = {k: rep.res.get(k) for k in ("duration best at-booking model tune MAE min", "duration after-the-ride model tune MAE min")}
fig, ax = plt.subplots(figsize=(7, 4))
lab = ["trees at booking", "trees after the ride"]; tune_v = [prev["duration best at-booking model tune MAE min"], prev["duration after-the-ride model tune MAE min"]]; ex_v = [r_book[0], r_aft[0]]
xs = np.arange(2); ax.bar(xs - .2, [v if v is not None else 0 for v in tune_v], .4, label="tune week (part 2)", color="#ed7d31"); ax.bar(xs + .2, ex_v, .4, label="exam week", color="#4472c4")
ax.set_xticks(xs); ax.set_xticklabels(lab); ax.set_ylabel("MAE minutes"); ax.legend(); ax.set_title("Tune week against exam week")
dr = (ex_v[0] - tune_v[0]) / tune_v[0] * 100 if tune_v[0] else float("nan")
rep.fig(fig, "tune_vs_exam", f"The at-booking model scored {tune_v[0]:.2f} minutes on the tune week and {ex_v[0]:.2f} on the exam week ({abs(dr):.1f}% {'higher' if dr > 0 else 'lower'}). The exam bootstrap range is {r_book[1]:.2f} to {r_book[2]:.2f} and the tune-week score lies {'inside' if r_book[1] <= tune_v[0] <= r_book[2] else 'outside'} it. Different weeks bring different demand and weather, so some week-to-week gap is expected.", S1)

# %% [markdown]
# ## 2. Where the errors live

# %%
ex["pred_min"] = np.exp(pb); ex["act_min"] = np.exp(yx); ex["sgn"] = (ex.pred_min - ex.act_min) / ex.act_min; ex["ae"] = np.abs(ex.pred_min - ex.act_min)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.6))
axs[0].hexbin(ex.act_min.clip(0, 80), ex.pred_min.clip(0, 80), gridsize=70, bins="log", cmap="viridis", mincnt=1); axs[0].plot([0, 80], [0, 80], "r--", lw=1); axs[0].set_xlabel("actual minutes"); axs[0].set_ylabel("predicted minutes"); axs[0].set_title("Exam week")
dec = pd.qcut(ex.act_min, 10, duplicates="drop"); g = ex.groupby(dec, observed=True).agg(ae=("ae", "mean"), sgn=("sgn", "median"))
axs[1].bar(range(len(g)), g.sgn * 100, color=["#c0504d" if v < 0 else "#4472c4" for v in g.sgn]); axs[1].axhline(0, color="k", lw=.8); axs[1].set_xlabel("actual trip length decile (short to long)"); axs[1].set_ylabel("median signed error %"); axs[1].set_title("Over and under prediction by trip length")
rep.fig(fig, "exam_pred_vs_actual", f"The shortest tenth of trips are predicted {100*g.sgn.iloc[0]:+.0f}% off (median signed error) and the longest tenth {100*g.sgn.iloc[-1]:+.0f}%. A model that shrinks toward the middle over-predicts short trips and under-predicts long ones; here the pattern is {'present' if g.sgn.iloc[0] > 0 > g.sgn.iloc[-1] else 'not the simple shrink pattern'}.", S2)

# %%
bh = ex.groupby("hour").agg(ae=("ae", "mean"), sgn=("sgn", "median"), n=("ae", "size"))
fig, axs = plt.subplots(1, 2, figsize=(12, 3.9))
axs[0].plot(bh.index, bh.ae, "o-", color="#4472c4"); axs[0].set_xlabel("pickup hour"); axs[0].set_ylabel("average miss in minutes"); axs[0].set_title("Error by hour")
axs[1].bar(bh.index, bh.sgn * 100, color=["#c0504d" if v < 0 else "#4472c4" for v in bh.sgn]); axs[1].axhline(0, color="k", lw=.8); axs[1].set_xlabel("pickup hour"); axs[1].set_ylabel("median signed error %"); axs[1].set_title("Over (blue) and under (red) prediction by hour")
rep.fig(fig, "error_by_hour", f"The average miss is largest at {int(bh.ae.idxmax())}:00 ({bh.ae.max():.1f} min) and smallest at {int(bh.ae.idxmin())}:00 ({bh.ae.min():.1f} min). The model is most too long at {int(bh.sgn.idxmax())}:00 ({100*bh.sgn.max():+.0f}%) and most too short at {int(bh.sgn.idxmin())}:00 ({100*bh.sgn.min():+.0f}%).", S2)

# %%
wh = ex.pivot_table(index="dow", columns="hour", values="sgn", aggfunc="median").reindex(range(7)) * 100
fig, ax = plt.subplots(figsize=(11, 3.7)); lim = np.nanpercentile(np.abs(wh.values), 95)
im = ax.imshow(wh.values, aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim); ax.grid(False); ax.set_yticks(range(7)); ax.set_yticklabels(DAYS); ax.set_xticks(range(24)); ax.set_xlabel("pickup hour")
fig.colorbar(im, ax=ax, label="median signed error % (red: too long, blue: too short)"); ax.set_title("Signed error by weekday and hour")
i_, j_ = np.unravel_index(np.nanargmax(np.abs(wh.values)), wh.shape)
rep.fig(fig, "heat_week_error", f"The most biased slot is {DAYS[i_]} {j_}:00 at {wh.values[i_, j_]:+.0f}%. Across the week the median signed error stays between {np.nanmin(wh.values):+.0f}% and {np.nanmax(wh.values):+.0f}%.", S2)

# %%
zs = ex.groupby("pu").agg(n=("ae", "size"), ae=("ae", "mean"), sgn=("sgn", "median")); z30 = zs[zs.n >= 30]
fig, ax = plt.subplots(figsize=(7.5, 8.5))
sm = Z.choropleth(ax, polys, z30.ae, cmap="YlOrRd", vmin=z30.ae.quantile(.05), vmax=z30.ae.quantile(.95)); fig.colorbar(sm, ax=ax, shrink=.6, label="average miss in minutes, by pickup zone"); ax.set_title("Where the duration model misses most (exam week)")
wz = z30.ae.idxmax(); bz = z30.ae.idxmin()
rep.result("worst pickup zone for duration error", zname[wz])
rep.fig(fig, "map_error", f"Largest average miss: {zname[wz]} ({z30.ae.max():.1f} min over {int(z30.n[wz]):,} trips). Smallest: {zname[bz]} ({z30.ae.min():.1f} min). Zones with under 30 exam trips are grey ({int((zs.n < 30).sum())} of {len(zs)}). The colour scale stops at the 95th percentile ({z30.ae.quantile(.95):.1f} min), so zones above it all show the darkest red.", S2)

# %%
fig, ax = plt.subplots(figsize=(7.5, 8.5)); lim = np.nanpercentile(np.abs(z30.sgn), 95)
sm = Z.choropleth(ax, polys, z30.sgn * 100, cmap="RdBu_r", vmin=-lim * 100, vmax=lim * 100); fig.colorbar(sm, ax=ax, shrink=.6, label="median signed error % (red: predicts too long)"); ax.set_title("Over and under prediction by pickup zone")
ov, un = z30.sgn.idxmax(), z30.sgn.idxmin(); nover = int((z30.sgn > 0).sum())
rep.fig(fig, "map_bias", f"{nover} of {len(z30)} mapped zones are over-predicted (too long) and {len(z30)-nover} under-predicted. Most over-predicted: {zname[ov]} ({100*z30.sgn.max():+.0f}%). Most under-predicted: {zname[un]} ({100*z30.sgn.min():+.0f}%).", S2)

# %%
cell = 1.5; ex["gx"] = (ex.pu_cx // cell).astype("Int64"); ex["gy"] = (ex.pu_cy // cell).astype("Int64")
gg = ex.dropna(subset=["gx", "gy"]).groupby(["gy", "gx"]).agg(n=("sgn", "size"), sgn=("sgn", "median"), ae=("ae", "mean")).reset_index(); gg = gg[gg.n >= 50]
gx0, gx1, gy0, gy1 = int(gg.gx.min()), int(gg.gx.max()), int(gg.gy.min()), int(gg.gy.max())
G = np.full((gy1 - gy0 + 1, gx1 - gx0 + 1), np.nan)
for _, r in gg.iterrows(): G[int(r.gy) - gy0, int(r.gx) - gx0] = r.sgn * 100
fig, ax = plt.subplots(figsize=(7.5, 7)); lim = np.nanpercentile(np.abs(G), 95)
im = ax.imshow(G[::-1], cmap="RdBu_r", vmin=-lim, vmax=lim, extent=(gx0 * cell, (gx1 + 1) * cell, gy0 * cell, (gy1 + 1) * cell)); ax.grid(False)
for _, r in gg.iterrows(): ax.text((r.gx + .5) * cell, (r.gy + .5) * cell, f"{r.sgn*100:+.0f}", ha="center", va="center", fontsize=7)
fig.colorbar(im, ax=ax, label="median signed error %"); ax.set_xlabel("east-west position in miles (state plane grid)"); ax.set_ylabel("north-south position in miles"); ax.set_title(f"Signed error on a {cell}-mile grid (cells with 50+ trips)")
rep.result("grid cells scored", len(gg))
rep.fig(fig, "grid_bias", f"{len(gg)} grid squares of {cell} miles hold 50 or more exam trips. Signed error runs from {gg.sgn.min()*100:+.0f}% to {gg.sgn.max()*100:+.0f}%; the squares with the most extreme values are {'thin' if gg.loc[gg.sgn.abs().idxmax(), 'n'] < gg.n.median() else 'busy'} ones ({int(gg.loc[gg.sgn.abs().idxmax(), 'n'])} trips against a median of {int(gg.n.median())}).", S2)

# %%
bpair = ex.groupby(["pu_borough", "do_borough"]).agg(n=("sgn", "size"), sgn=("sgn", "median"), ae=("ae", "mean")).reset_index(); bpair = bpair[bpair.n >= 50]
bo = [b for b in Z.BOROUGHS if b in set(bpair.pu_borough) | set(bpair.do_borough)]
Mx = np.full((len(bo), len(bo)), np.nan)
for _, r in bpair.iterrows(): Mx[bo.index(r.pu_borough), bo.index(r.do_borough)] = r.sgn * 100
fig, ax = plt.subplots(figsize=(7, 5.4)); lim = np.nanmax(np.abs(Mx)) if np.isfinite(Mx).any() else 1
im = ax.imshow(Mx, cmap="RdBu_r", vmin=-lim, vmax=lim); ax.grid(False); ax.set_xticks(range(len(bo))); ax.set_xticklabels(bo, rotation=30); ax.set_yticks(range(len(bo))); ax.set_yticklabels(bo)
for i in range(len(bo)):
    for j in range(len(bo)):
        if np.isfinite(Mx[i, j]): ax.text(j, i, f"{Mx[i, j]:+.0f}%", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="median signed error %"); ax.set_ylabel("pickup borough"); ax.set_xlabel("dropoff borough"); ax.set_title("Over and under prediction by borough pair")
wp = bpair.loc[bpair.sgn.abs().idxmax()]
rep.fig(fig, "borough_pair_bias", f"The pair with the largest bias is {wp.pu_borough} to {wp.do_borough} ({wp.sgn*100:+.0f}%, {int(wp.n):,} trips). Borough pairs with under 50 exam trips are left blank.", S2)

# %%
bb = ex.groupby("pu_borough").agg(n=("sgn", "size"), ae=("ae", "mean"), sgn=("sgn", "mean"), sd=("sgn", "std")); bb = bb[bb.n >= 50]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8))
axs[0].bar(bb.index, bb.ae, color="#4472c4"); axs[0].set_ylabel("average miss in minutes"); axs[0].set_title("Miss by pickup borough")
se = np.clip(1.96 * bb.sd / np.sqrt(bb.n), 0, None); axs[1].bar(bb.index, bb.sgn * 100, yerr=se * 100, color=["#c0504d" if v < 0 else "#4472c4" for v in bb.sgn], capsize=4); axs[1].axhline(0, color="k", lw=.8); axs[1].set_ylabel("mean signed error % (95% range)"); axs[1].set_title("Bias by pickup borough")
for a in axs: a.tick_params(axis="x", rotation=20)
rep.fig(fig, "borough_error", f"Average miss by pickup borough runs from {bb.ae.min():.1f} min ({bb.ae.idxmin()}) to {bb.ae.max():.1f} min ({bb.ae.idxmax()}). Mean signed error runs from {100*bb.sgn.min():+.1f}% to {100*bb.sgn.max():+.1f}%.", S2)

# %%
fig, ax = plt.subplots(figsize=(7.5, 4.4)); zc = z30.copy()
ax.scatter(zc.n, zc.ae, s=12, alpha=.6, color="#4472c4"); ax.set_xscale("log"); ax.set_xlabel("exam trips from the zone (log scale)"); ax.set_ylabel("average miss in minutes"); ax.set_title("Thin zones against busy zones")
from scipy import stats
rho = float(stats.spearmanr(zc.n, zc.ae)[0]); thin = zc[zc.n < zc.n.median()].ae.mean(); busy = zc[zc.n >= zc.n.median()].ae.mean()
rep.result("rank correlation zone volume and error", round(rho, 3))
rep.fig(fig, "error_vs_volume", f"Zones with fewer trips than the median zone miss by {thin:.1f} minutes on average and busier zones by {busy:.1f} (rank correlation of volume and error {rho:+.2f}). {'Volume makes little difference' if abs(rho) < .1 else ('Thin zones are harder' if rho < 0 else 'Busy zones are harder')} in this week.", S2)

# %%
rg = ex.groupby("regime").agg(n=("ae", "size"), ae=("ae", "mean"), pct=("sgn", lambda s: np.median(np.abs(s)) * 100), sgn=("sgn", "median")); rg = rg[rg.n >= 30].sort_values("n", ascending=False)
fig, axs = plt.subplots(1, 2, figsize=(12, 3.8))
axs[0].barh(rg.index[::-1], rg.ae[::-1], color="#4472c4"); axs[0].set_xlabel("average miss in minutes"); axs[0].set_title("Duration error by fare regime")
axs[1].barh(rg.index[::-1], rg.pct[::-1], color="#70ad47"); axs[1].set_xlabel("median % error"); axs[1].set_yticklabels([])
wr = rg.ae.idxmax(); wr2 = rg.pct.idxmax()
rep.fig(fig, "error_by_regime", f"The regime with the largest average miss is '{wr}' ({rg.ae.max():.1f} min, {int(rg.n[wr]):,} trips); the largest typical % error is '{wr2}' ({rg.pct.max():.0f}%).", S2)

# %% [markdown]
# ## 3. Is the likely range honest?

# %%
okx = (yx >= lo_) & (yx <= hi_); cov = float(okx.mean()); wid = float(np.mean(np.exp(hi_) - np.exp(lo_)))
covf = float(((yx >= pb + b10) & (yx <= pb + b90)).mean()); widf = float(np.mean(np.exp(pb + b90) - np.exp(pb + b10)))
cov_ci = M.bootstrap(lambda ok: float(np.mean(ok)), len(ex), B, seed=4, ok=okx)
rep.result("duration range coverage exam (target 0.80)", round(cov, 3)); rep.result("duration range coverage exam low", round(cov_ci[1], 3)); rep.result("duration range coverage exam high", round(cov_ci[2], 3)); rep.result("duration range mean width exam min", round(wid, 2))
ex["ok"] = okx; ex["w"] = np.exp(hi_) - np.exp(lo_)
fig, axs = plt.subplots(1, 3, figsize=(15, 3.9))
ch = ex.groupby("hour").ok.mean(); axs[0].plot(ch.index, ch.values, "o-", color="#4472c4"); axs[0].axhline(.8, color="k", lw=.8); axs[0].set_ylim(0, 1); axs[0].set_xlabel("pickup hour"); axs[0].set_ylabel("coverage"); axs[0].set_title("Coverage by hour")
cb = ex.groupby("pu_borough").agg(c=("ok", "mean"), n=("ok", "size")); cb = cb[cb.n >= 100]; se = np.clip(1.96 * np.sqrt(cb.c * (1 - cb.c) / cb.n), 0, None)
axs[1].bar(cb.index, cb.c, yerr=se, color="#4472c4", capsize=4); axs[1].axhline(.8, color="k", lw=.8); axs[1].set_ylim(0, 1); axs[1].tick_params(axis="x", rotation=20); axs[1].set_title("Coverage by pickup borough")
dq = pd.qcut(np.exp(EXAM["median model"]), 10, duplicates="drop"); cd = ex.groupby(dq, observed=True).agg(c=("ok", "mean"), w=("w", "mean")); axs[2].plot(range(len(cd)), cd.c, "o-", color="#4472c4"); axs[2].axhline(.8, color="k", lw=.8); axs[2].set_ylim(0, 1); axs[2].set_xlabel("predicted-length decile"); axs[2].set_title("Coverage by predicted length")
rep.fig(fig, "exam_coverage", f"On the exam week the 10th-to-90th range covers {100*cov:.1f}% of trips (95% range {100*cov_ci[1]:.1f} to {100*cov_ci[2]:.1f}; target 80%) with a mean width of {wid:.1f} minutes. A one-size band would cover {100*covf:.1f}% with width {widf:.1f}. Coverage by hour runs from {100*ch.min():.0f}% to {100*ch.max():.0f}%.{' The whole range sits below the 80% target, so the ranges are a little too narrow.' if cov_ci[2] < .8 else ''}", S3)

# %%
fig, ax = plt.subplots(figsize=(8, 4)); dw = ex.groupby(pd.qcut(ex.act_min, 10, duplicates="drop"), observed=True).agg(w=("w", "mean"), c=("ok", "mean"))
ax.bar(range(len(dw)), dw.c * 100, color="#9dc3e6"); ax.axhline(80, color="k", lw=.8); ax.set_xlabel("ACTUAL trip length decile (short to long)"); ax.set_ylabel("% of trips inside their range"); ax.set_title("Coverage by actual length (an honest range misses the extremes more)")
rep.fig(fig, "coverage_by_actual", f"Judged by actual length, coverage is {100*dw.c.iloc[0]:.0f}% for the shortest tenth and {100*dw.c.iloc[-1]:.0f}% for the longest tenth, against {100*dw.c.iloc[3:7].mean():.0f}% in the middle. Judging by actual length always lowers coverage at the two ends, because trips that turn out unusually short or long are the ones the booking-time facts could not foresee.", S3)

# %% [markdown]
# ## 4. Exam: tips (card payers only)

# %%
def tipset(x):
    c = x[(x.payment_type == 1) & x.tip_share.notna() & (x.tip_share < 1)].copy(); c["tip_pts"] = c.tip_share.clip(0, .5) * 100; return c
ctr, cex = tipset(trn), tipset(ex)
glob = ctr.tip_pts.median(); yt_ = cex.tip_pts.values
with stage("tip exam", 900):
    tfit = ctr.sample(min(len(ctr), N_FIT), random_state=SEED); tm = M.lgbm("l1", **P).fit(F.as_model_frame(tfit, F.TIP_FEATS), tfit.tip_pts); ptip = tm.predict(F.as_model_frame(cex, F.TIP_FEATS))
fb_ = pd.cut(ctr.fare_amount, [0, 8, 12, 18, 30, 60, 1000]); mm = ctr.groupby(fb_, observed=True).tip_pts.median()
pbase_t = pd.cut(cex.fare_amount, [0, 8, 12, 18, 30, 60, 1000]).map(mm).astype(float).fillna(glob).values; psame = np.full(len(cex), glob)
mae_t = lambda y, p: float(np.mean(np.abs(y - p))); w2 = lambda y, p: float(np.mean(np.abs(y - p) <= 2))
rt = {k: M.bootstrap(mae_t, len(cex), B, seed=6, y=yt_, p=p) for k, p in (("same guess", psame), ("median by fare size", pbase_t), ("boosted trees", ptip))}
rd = M.bootstrap(lambda y, a, b: mae_t(y, a) - mae_t(y, b), len(cex), B, seed=7, y=yt_, a=ptip, b=psame)
w2s = {k: w2(yt_, p) for k, p in (("same guess", psame), ("median by fare size", pbase_t), ("boosted trees", ptip))}
for k, r in rt.items(): rep.result(f"tip exam MAE points {k}", round(r[0], 3))
rep.result("tip exam paired difference trees minus same guess", round(rd[0], 3)); rep.result("tip exam paired low", round(rd[1], 3)); rep.result("tip exam paired high", round(rd[2], 3))
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
ks = list(rt); axs[0].bar(ks, [rt[k][0] for k in ks], yerr=[[np.clip(rt[k][0] - rt[k][1], 0, None) for k in ks], [np.clip(rt[k][2] - rt[k][0], 0, None) for k in ks]], color=["#999", "#c0504d", "#4472c4"], capsize=5); axs[0].set_ylabel("average miss in points (95% range)"); axs[0].set_title("Tip share, exam week")
axs[1].bar(ks, [100 * w2s[k] for k in ks], color=["#999", "#c0504d", "#4472c4"]); axs[1].set_ylabel("% of trips within 2 points"); axs[1].set_title("Close calls")
for a in axs: a.tick_params(axis="x", rotation=15, labelsize=8)
rep.fig(fig, "exam_tip", f"Boosted trees miss card tip share by {rt['boosted trees'][0]:.2f} points ({rt['boosted trees'][1]:.2f} to {rt['boosted trees'][2]:.2f}) against {rt['same guess'][0]:.2f} for the same guess; the paired gap is {rd[0]:+.2f} points ({rd[1]:+.2f} to {rd[2]:+.2f}). Within 2 points: {100*w2s['boosted trees']:.0f}% against {100*w2s['same guess']:.0f}%. " + (("The paired range excludes zero, yet the gain is only {:.1f}% of the flat guess, which is negligible in practice.".format(100 * abs(rd[0]) / rt['same guess'][0]) if abs(rd[0]) < .02 * rt['same guess'][0] else "The paired range excludes zero.") if rd[2] < 0 or rd[1] > 0 else "The paired range includes zero, so any gain over a flat guess is small compared with the noise."), S4)

# %%
bins = pd.qcut(pd.Series(ptip), 10, duplicates="drop"); cal = pd.DataFrame({"p": ptip, "y": yt_}).groupby(bins, observed=True).agg(p=("p", "mean"), y=("y", "mean"), ym=("y", "median"))
fig, axs = plt.subplots(1, 2, figsize=(11, 4)); lim = [min(cal.p.min(), cal.y.min()) - 1, max(cal.p.max(), cal.y.max()) + 1]
axs[0].plot(cal.p, cal.y, "o-", color="#4472c4", label="mean actual"); axs[0].plot(cal.p, cal.ym, "s--", color="#ed7d31", label="median actual"); axs[0].plot(lim, lim, "k:", lw=1); axs[0].set_xlabel("mean predicted tip share % (decile)"); axs[0].set_ylabel("actual tip share %"); axs[0].legend(); axs[0].set_title("Reliability of the tip model")
tb_ = cex.assign(ae=np.abs(yt_ - ptip)).groupby("pu_borough").agg(ae=("ae", "mean"), n=("ae", "size")); tb_ = tb_[tb_.n >= 50]; axs[1].bar(tb_.index, tb_.ae, color="#7030a0"); axs[1].set_ylabel("average miss in points"); axs[1].tick_params(axis="x", rotation=20); axs[1].set_title("Tip miss by pickup borough")
spread = cal.p.max() - cal.p.min()
rep.fig(fig, "tip_reliability", (f"Predicted tip share across deciles spans only {spread:.1f} points (from {cal.p.min():.1f}% to {cal.p.max():.1f}%) while actual means span {cal.y.max()-cal.y.min():.1f} points. {'Predictions track the actual means' if abs(np.corrcoef(cal.p, cal.y)[0, 1]) > .7 else 'The deciles do not line up cleanly with actual means'} (correlation of the ten points {np.corrcoef(cal.p, cal.y)[0, 1]:+.2f})." + (" The predicted spread is small next to the real spread of tips (the screen buttons), so the model carries little signal about the next tip." if spread < 2 else "") + f" Over all exam card trips it averages {np.mean(ptip):.1f}% against an actual mean of {np.mean(yt_):.1f}%: it aims at the typical tip near the 20% button, so it sits above the mean while the median points sit on the line."), S4)

# %% [markdown]
# ## 5. Exam: fares and what the model adds

# %%
metx = ex[ex.regime == "metered city trip"].reset_index(drop=True); mtr = trn[trn.regime == "metered city trip"]; ya = metx.fare_amount.values
AFTF = F.BOOK + F.AFTER + ["dur_min"]
mfit = mtr.sample(min(len(mtr), N_FIT), random_state=SEED)
with stage("fare exam", 900):
    fb1 = fitm(mfit, F.BOOK, y="fare_amount"); fb2 = fitm(mfit, AFTF, y="fare_amount")
    fb3 = fitm(mfit.assign(res=mfit.fare_amount - M.meter_formula(mfit)), AFTF, y="res")
    Xl = np.c_[np.ones(len(mtr)), mtr.trip_distance, mtr.dur_min]; coef = np.linalg.lstsq(Xl, mtr.fare_amount.values, rcond=None)[0]
FP = {"same guess (median fare)": np.full(len(metx), mtr.fare_amount.median()),
      "published meter formula": M.meter_formula(metx),
      "refitted line (base, mile, minute)": np.c_[np.ones(len(metx)), metx.trip_distance, metx.dur_min] @ coef,
      "trees at booking": fb1.predict(F.as_model_frame(metx, F.BOOK)),
      "trees after the ride": fb2.predict(F.as_model_frame(metx, AFTF)),
      "formula plus trees on the leftover": M.meter_formula(metx) + fb3.predict(F.as_model_frame(metx, AFTF))}
mae_d = lambda y, p: float(np.mean(np.abs(y - p)))
fr = {k: M.bootstrap(mae_d, len(metx), B, seed=8, y=ya, p=p) for k, p in FP.items()}
frd = M.bootstrap(lambda y, a, b: mae_d(y, a) - mae_d(y, b), len(metx), B, seed=9, y=ya, a=FP["formula plus trees on the leftover"], b=FP["published meter formula"])
for k, r in fr.items(): rep.result(f"fare exam MAE $ {k}", round(r[0], 3))
rep.result("fare exam paired difference (formula plus trees minus formula)", round(frd[0], 3)); rep.result("fare exam paired low", round(frd[1], 3)); rep.result("fare exam paired high", round(frd[2], 3))
fig, ax = plt.subplots(figsize=(9, 4.4)); ks = list(fr)[::-1]
ax.barh(ks, [fr[k][0] for k in ks], xerr=[[np.clip(fr[k][0] - fr[k][1], 0, None) for k in ks], [np.clip(fr[k][2] - fr[k][0], 0, None) for k in ks]], color="#4472c4", capsize=3)
for i, k in enumerate(ks): ax.text(fr[k][2], i, f"  ${fr[k][0]:.2f}", va="center", fontsize=8)
ax.set_xlabel("average miss in dollars on the exam week (95% range)"); ax.set_title("Metered city trips: formula against models")
rep.fig(fig, "exam_fare", f"The published formula misses by ${fr['published meter formula'][0]:.2f} and the refit line by ${fr['refitted line (base, mile, minute)'][0]:.2f}. Trees that see only time and zones (a quote at booking) miss by ${fr['trees at booking'][0]:.2f}. Formula plus trees reaches ${fr['formula plus trees on the leftover'][0]:.2f}; the paired gap to the formula is {frd[0]:+.2f} dollars ({frd[1]:+.2f} to {frd[2]:+.2f}).", S5)

# %%
rf = []
for rg_, sub in ex.groupby("regime"):
    if len(sub) < 30: continue
    f_ = M.meter_formula(sub); t_ = f_ + fb3.predict(F.as_model_frame(sub, AFTF))
    rf.append({"regime": rg_, "n": len(sub), "formula": mae_d(sub.fare_amount.values, f_), "formula plus trees": mae_d(sub.fare_amount.values, t_), "say 70": mae_d(sub.fare_amount.values, np.full(len(sub), 70.))})
rf = pd.DataFrame(rf).sort_values("n", ascending=False); display(rf.style.format(precision=2))
fig, ax = plt.subplots(figsize=(9, 3.8)); x = np.arange(len(rf)); ax.bar(x - .2, rf.formula, .4, label="published formula", color="#c0504d"); ax.bar(x + .2, rf["formula plus trees"], .4, label="formula plus trees", color="#4472c4")
ax.set_xticks(x); ax.set_xticklabels([f"{r.regime[:22]}\n(n={r.n})" for r in rf.itertuples()], fontsize=8); ax.set_ylabel("average miss in dollars"); ax.set_yscale("log"); ax.legend(); ax.set_title("Fare error by regime (models trained on metered city trips)")
jr = rf[rf.regime == "JFK flat fare"]
rep.fig(fig, "fare_by_regime", f"The formula and the city-trained trees fit metered city trips (miss ${rf.set_index('regime').loc['metered city trip','formula plus trees']:.2f}) " + (f"but miss JFK flat-fare trips by ${jr['formula plus trees'].iloc[0]:.2f}, where saying $70 is off by ${jr['say 70'].iloc[0]:.2f}." if len(jr) else "and there are too few flat-fare trips in this exam week to score them separately.") + " Flat fares follow their own rule, which is why they are a separate regime.", S5)

# %%
tt = metx.assign(f=np.abs(ya - FP["published meter formula"]), t=np.abs(ya - FP["formula plus trees on the leftover"]))
byh = tt.groupby("hour")[["f", "t"]].mean()
fig, ax = plt.subplots(figsize=(9, 3.8)); ax.plot(byh.index, byh.f, "o-", color="#c0504d", label="published formula"); ax.plot(byh.index, byh.t, "o-", color="#4472c4", label="formula plus trees"); ax.set_xlabel("pickup hour"); ax.set_ylabel("average miss in dollars"); ax.legend(); ax.set_title("What the formula misses, by hour")
gap = (byh.f - byh.t); gh = int(gap.idxmax())
rep.fig(fig, "fare_gap_by_hour", f"The trees add the most at {gh}:00 (formula miss ${byh.f[gh]:.2f}, with trees ${byh.t[gh]:.2f}) and the least at {int(gap.idxmin())}:00 (${gap.min():+.2f} difference). Over the day the formula's miss ranges from ${byh.f.min():.2f} to ${byh.f.max():.2f}.", S5)

# %% [markdown]
# ## 6. Interpretation, two ways, then partial dependence
# I look at the **at-booking duration model**, because it is the one a taxi app could use. Permutation importance runs on 5,000 exam trips in groups of related columns (shuffling `pu` alone would leave `pu_cx`, which says the same thing, in place). SHAP is computed on exam trips with LightGBM's own tree SHAP (`pred_contrib`), which gives the same numbers as the SHAP library for trees and is fast.

# %%
groups = {"hour, weekday, rush": ["hour", "dow", "is_weekend", "rush"], "passengers": ["pax"], "pickup zone": ["pu", "pu_b", "pu_cx", "pu_cy"], "dropoff zone": ["do", "do_b", "do_cx", "do_cy"],
          "zone-to-zone geometry": ["dist_c", "dx", "dy", "same_zone", "same_borough"], "airport flags": ["air_pu", "air_do"]}
ss = ex.sample(min(len(ex), 5000), random_state=0); Xs = F.as_model_frame(ss, F.BOOK)
with stage("permutation", 600): pi = M.permutation_importance(m_book, Xs, ss.y_log.values, groups, mae_min, n_rep=3)
display(pi)
fig, ax = plt.subplots(figsize=(8, 3.8)); p2 = pi.iloc[::-1]
ax.barh(p2.feature, p2.loss, xerr=np.clip(p2["std"], 0, None), color="#4472c4", capsize=3); ax.set_xlabel("minutes added to the average miss when the group is shuffled"); ax.set_title("Permutation importance (exam sample, 3 shuffles)")
rep.result("permutation top group", pi.feature.iloc[0]); rep.result("permutation top group loss min", round(float(pi.loss.iloc[0]), 3))
rep.fig(fig, "permutation_importance", f"Shuffling '{pi.feature.iloc[0]}' hurts most ({pi.loss.iloc[0]:+.2f} min on the average miss), then '{pi.feature.iloc[1]}' ({pi.loss.iloc[1]:+.2f}). The group with the smallest effect is '{pi.feature.iloc[-1]}' ({pi.loss.iloc[-1] + 0.0 if abs(pi.loss.iloc[-1]) >= .005 else 0:+.2f}).", S6)

# %%
sh = ex.sample(min(len(ex), 20000), random_state=1); Xh = F.as_model_frame(sh, F.BOOK)
with stage("shap", 600):
    contrib = m_book.predict(Xh, pred_contrib=True); sv, bias = contrib[:, :-1], contrib[:, -1]
assert np.allclose(sv.sum(axis=1) + bias, m_book.predict(Xh), atol=1e-3), "SHAP values must add up to the prediction"
ms = pd.Series(np.abs(sv[:N_SHAP]).mean(axis=0), index=F.BOOK).sort_values()
fig, ax = plt.subplots(figsize=(8, 5.2)); ax.barh(ms.index, ms.values, color="#70ad47"); ax.set_xlabel("mean |SHAP| in log minutes"); ax.set_title(f"SHAP importance ({N_SHAP:,} exam trips)")
top_s = ms.index[-1]
rep.result("SHAP top feature", top_s)
rep.fig(fig, "shap_importance", f"The largest mean SHAP effect belongs to '{top_s}' ({ms.iloc[-1]:.3f} log minutes, about {100*(np.exp(ms.iloc[-1])-1):.0f}% of trip time), then '{ms.index[-2]}' ({ms.iloc[-2]:.3f}) and '{ms.index[-3]}' ({ms.iloc[-3]:.3f}). The SHAP values add up to each prediction exactly (checked).", S6)

# %%
topf = list(ms.index[-10:][::-1]); fig, ax = plt.subplots(figsize=(9, 5.4)); rng = np.random.default_rng(0)
for k, f in enumerate(topf):
    j = F.BOOK.index(f); v = Xh[f].astype(float).values[:N_SHAP]; s_ = sv[:N_SHAP, j]
    rk = pd.Series(v).rank(pct=True).values; ax.scatter(s_, k + rng.uniform(-.28, .28, len(s_)), c=rk, cmap="coolwarm", s=3, alpha=.6)
ax.set_yticks(range(len(topf))); ax.set_yticklabels(topf); ax.invert_yaxis(); ax.axvline(0, color="k", lw=.6); ax.set_xlabel("SHAP value (log minutes): right pushes the prediction up"); ax.set_title("SHAP by feature value (red = high value, blue = low)")
dj = F.BOOK.index("dist_c"); cs = np.corrcoef(Xh["dist_c"].astype(float).values[:N_SHAP], sv[:N_SHAP, dj])[0, 1]
rep.fig(fig, "shap_beeswarm", f"Each dot is a trip. For zone-centre distance the colour and the push line up: correlation of the distance with its SHAP value is {cs:+.2f}, so a larger distance pushes the prediction up. Zone ids (pu, do) show no colour order, since an id is a label that carries no size.", S6)

# %%
rank_p = pi.set_index("feature").loss.rank(ascending=False)
gs = {g: ms[[c for c in cols if c in ms.index]].sum() for g, cols in groups.items()}; gs = pd.Series(gs); rank_s = gs.rank(ascending=False)
cmp_ = pd.DataFrame({"permutation rank": rank_p, "SHAP rank": rank_s}).dropna()
rho = float(stats.spearmanr(cmp_["permutation rank"], cmp_["SHAP rank"])[0]) if len(cmp_) > 2 else float("nan")
fig, ax = plt.subplots(figsize=(6.5, 4.6)); ax.scatter(cmp_["permutation rank"], cmp_["SHAP rank"], s=60, color="#4472c4")
for g, r in cmp_.iterrows(): ax.annotate(g, (r["permutation rank"], r["SHAP rank"]), fontsize=8, xytext=(4, 4), textcoords="offset points")
ax.plot([.5, len(cmp_) + .5], [.5, len(cmp_) + .5], "k:", lw=1); ax.set_xlabel("rank by permutation importance (1 = most)"); ax.set_ylabel("rank by summed SHAP (1 = most)"); ax.set_title("Do the two methods agree?")
rep.result("rank agreement permutation vs SHAP (Spearman)", round(rho, 3))
rep.fig(fig, "method_agreement", f"The two methods rank the six feature groups with rank correlation {rho:+.2f}. " + ("They tell the same story." if rho >= .8 else "They disagree on some groups, and for related columns that is expected: permutation measures the loss when the group is shuffled, SHAP splits credit among correlated columns."), S6)

# %%
Xp = F.as_model_frame(sh.sample(min(len(sh), 1000), random_state=2), F.BOOK)
grid_h = list(range(24)); pw = {}
for lab, sel in (("weekday", 2), ("weekend", 6)):
    Z_ = Xp.copy(); Z_["dow"] = sel; Z_["is_weekend"] = int(sel >= 5); Z_["rush"] = 0
    pw[lab] = np.exp(M.partial_dependence(m_book, Z_, "hour", grid_h))
fig, axs = plt.subplots(1, 2, figsize=(12, 4)); axs[0].plot(grid_h, pw["weekday"], "o-", color="#4472c4", label="a Wednesday"); axs[0].plot(grid_h, pw["weekend"], "o-", color="#ed7d31", label="a Sunday")
axs[0].set_xlabel("pickup hour"); axs[0].set_ylabel("average predicted minutes"); axs[0].legend(); axs[0].set_title("Partial dependence on hour (rush flag off)")
gd = np.linspace(.3, float(np.nanpercentile(ex.dist_c, 99)), 25); pdd = np.exp(M.partial_dependence(m_book, Xp, "dist_c", gd))
axs[1].plot(gd, pdd, "o-", color="#70ad47"); axs[1].set_xlabel("miles between zone centres"); axs[1].set_ylabel("average predicted minutes"); axs[1].set_title("Partial dependence on distance")
rep.fig(fig, "pdp_hour_distance", f"The predicted time peaks at {int(np.argmax(pw['weekday']))}:00 on a weekday ({pw['weekday'].max():.1f} min) and {int(np.argmax(pw['weekend']))}:00 on a weekend day ({pw['weekend'].max():.1f} min), with a lowest point of {pw['weekday'].min():.1f} minutes. Distance slopes {'up' if pdd[-1] > pdd[0] else 'down'}: {pdd[0]:.1f} minutes at {gd[0]:.1f} miles and {pdd[-1]:.1f} at {gd[-1]:.1f} miles.", S6)

# %%
gh2 = list(range(0, 24, 1)); Hm = np.array([[np.exp(M.partial_dependence(m_book, Xp.assign(dow=dw_, is_weekend=int(dw_ >= 5)).iloc[:400], "hour", [h])[0]) for h in gh2] for dw_ in range(7)])
fig, ax = plt.subplots(figsize=(11, 3.7)); im = ax.imshow(Hm, aspect="auto", cmap="YlOrRd"); ax.grid(False); ax.set_yticks(range(7)); ax.set_yticklabels(DAYS); ax.set_xticks(range(24)); ax.set_xlabel("pickup hour"); fig.colorbar(im, ax=ax, label="average predicted minutes"); ax.set_title("Two-way partial dependence: weekday and hour")
i_, j_ = np.unravel_index(Hm.argmax(), Hm.shape)
rep.fig(fig, "pdp_week_hour", f"With zones held at their usual mix, the model's slowest slot is {DAYS[i_]} {j_}:00 ({Hm.max():.1f} min) and its fastest {DAYS[np.unravel_index(Hm.argmin(), Hm.shape)[0]]} {np.unravel_index(Hm.argmin(), Hm.shape)[1]}:00 ({Hm.min():.1f} min), a spread of {Hm.max()-Hm.min():.1f} minutes from time alone.", S6)

# %%
zi = F.BOOK.index("pu"); zsh = pd.DataFrame({"pu": Xh["pu"].astype(int).values, "s": sv[:, zi]}).groupby("pu").s.agg(["mean", "size"]); zsh = zsh[zsh["size"] >= 20]["mean"]
fig, ax = plt.subplots(figsize=(7.5, 8.5)); lim = np.nanpercentile(np.abs(zsh), 95)
sm = Z.choropleth(ax, polys, zsh, cmap="RdBu_r", vmin=-lim, vmax=lim); fig.colorbar(sm, ax=ax, shrink=.6, label="mean SHAP of pickup zone (log minutes)"); ax.set_title("What the pickup zone adds to the predicted time")
zmax, zmin = zsh.idxmax(), zsh.idxmin()
rep.fig(fig, "shap_zone_map", f"Starting in {zname[zmax]} adds {100*(np.exp(zsh.max())-1):+.0f}% to the predicted time on average; starting in {zname[zmin]} changes it by {100*(np.exp(zsh.min())-1):+.0f}%. Zones with fewer than 20 sampled trips are grey.", S6)

# %%
ts_ = cex.sample(min(len(cex), N_SHAP), random_state=0); Xt = F.as_model_frame(ts_, F.TIP_FEATS)
ct = tm.predict(Xt, pred_contrib=True); mt = pd.Series(np.abs(ct[:, :-1]).mean(axis=0), index=F.TIP_FEATS).sort_values()
fig, axs = plt.subplots(1, 2, figsize=(12, 5)); axs[0].barh(mt.index, mt.values, color="#7030a0"); axs[0].set_xlabel("mean |SHAP| in tip-share points"); axs[0].set_title("Tip model: SHAP importance")
gf = np.linspace(4, 60, 25); Xq = F.as_model_frame(cex.sample(min(len(cex), 800), random_state=3), F.TIP_FEATS); pdt = M.partial_dependence(tm, Xq, "fare_amount", gf)
axs[1].plot(gf, pdt, "o-", color="#7030a0"); axs[1].set_xlabel("metered fare dollars"); axs[1].set_ylabel("average predicted tip share %"); axs[1].set_title("Partial dependence of tip share on fare")
rep.fig(fig, "tip_interpretation", f"For tips the top SHAP feature is '{mt.index[-1]}' ({mt.iloc[-1]:.2f} points), then '{mt.index[-2]}' ({mt.iloc[-2]:.2f}). Partial dependence on fare goes from {pdt[0]:.1f}% at $4 to {pdt[-1]:.1f}% at $60 ({'falling' if pdt[-1] < pdt[0] else 'rising'}), {('matching' if (pdt[-1] < pdt[0]) == (rep.res.get('H9 rank correlation fare and tip share', -1) < 0) else 'at odds with')} the rank correlation of {rep.res.get('H9 rank correlation fare and tip share', float('nan')):+.3f} found in part 1.", S6)

# %%
cf = fb3.predict(F.as_model_frame(metx.sample(min(len(metx), N_SHAP), random_state=0), AFTF), pred_contrib=True); mall = pd.Series(np.abs(cf[:, :-1]).mean(axis=0), index=AFTF); mf_in = float(mall[["trip_distance", "dur_min"]].sum() / mall.sum()); mf = mall.sort_values().tail(12)
fig, ax = plt.subplots(figsize=(8, 4.6)); ax.barh(mf.index, mf.values, color="#ed7d31"); ax.set_xlabel("mean |SHAP| in dollars"); ax.set_title("What the trees use to correct the published formula")
rep.fig(fig, "fare_leftover_shap", f"The correction the trees add to the formula leans most on '{mf.index[-1]}' ({mf.iloc[-1]:.2f} dollars on average), then '{mf.index[-2]}' ({mf.iloc[-2]:.2f}). Minutes and miles (the formula's own inputs) carry {100*mf_in:.0f}% of the correction, so the trees mostly reshape the formula's curve; the other {100*(1-mf_in):.0f}% comes from time and zone facts.", S6)

# %% [markdown]
# ## 7. Summary of what worked and what did not

# %%
R = rep.res
rows = [
    ("Duration, at booking", f"trees {R['duration exam MAE trees at booking']:.2f} min against best simple rule {R['duration exam MAE best at-booking baseline']:.2f} min", "worked" if R["duration exam paired difference high"] < 0 else "unclear"),
    ("Duration, after the ride", f"trees with meter miles {R['duration exam MAE trees after the ride']:.2f} min", "better than booking, but unavailable at booking"),
    ("Duration range", f"covers {100*R['duration range coverage exam (target 0.80)']:.1f}% of trips (target 80%)", ("a little too narrow" if R["duration range coverage exam high"] < .8 else "honest") if abs(R["duration range coverage exam (target 0.80)"] - .8) < .05 else "off target"),
    ("Tip share (card)", f"trees {R['tip exam MAE points boosted trees']:.2f} points against same guess {R['tip exam MAE points same guess']:.2f}", ("worked" if abs(R["tip exam paired difference trees minus same guess"]) >= .03 * R["tip exam MAE points same guess"] else "gain too small to matter") if R["tip exam paired high"] < 0 else "little gain"),
    ("Fare, formula against model", f"formula {R['fare exam MAE $ published meter formula']:.2f} dollars, refit line {R['fare exam MAE $ refitted line (base, mile, minute)']:.2f}, formula plus trees {R['fare exam MAE $ formula plus trees on the leftover']:.2f}", (f"model adds value; a refit line gets {100 * (R['fare exam MAE $ published meter formula'] - R['fare exam MAE $ refitted line (base, mile, minute)']) / (R['fare exam MAE $ published meter formula'] - R['fare exam MAE $ formula plus trees on the leftover']):.0f}% of that gain") if R["fare exam paired high"] < 0 else "formula is enough"),
]
summ = pd.DataFrame(rows, columns=["target", "exam result", "verdict"]); display(summ)
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.axis("off")
import textwrap
cells = [[textwrap.fill(str(c), w) for c, w in zip(r_, (22, 46, 30))] for r_ in summ.values.tolist()]
tab = ax.table(cellText=cells, colLabels=list(summ.columns), loc="center", cellLoc="left", colWidths=[.2, .45, .35]); tab.auto_set_font_size(False); tab.set_fontsize(8.5); tab.scale(1, 3.4)
rep.fig(fig, "summary_table", "Exam-week results in one table: " + "; ".join(f"{a}: {c}" for a, b, c in rows) + ".", S7)
print("figures:", rep.count())
