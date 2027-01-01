# %% [markdown]
# # 03 The sealed comparison
# The claims were frozen at the end of notebook 02. Only now are published values read, from
# `sealed/published.json`, and each rediscovery is scored **hit**, **partial** or **miss** with the rules that
# were frozen with the claims. After the score come the checks: how often the detectors fire on nothing, how
# small a basin they can see, and the held-back blocks of the age model.

# %%
import sys, json, hashlib
sys.path[:0] = ["../src", "../../.."]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.inspection import permutation_importance
from lightgbm import LGBMRegressor
import marslib as M
from reportkit import Report

R = Report("..")
text = open("../reports/claims.json").read()
digest = hashlib.sha256(text.encode()).hexdigest()
assert digest == open("../reports/claims.sha256").read().strip(), "claims changed after freezing"
C = json.loads(text)
P = json.load(open("../sealed/published.json"))
L = M.layers(); topo = L["topo"].astype(float)
S = "Scorecard"
print("claims hash", digest)

# %% [markdown]
# ## Scoring

# %%
score = []
def add(item, ours, theirs, verdict):
    score.append({"item": item, "found": ours, "published": theirs, "verdict": verdict})

c, p = C["lowland_cap"], P["lowland_cap"]
d_cap = M.dist_km(c["lat"], c["lon"], p["lat"], p["lon"]); ang = np.degrees(d_cap/M.R_KM)
lo, hi, fr = p["fraction_low"], p["fraction_high"], c["fraction"]
v = "hit" if ang <= 20 and lo-.03 <= fr <= hi+.03 else "partial" if ang <= 40 and lo-.10 <= fr <= hi+.10 else "miss"
add("low region (two-sided planet)", f"{c['lat']:.0f}°, {c['lon']:.0f}°E, {100*fr:.0f}%", f"{p['lat']}°, {p['lon']}°E, {100*lo:.0f} to {100*hi:.0f}%", v)
h, ph = C["hypsometry"], P["hypsometry"]
m_ = (h["bimodal"] == ph["bimodal"]) + (h["unimodal_after_centre_shift"] == ph["unimodal_after_centre_shift"])
add("two height levels that merge after a centre shift", f"two: {h['bimodal']}, merge: {h['unimodal_after_centre_shift']}", "two: True, merge: True", ["miss", "partial", "hit"][m_])
n_, pn = C["surface_units"]["count"], P["surface_units"]["count"]
add("number of surface materials", str(n_), str(pn), "hit" if n_ == pn else "partial" if abs(n_-pn) == 1 else "miss")
mg, pm = C["magnetic"], P["magnetic"]
dlat = abs(mg["lat"]-pm["lat"]); dlon = abs((mg["lon"]-pm["lon"]+180) % 360 - 180)
mang = np.degrees(M.dist_km(mg["lat"], mg["lon"], pm["lat"], pm["lon"])/M.R_KM)
add("strongest magnetised region", f"{mg['lat']:.0f}°, {mg['lon']:.0f}°E", f"{pm['lat']}°, {pm['lon']}°E box", "hit" if dlat <= pm["half_width_lat"] and dlon <= pm["half_width_lon"] else "partial" if mang <= 60 else "miss")
add("magnetism erased in large basins", str(mg["weak_in_large_basins"]), str(pm["weak_in_large_basins"]), "hit" if mg["weak_in_large_basins"] == pm["weak_in_large_basins"] else "miss")
o = C["oldest_hemisphere"]["hemisphere"]
add("which half is older", o, P["oldest_hemisphere"]["hemisphere"], "hit" if o == P["oldest_hemisphere"]["hemisphere"] else "miss")

# %%
def match_basin(pub, found):
    best = ("miss", None, np.inf)
    for i, f in enumerate(found):
        d_ = M.dist_km(pub["lat"], pub["lon"], f["lat"], f["lon"]); ratio = 2*f["radius_km"]/pub["diameter"]
        v_ = "hit" if d_ <= .25*pub["diameter"] and 1/1.5 <= ratio <= 1.5 else "partial" if d_ <= .5*pub["diameter"] else "miss"
        rank = {"hit": 0, "partial": 1, "miss": 2}
        if (rank[v_], d_) < (rank[best[0]], best[2]):
            best = (v_, i, d_)
    return best

matches = []
for b in P["basins"]:
    vt, it, dt = match_basin(b, C["basins"]); vg, ig, dg = match_basin(b, C["gravity_basins"])
    rank = {"hit": 0, "partial": 1, "miss": 2}
    use_g = (rank[vg], dg) < (rank[vt], dt)
    v_, i_, d_, src = (vg, ig, dg, "gravity") if use_g else (vt, it, dt, "topography")
    f = (C["gravity_basins"] if use_g else C["basins"])[i_] if i_ is not None else None
    matches.append((b, v_, f, d_, src, vt, vg))
    add(f"basin {b['name']}", f"{f['lat']:.0f}°, {f['lon']:.0f}°E, {2*f['radius_km']:,.0f} km ({src}, {f['tier']})" if f and v_ != "miss" else "nothing there",
        f"{b['lat']}°, {b['lon']}°E, {b['diameter']:,} km", v_)
vmatch = []
for v_ in P["volcanoes"]:
    d_ = [M.dist_km(v_["lat"], v_["lon"], f["lat"], f["lon"]) for f in C["volcanoes"]]
    k = int(np.argmin(d_)) if d_ else None
    verdict = "miss" if k is None or d_[k] > 700 else "hit" if d_[k] <= 300 else "partial"
    vmatch.append((v_, verdict, k, d_[k] if k is not None else np.nan))
    add(f"volcano {v_['name']}", f"V{k+1}, {d_[k]:,.0f} km away" if verdict != "miss" else "nothing within 700 km", f"{v_['lat']}°, {v_['lon']}°E", verdict)
sc = pd.DataFrame(score)
display(sc)
sc.to_json("../reports/scorecard.json", orient="records", indent=1)
cnt = sc.verdict.value_counts().reindex(["hit", "partial", "miss"], fill_value=0)
for k, v in cnt.items():
    R.result("score " + k, int(v))

# %%
col = {"hit": "#35b779", "partial": "#fde725", "miss": "#440154"}
fig, ax = plt.subplots(figsize=(11.5, .34*len(sc)+1)); ax.axis("off")
t = ax.table(cellText=sc.values, colLabels=sc.columns, loc="center", cellLoc="left", colWidths=[.36, .32, .24, .08])
t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.35)
for i, v in enumerate(sc.verdict):
    t[i+1, 3].set_facecolor(col[v]); t[i+1, 3].get_text().set_color("w" if v == "miss" else "k")
R.fig(fig, "scorecard", f"Out of {len(sc)} published findings the blind survey scored {cnt.hit} hits, {cnt.partial} partial and {cnt.miss} misses.", S)

# %%
fig, ax = plt.subplots(figsize=(5.5, 3))
ax.bar(cnt.index, cnt.values, color=[col[k] for k in cnt.index]); ax.set_ylabel("findings")
R.fig(fig, "score_totals", f"Counting a partial as half, the score is {cnt.hit + cnt.partial/2:.1f} out of {len(sc)}.", S)

# %% [markdown]
# ## The other side of the score: detections that match nothing published

# %%
def unmatched(found):
    return sum(all(M.dist_km(f["lat"], f["lon"], b["lat"], b["lon"]) > .5*b["diameter"] for b in P["basins"]) for f in found)
ut, ug = unmatched(C["basins"]), unmatched(C["gravity_basins"])
uv = sum(min(M.dist_km(f["lat"], f["lon"], v_["lat"], v_["lon"]) for v_ in P["volcanoes"]) > 700 for f in C["volcanoes"])
R.result("topography bowls matching no listed basin", int(ut)); R.result("gravity highs matching no listed basin", int(ug))
fig, ax = plt.subplots(figsize=(7.5, 3.2))
kinds = ["bowls (topography)", "highs (gravity)", "mountains"]
tot = [len(C["basins"]), len(C["gravity_basins"]), len(C["volcanoes"])]; un = [ut, ug, uv]
ax.barh(kinds, [t_-u_ for t_, u_ in zip(tot, un)], color="#35b779", label="matches a listed feature")
ax.barh(kinds, un, left=[t_-u_ for t_, u_ in zip(tot, un)], color="#bbbbbb", label="matches nothing listed"); ax.set_xlabel("detections"); ax.legend(fontsize=8)
R.fig(fig, "unmatched_detections", f"{ut} of {tot[0]} bowls, {ug} of {tot[1]} gravity highs and {uv} of {tot[2]} mountains match nothing in the short reference list, so a detection on its own is only a candidate.", S)

# %% [markdown]
# ## Side by side on the map

# %%
S = "Side by side"
def base_map(title):
    fig = plt.figure(figsize=(10, 5.6)); ax = fig.add_subplot(111, projection="mollweide")
    M.mollweide(ax, topo, "viridis", -8000, 12000, "elevation (m)", title=title)
    return fig, ax
fig, ax = base_map("Low region: found (white) and published (black dashed)")
for d_, clr, ls in ((c, "white", "-"), (p, "black", "--")):
    ax.plot(M.mx(d_["lon"]), np.radians(d_["lat"]), "*", ms=13, mfc=clr, mec="k")
    frac = d_.get("fraction", (p["fraction_low"]+p["fraction_high"])/2)
    M.circle(ax, d_["lat"], d_["lon"], np.arccos(1-2*frac)*M.R_KM, color=clr, lw=2, ls=ls)
R.fig(fig, "compare_split", f"The found centre is {d_cap:,.0f} km ({ang:.0f} degrees) from the published one.", S)

# %%
fig, ax = base_map("Basins: found (white) and published (black dashed)")
for b, v_, f, d_, src, vt, vg in matches:
    M.circle(ax, b["lat"], b["lon"], b["diameter"]/2, color="black", lw=1.6, ls="--")
    ax.text(M.mx(b["lon"]), np.radians(b["lat"]), b["name"], fontsize=9, ha="center", path_effects=M.STROKE)
    if v_ != "miss":
        M.circle(ax, f["lat"], f["lon"], f["radius_km"], color="white", lw=2)
got = [b["name"] for b, v_, *_ in matches if v_ != "miss"]
R.fig(fig, "compare_basins", f"{len(got)} of {len(matches)} published basins were found at least partly: {', '.join(got) if got else 'none'}.", S)

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
x = np.arange(len(matches)); vals = {"topography": [m_[5] for m_ in matches], "gravity": [m_[6] for m_ in matches]}
num = {"hit": 1, "partial": .5, "miss": .04}
for k, (name, v) in enumerate(vals.items()):
    ax.bar(x + (k-.5)*.38, [num[a] for a in v], .36, label=name, color=["#31688e", "#35b779"][k])
ax.set_xticks(x, [m_[0]["name"] for m_ in matches]); ax.set_yticks([.04, .5, 1], ["miss", "partial", "hit"]); ax.legend()
only_g = [m_[0]["name"] for m_ in matches if m_[5] == "miss" and m_[6] != "miss"]
R.fig(fig, "compare_instruments", f"Basins seen by gravity and missed by topography: {', '.join(only_g) if only_g else 'none'}.", S)

# %%
fig, ax = base_map("Volcanoes: found (white triangles) and published (black rings)")
for f in C["volcanoes"]:
    ax.plot(M.mx(f["lon"]), np.radians(f["lat"]), "^", ms=8, mfc="white", mec="k")
for v_, verdict, k, d_ in vmatch:
    ax.plot(M.mx(v_["lon"]), np.radians(v_["lat"]), "o", ms=15, mfc="none", mec="k", mew=1.5)
    ax.text(M.mx(v_["lon"])+.06, np.radians(v_["lat"])-.09, v_["name"].replace(" Mons", ""), fontsize=7, path_effects=M.STROKE)
nv = sum(v != "miss" for _, v, _, _ in vmatch)
extra = sum(min(M.dist_km(f["lat"], f["lon"], v_["lat"], v_["lon"]) for v_ in P["volcanoes"]) > 700 for f in C["volcanoes"])
R.result("volcanoes found", nv); R.result("mountains matching no published volcano", int(extra))
R.fig(fig, "compare_volcanoes", f"{nv} of {len(vmatch)} published volcanoes were found, and {extra} of the {len(C['volcanoes'])} detected mountains match none of them (crater rims and ridges are the usual suspects).", S)

# %%
fig, ax = base_map("Magnetism: published box and found peak")
x0 = M.mx(pm["lon"]-pm["half_width_lon"]); x1 = M.mx(pm["lon"]+pm["half_width_lon"])
ax.add_patch(Rectangle((x0, np.radians(pm["lat"]-pm["half_width_lat"])), x1-x0, np.radians(2*pm["half_width_lat"]), fill=False, ec="black", ls="--", lw=2))
ax.plot(M.mx(mg["lon"]), np.radians(mg["lat"]), "*", ms=16, mfc="white", mec="k")
R.fig(fig, "compare_magnetic", f"The found peak sits {np.degrees(M.dist_km(mg['lat'], mg['lon'], pm['lat'], pm['lon'])/M.R_KM):.0f} degrees from the middle of the published box.", S)

# %% [markdown]
# ## How often does the basin detector fire on nothing, and what can it not see?
# Both questions use fresh fake planets that played no part in setting the thresholds. The spread and thresholds
# are the ones saved by notebook 02, and every planet goes through the same full detector as the real one:
# degree 1 removed, peaks, then the 10 of 12 sector test. In the second test an artificial bowl with a raised
# rim is dug into a smoother fake planet at a random place.

# %%
S = "Detector checks"
sh = M.SH(90, 180, 360); low = M.SH(90, 90, 180)
power = M.degree_power(sh.analyse(M.block_mean(topo, 2)))
cal = json.load(open("../reports/basin_calibration.json"))

def detector(coeffs):
    coeffs = coeffs.copy(); coeffs[:, 1] = 0
    return M.find_basins(coeffs, low, sh.synth(coeffs), np.array(cal["sd"]), cal["thr50"], cal["thr95"])[0]

unused = [detector(M.random_planet(power, np.random.default_rng(M.SEED+1100+i))) for i in range(100)]
fa95 = float(np.mean([any(c["tier"] == "strong" for c in f) for f in unused]))
fa50 = float(np.mean([len(f) > 0 for f in unused]))
R.result("false alarm rate, strong", fa95); R.result("false alarm rate, tentative", fa50)
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(["strong (aim 5%)", "tentative (aim 50%)"], [100*fa95, 100*fa50], color=["#440154", "#31688e"]); ax.set_ylabel("% of new fake planets with a detection")
R.fig(fig, "false_alarm_rate", f"On 100 unused fake planets the strong tier fires {100*fa95:.0f}% of the time and the tentative tier {100*fa50:.0f}%, with the sector test included.", S)

# %%
LAg, LOg = np.meshgrid(*M.centres(180, 360), indexing="ij")
power[1] = 0
radii, depths = [300, 600, 1000, 1600], [1000, 2000, 4000, 6000]
rec = np.zeros((len(depths), len(radii)))
base = [M.random_planet(power*.5, np.random.default_rng(5000+i)) for i in range(12)]
for j, r in enumerate(radii):
    spots = M.latlon(np.random.default_rng(j).standard_normal((12, 3)))
    for k in range(12):
        x = M.dist_km(spots[0][k], spots[1][k], LAg, LOg)/r
        bowl = np.where(x < 1, -1 + x**2, 0) + .25*np.exp(-((x-1.1)/.25)**2)
        cbowl = sh.analyse(bowl)
        for i, depth in enumerate(depths):
            found = detector(base[k] + depth*cbowl)
            rec[i, j] += any(M.dist_km(spots[0][k], spots[1][k], f["lat"], f["lon"]) < .5*r for f in found)/12
fig, ax = plt.subplots(figsize=(6, 4.2))
im = ax.imshow(rec, cmap="viridis", vmin=0, vmax=1, origin="lower"); ax.grid(False)
ax.set_xticks(range(4), [2*r for r in radii]); ax.set_yticks(range(4), [d/1000 for d in depths]); ax.set_xlabel("bowl diameter (km)"); ax.set_ylabel("bowl depth (km)")
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{100*rec[i,j]:.0f}%", ha="center", va="center", color="w" if rec[i, j] < .5 else "k", fontsize=9)
fig.colorbar(im, ax=ax, label="share recovered")
R.result("recovery of 2000 km, 4 km deep bowls", float(rec[2, 2]))
R.result("recovery of 600 km, 1 km deep bowls", float(rec[0, 0]))
R.fig(fig, "injected_basin_recovery", f"A 2,000 km bowl 4 km deep is recovered {100*rec[2,2]:.0f}% of the time and a 600 km bowl 1 km deep {100*rec[0,0]:.0f}% of the time, which bounds what the survey could have missed.", S)

# %%
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot([2*r for r in radii], 100*rec.mean(0), "o-", color="#440154", label="by diameter (all depths)")
ax.set_xlabel("diameter (km)"); ax.set_ylabel("% recovered"); ax.set_ylim(0, 100)
R.fig(fig, "recovery_by_size", f"Recovery averages {100*rec.mean(0).min():.0f}% at the weakest size and {100*rec.mean(0).max():.0f}% at the best one, so the detector has a preferred scale.", S)

# %% [markdown]
# ## Would the headline results survive other choices?

# %%
S = "Sensitivity"
use = pd.read_pickle(M.CACHE / "provinces.pkl")
Z = ((use[M.FEATURES]-use[M.FEATURES].mean())/use[M.FEATURES].std()).values
ly = use.ly.values
def r2_of(lab):
    s_ = pd.Series(ly)
    return float(1 - ((s_ - s_.groupby(lab).transform("mean"))**2).sum()/((s_ - s_.mean())**2).sum())
ks = range(3, 11)
w = [r2_of(KMeans(k, n_init=5, random_state=0).fit_predict(Z)) for k in ks]
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.plot(ks, w, "o-", color="#440154"); ax.set_xlabel("number of provinces"); ax.set_ylabel("crater witness R$^2$")
R.fig(fig, "sensitivity_k", f"The crater witness stays between {min(w):.2f} and {max(w):.2f} for 3 to 10 provinces.", S)

# %% [markdown]
# The count of surface materials rested on a smoothing width chosen before the run. Here it is varied.

# %%
from scipy.ndimage import gaussian_filter, maximum_filter
a, t = use.albedo.values, use.logti.values
H2 = np.histogram2d(a, t, bins=80, range=[[.08, .33], [1.6, 2.75]])[0]
def humps(sigma, win):
    Hs, xe, ye = gaussian_filter(H2, sigma), np.linspace(.08, .33, 81), np.linspace(1.6, 2.75, 81)
    pk = np.argwhere((Hs == maximum_filter(Hs, size=win)) & (Hs > .05*Hs.max()))
    px = np.array([[(xe[i]+xe[i+1])/2, (ye[j]+ye[j+1])/2] for i, j in pk]); sc2 = np.array([a.std(), t.std()])
    own = np.argmin((((np.c_[a, t][:, None] - px[None])/sc2)**2).sum(-1), 1)
    return int((np.bincount(own, minlength=len(px))/len(own) >= .05).sum())
sig, win = [1.0, 1.5, 2.0, 2.5, 3.0], [5, 9, 13]
grid = np.array([[humps(s_, w_) for s_ in sig] for w_ in win])
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.imshow(grid, cmap="viridis", aspect="auto"); ax.grid(False)
ax.set_xticks(range(len(sig)), sig); ax.set_yticks(range(len(win)), win); ax.set_xlabel("smoothing width (bins)"); ax.set_ylabel("search window (bins)")
for i in range(len(win)):
    for j in range(len(sig)):
        ax.text(j, i, grid[i, j], ha="center", va="center", color="w" if grid[i, j] < grid.mean() else "k")
R.result("settings giving three materials", int((grid == 3).sum())); R.result("settings tried for materials", int(grid.size))
R.fig(fig, "sensitivity_materials", f"Three humps come out in {int((grid == 3).sum())} of {grid.size} settings, with counts from {grid.min()} to {grid.max()}.", S)

# %%
drop = []
for j, name in enumerate(M.FEATURES):
    keep = [i for i in range(len(M.FEATURES)) if i != j]
    lab = KMeans(int(use.prov.max())+1, n_init=10, random_state=M.SEED).fit_predict(Z[:, keep])
    drop.append((name, adjusted_rand_score(use.prov, lab), r2_of(lab)))
dr = pd.DataFrame(drop, columns=["removed", "agreement", "witness"])
display(dr.round(3))
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.barh(dr.removed, 1-dr.agreement, color="#31688e"); ax.set_xlabel("how much the province map changes (1 minus ARI)")
key = dr.loc[dr.agreement.idxmin()]
R.fig(fig, "interpret_leave_layer_out", f"Removing {key.removed} changes the province map most (agreement {key.agreement:.2f}).", "Interpretation")

# %%
from sklearn.ensemble import RandomForestClassifier
half = use.block % 2 == 0
rf = RandomForestClassifier(100, min_samples_leaf=20, random_state=0, n_jobs=1).fit(use[half][M.FEATURES], use[half].prov)
pi = permutation_importance(rf, use[~half][M.FEATURES], use[~half].prov, n_repeats=5, random_state=0, n_jobs=1)
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.barh(M.FEATURES, pi.importances_mean, xerr=pi.importances_std, color="#35b779"); ax.set_xlabel("drop in accuracy when this layer is shuffled")
top_pi = M.FEATURES[int(pi.importances_mean.argmax())]
rankcorr = float(pd.Series(pi.importances_mean, index=M.FEATURES).corr(1 - dr.set_index("removed").agreement, method="spearman"))
R.result("rank agreement of the two interpretation methods", rankcorr)
R.fig(fig, "interpret_permutation", f"A forest that imitates the map leans most on {top_pi}; its ranking agrees with the leave-one-out ranking at rank r {rankcorr:.2f}.", "Interpretation")

# %% [markdown]
# ## The held-back blocks of the age model
# Opened once, here.

# %%
S = "Held-back exam"
params = json.load(open("../reports/final_params.json"))
ex = use[use.exam].copy()
dev = M.clear_of(use[~use.exam], ex)
R.result("exam training points dropped near held-back blocks", int((~use.exam).sum() - len(dev)))
model = LGBMRegressor(n_estimators=150, learning_rate=.03, random_state=0, n_jobs=1, verbose=-1, **params).fit(dev[M.FEATURES], dev.ly)
ex["pred"] = model.predict(ex[M.FEATURES])
ex["base"] = ex.prov.map(dev.groupby("prov").ly.mean())
def r2(d_, col): return float(1 - ((d_.ly-d_[col])**2).mean()/((d_.ly-dev.ly.mean())**2).mean())
blocks = ex.block.unique(); groups = {b: ex[ex.block == b] for b in blocks}
rng = np.random.default_rng(0)
boot = np.array([[r2(s_, "pred"), r2(s_, "base")] for s_ in (pd.concat([groups[b] for b in rng.choice(blocks, len(blocks))]) for _ in range(300))])
ci = np.quantile(boot[:, 0], [.05, .95])
R.result("exam R2", r2(ex, "pred")); R.result("exam R2 low", float(ci[0])); R.result("exam R2 high", float(ci[1])); R.result("exam R2 province averages", r2(ex, "base"))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(boot[:, 0], bins=30, alpha=.8, color="#440154", label="boosted trees"); ax.hist(boot[:, 1], bins=30, alpha=.6, color="#35b779", label="province averages"); ax.set_xlabel("R$^2$ on held-back blocks, block resamples"); ax.legend()
R.fig(fig, "exam_bootstrap", f"On the {len(blocks)} held-back blocks the model scores R$^2$ {r2(ex,'pred'):.2f} (90% range {ci[0]:.2f} to {ci[1]:.2f}) against {r2(ex,'base'):.2f} for province averages.", S)

# %%
q = pd.qcut(ex.pred, 10, labels=False, duplicates="drop")
g = ex.groupby(q)[["pred", "ly"]].mean()
fig, ax = plt.subplots(figsize=(5, 4.6))
ax.plot(g.pred, g.ly, "o-", color="#440154"); lim = [g.min().min(), g.max().max()]; ax.plot(lim, lim, "k:")
ax.set_xlabel("predicted log N(16), mean of each tenth"); ax.set_ylabel("observed")
gap = float((g.pred-g.ly).abs().mean())
R.result("exam calibration gap, log10 units", gap)
R.fig(fig, "exam_calibration", f"Predicted and observed crowding differ by {gap:.2f} in log10 units on average across tenths, a factor of {10**gap:.2f}.", S)

# %%
ex["band"] = pd.cut(ex.lat, [-90, -40, 0, 40, 90], labels=["far south", "south", "north", "far north"])
eg = ex.assign(e=(ex.pred-ex.ly).abs()).groupby("band", observed=False).e.mean()
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.bar(eg.index.astype(str), eg.values, color="#31688e"); ax.set_ylabel("mean absolute error, log10")
R.fig(fig, "exam_subgroups", f"The error is largest in the {eg.idxmax()} band ({eg.max():.2f}) and smallest in the {eg.idxmin()} band ({eg.min():.2f}).", S)

# %%
pi2 = permutation_importance(model, ex[M.FEATURES], ex.ly, n_repeats=5, random_state=0, n_jobs=1)
loo = [r2(ex, "pred") - r2(ex.assign(p2=LGBMRegressor(n_estimators=150, learning_rate=.03, random_state=0, n_jobs=1, verbose=-1, **params).fit(dev[[f for f in M.FEATURES if f != n]], dev.ly).predict(ex[[f for f in M.FEATURES if f != n]])), "p2") for n in M.FEATURES]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
axs[0].barh(M.FEATURES, pi2.importances_mean, color="#440154"); axs[0].set_xlabel("R$^2$ lost when shuffled")
axs[1].barh(M.FEATURES, loo, color="#21918c"); axs[1].set_xlabel("R$^2$ lost when retrained without it")
a_, b_ = M.FEATURES[int(np.argmax(pi2.importances_mean))], M.FEATURES[int(np.argmax(loo))]
R.fig(fig, "exam_interpretation", f"Shuffling points to {a_} and retraining without a layer points to {b_}" + ("; both methods agree." if a_ == b_ else "; they differ because layers share information."), "Interpretation")
