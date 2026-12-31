# %% [markdown]
# # 03 The sealed comparison
# Only now are returned soil chemistry and published terranes read, from `sealed/published.json`. The claims file
# must still match its hash.
#
# A caveat to keep in mind: the gamma ray abundances were calibrated using highland and meteorite associations
# (Prettyman et al. 2006), and optical iron maps are normally tuned against returned samples, so the Kaguya column
# is the less independent one.

# %%
import sys, json, hashlib
sys.path[:0] = ["../src", "../../.."]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import moonlib as M
from reportkit import Report

R = Report("..")
text = open("../reports/claims.json").read()
assert hashlib.sha256(text.encode()).hexdigest() == open("../reports/claims.sha256").read().strip(), "claims changed after freezing"
C, P = json.loads(text), json.load(open("../sealed/published.json"))
d = M.load_lp()
sharp = M.Sharp()
sites = pd.DataFrame(P["sites"])
scale, E = np.array(C["scale"]), np.array(C["end_members"])
F = M.unmix(d[M.COLS].values / scale, E)
typ = np.where(F.max(1) >= .6, F.argmax(1), 4)

def pixel(lat, lon):
    return int(np.flatnonzero((d.lat0 <= lat) & (d.lat1 > lat) & (d.lon0 <= lon) & (d.lon1 > lon))[0])
ix = [pixel(r.lat, r.lon) for r in sites.itertuples()]
sites["type"] = [(C["types"] + ["mixed"])[typ[i]] for i in ix]

# %% [markdown]
# ## The sample test
# Predictors for each site: the whole Moon average (the naive baseline), the gamma ray pixel over the site, the
# average of the blind province the pixel belongs to, and for iron the sharp map at the site.

# %%
S = "Sample test"
pred = {}
for col in M.COLS:
    glob = M.wmean(d[col], d.w)
    tmean = {t: M.wmean(d[col][typ == t], d.w[typ == t]) for t in np.unique(typ)}
    pred[col] = {"Moon average": np.full(9, glob), "province average": np.array([tmean[typ[i]] for i in ix]), "gamma ray pixel": d[col].values[ix]}
pred["feo"]["sharp map at site"] = sharp.blur(sites.lat.values, sites.lon.values, 0)
TOL = {"feo": 2.0, "tio2": 1.0, "th": 1.0}
grade = lambda err, tol: np.where(np.abs(err) <= tol, 2, np.where(np.abs(err) <= 2*tol, 1, 0))
for col in M.COLS:
    fig, ax = plt.subplots(figsize=(9.5, 4))
    x = np.arange(9)
    ax.bar(x, 2*TOL[col], bottom=sites[col]-TOL[col], width=.8, color="k", alpha=.1, label="hit band")
    ax.plot(x, sites[col], "k_", ms=28, mew=3, label="returned soil")
    ax.errorbar(x-.15, pred[col]["gamma ray pixel"], d["e_"+col].values[ix], fmt="o", color="#440154", capsize=3, label="gamma ray pixel, 1 sigma")
    ax.plot(x+.15, pred[col]["province average"], "s", color="#21918c", label="province average")
    if col == "feo":
        ax.plot(x, pred[col]["sharp map at site"], "D", color="#e8a317", label="sharp map at site")
    ax.set_xticks(x, sites.site, rotation=30, ha="right"); ax.set_ylabel(M.NAMES[col]); ax.legend(fontsize=8, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.2))
    mae = {k: float(np.mean(np.abs(v - sites[col]))) for k, v in pred[col].items()}
    for k, v in mae.items():
        R.result(f"{col} mean abs error, {k}", v)
    g = grade(pred[col]["gamma ray pixel"] - sites[col].values, TOL[col])
    R.result(f"{col} gamma ray hits partial miss", f"{(g==2).sum()} {(g==1).sum()} {(g==0).sum()}")
    R.fig(fig, f"sites_{col}", f"Gamma ray pixels score {(g==2).sum()} hit, {(g==1).sum()} partial, {(g==0).sum()} miss; mean error {mae['gamma ray pixel']:.2f} against {mae['Moon average']:.2f} for the Moon average.", S)

# %%
at = lambda s: int(sites.index[sites.site == s][0])
for key, col, kind, s in (("Apollo 11 TiO2 gamma ray", "tio2", "gamma ray pixel", "Apollo 11"), ("Apollo 14 Th gamma ray", "th", "gamma ray pixel", "Apollo 14"),
                          ("Apollo 15 Th gamma ray", "th", "gamma ray pixel", "Apollo 15"), ("Apollo 16 FeO sharp map", "feo", "sharp map at site", "Apollo 16")):
    R.result(key, float(pred[col][kind][at(s)]))

# %%
names, G = [], []
for col in M.COLS:
    for k, v in pred[col].items():
        names.append(f"{col.replace('feo','FeO').replace('tio2','TiO2').replace('th','Th')}: {k}")
        G.append(grade(v - sites[col].values, TOL[col]))
G = np.array(G)
fig, ax = plt.subplots(figsize=(9.5, 5))
ax.imshow(G, cmap=ListedColormap(["#440154", "#21918c", "#fde725"]), vmin=0, vmax=2, aspect="auto"); ax.grid(False)
ax.set_xticks(range(9), sites.site, rotation=30, ha="right"); ax.set_yticks(range(len(names)), names, fontsize=8)
for i in range(len(names)):
    for j in range(9):
        ax.text(j, i, ["miss", "partial", "hit"][G[i, j]], ha="center", va="center", fontsize=7, color="w" if G[i, j] < 2 else "k")
hits = (G == 2).sum(1)
R.fig(fig, "scorecard_sites", f"The most hits come from '{names[int(hits.argmax())]}' with {hits.max()} of 9.", S)

# %% [markdown]
# ## The scale problem in one picture
# At Apollo 17 the astronauts collected soils a few kilometres apart with very different iron.

# %%
S = "Scoop against footprint"
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for k, (s, v) in enumerate(P["substations_feo"].items()):
    i = sites.index[sites.site == s][0]
    ax.plot([k]*len(v), v, "k_", ms=26, mew=3, label="soil groups at the site" if k == 0 else None)
    ax.errorbar(k+.18, pred["feo"]["gamma ray pixel"][i], d.e_feo.values[ix[i]], fmt="o", color="#440154", label="gamma ray pixel" if k == 0 else None)
    ax.plot(k-.18, pred["feo"]["sharp map at site"][i], "D", color="#e8a317", label="sharp map at site" if k == 0 else None)
ax.set_xticks(range(3), list(P["substations_feo"])); ax.set_ylabel("FeO (wt%)"); ax.legend(fontsize=8)
spread = {s: max(v) - min(v) for s, v in P["substations_feo"].items()}
R.result("Apollo 17 soil FeO spread within site", spread["Apollo 17"])
R.fig(fig, "within_site_spread", f"Soil groups at Apollo 17 differ by {spread['Apollo 17']:.1f} wt% FeO, far more than a single 150 km pixel can express.", S)

# %% [markdown]
# ## How much of the Moon do the nine sites resemble?

# %%
site_z = sites[M.COLS].values / scale
Z = d[M.COLS].values / scale
tol_z = np.array([2*TOL[c] for c in M.COLS]) / scale
near = np.min(np.max(np.abs(Z[:, None] - site_z[None]) / tol_z, axis=2), axis=1)
covered = float(d.w[near <= 1].sum())
fig, ax = M.globe(M.raster(d, np.minimum(near, 4)), "viridis_r", "distance to the closest returned soil (1 = within twice the hit band)", "Ground unlike any returned soil", 0, 4)
R.result("area resembling a returned soil", covered)
R.fig(fig, "sample_coverage", f"{100*covered:.0f}% of the surface is within twice the hit band of some returned soil on all three elements; the rest has no close match among nine sites.", S)

# %% [markdown]
# ## Published terranes
# Rules. PKT: hit if the blind thorium province is on the near side within 45 degrees of 20°N, 25°W (the middle of
# Procellarum and Imbrium) and its mean Th is 4 to 6 ppm; partial if one holds. Highlands: hit if the iron poor soil
# dominates over 40% of the surface with more than half of it on the far side; partial if one holds. South
# Pole-Aitken: hit if the far side iron patch is in the southern half within 30 degrees of the lowest point of the
# topography; partial if only southern. These position numbers come from general knowledge of the place names and
# were set in this notebook, so this part is weaker than the sample test.

# %%
S = "Terranes"
topo = M.load_topo()
i, j = np.unravel_index(topo.argmin(), topo.shape)
low = (-90 + .25*(i+.5), -180 + .25*(j+.5))
th, ip, fp = C["th_region"], C["iron_poor"], C["far_side_iron_patch"]["centre"]
def verdict(a, b):
    return "hit" if a and b else "partial" if a or b else "miss"
d_pkt = float(M.dist_km(*th["centre"], 20, -25) / M.R_KM * 180 / np.pi)
d_spa = float(M.dist_km(*fp, *low) / M.R_KM * 180 / np.pi)
score = [["Procellarum KREEP terrane", f"{th['centre'][0]:.0f}°, {th['centre'][1]:.0f}°E, {th['mean_th']:.1f} ppm, {100*th['area_share']:.0f}% of surface", verdict(d_pkt <= 45, 4 <= th["mean_th"] <= 6)],
         ["Feldspathic highlands terrane", f"{100*ip['area_share']:.0f}% of surface, {100*ip['far_side_part']:.0f}% of it far side", verdict(ip["area_share"] > .4, ip["far_side_part"] > .5)],
         ["South Pole-Aitken terrane", f"{fp[0]:.0f}°, {fp[1]:.0f}°E, {d_spa:.0f}° from the lowest point", "hit" if fp[0] < 0 and d_spa <= 30 else "partial" if fp[0] < 0 else "miss"]]
fig, ax = plt.subplots(figsize=(10, 2.6)); ax.axis("off")
t = ax.table(cellText=score, colLabels=["published terrane", "found blind", "verdict"], loc="center", cellLoc="left", colWidths=[.3, .56, .1]); t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.6)
for r in score:
    R.result("terrane " + r[0], r[2])
R.fig(fig, "scorecard_terranes", f"Terranes: {sum(r[2]=='hit' for r in score)} hit, {sum(r[2]=='partial' for r in score)} partial, {sum(r[2]=='miss' for r in score)} miss.", S)
json.dump({"sites": {n: G[k].tolist() for k, n in enumerate(names)}, "terranes": score}, open("../reports/scorecard.json", "w"), indent=1)

# %%
fig = plt.figure(figsize=(9.5, 5.4)); ax = fig.add_subplot(111, projection="mollweide")
M.mollweide(ax, M.raster(d, d.feo), "viridis", 0, 22, "gamma ray FeO (wt%)", "Where the samples and the findings are")
ax.plot(np.radians(sites.lon), np.radians(sites.lat), "o", mfc="white", mec="k", ms=6)
for (la, lo), m, lab in ((th["centre"], "*", "thorium province"), (fp, "s", "far side iron patch"), (low, "v", "lowest point")):
    ax.plot(np.radians(lo), np.radians(la), m, ms=12, mfc="#d1495b", mec="w", label=lab)
ax.legend(loc="lower left", bbox_to_anchor=(-.02, -.02), fontsize=7)
lon_span = sites.lon.max() - sites.lon.min()
R.fig(fig, "sites_on_map", f"All nine sample sites are on the near side, within {lon_span:.0f} degrees of longitude and {sites.lat.abs().max():.0f} degrees of the equator.", S)
