# %% [markdown]
# # 02 Footprint, soil types and frozen claims
# Lunar soil is a mixture: impacts keep throwing material across boundaries. Orbit then blurs it again. So we
# 1. measure how wide the blur is and what it does to a sharp map,
# 2. find a few **end members** (the most extreme soils) and describe every pixel as fractions of them,
# 3. write every claim to a file and take its hash. No sample or published value is read here.

# %%
import sys, json, hashlib
sys.path[:0] = ["../src", "../../.."]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
import moonlib as M
from reportkit import Report

R = Report("..")
d = M.load_lp()
sharp = M.Sharp()
band = d[d.lat.abs() < 45].reset_index(drop=True)
rng = np.random.default_rng(0)

# %% [markdown]
# ## A. How wide is the gamma ray blur?
# Blur the sharp iron map by different widths and see which width lands closest to the gamma ray map. A straight
# line (gain and offset) is fitted each time, because the two methods are calibrated differently.

# %%
S = "Footprint"
widths = [0, 30, 60, 90, 120, 150, 180, 220, 270, 340, 420, 520, 650]
w = band.w.values / band.w.sum()
fits, blurred = [], {}
for f in widths:
    b = sharp.blur(band.lat.values, band.lon.values, f); blurred[f] = b
    a, c = np.polyfit(b, band.feo, 1, w=np.sqrt(w))
    fits.append(np.sqrt(np.sum(w * (a*b + c - band.feo)**2)))
best = widths[int(np.argmin(fits))]
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(widths, fits, "o-", color="#440154"); ax.axvline(best, color="k", ls=":")
ax.set_xlabel("blur width, full width at half maximum (km)"); ax.set_ylabel("mismatch with gamma ray FeO (wt%)")
R.result("best blur width km", best); R.result("mismatch unblurred", float(fits[0])); R.result("mismatch at best width", float(min(fits)))
edge = " This is the widest width tried, so the true best may be wider still." if best == widths[-1] else ""
R.fig(fig, "footprint_width", f"A blur of {best} km fits best: mismatch {min(fits):.2f} wt% against {fits[0]:.2f} with no blur, and {fits[widths.index(150)]:.2f} at the nominal 150 km.{edge}", S)

# %%
foot = 150   # the nominal width of the instrument, the one hypothesis H3 was written for
fig, axs = plt.subplots(3, 1, figsize=(9, 10), subplot_kw={"projection": "mollweide"})
for ax, (v, t) in zip(axs, ((blurred[0], "sharp map sampled at pixel centres"), (blurred[foot], f"sharp map blurred to {foot} km"), (band.feo.values, "gamma ray FeO"))):
    g = M.raster(band, v)
    im = M.mollweide(ax, g, "viridis", 0, 22, title=t, cbar=False)
fig.colorbar(im, ax=axs, shrink=.6, label="FeO (wt%)")
R.fig(fig, "three_iron_maps", f"After a {foot} km blur the sharp map tracks the gamma ray map with correlation {M.wcorr(blurred[foot], band.feo.values, w):.2f}.", S)

# %%
bins = np.arange(0, 25, 1)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for v, t, col in ((blurred[0], "sharp", "#440154"), (blurred[foot], f"sharp blurred to {foot} km", "#21918c"), (band.feo.values, "gamma ray", "#fde725")):
    ax.stairs(100*np.histogram(v, bins, weights=w)[0], bins, label=t, color=col, lw=2)
ax.axvspan(9, 13, color="k", alpha=.07); ax.set_xlabel("FeO (wt%)"); ax.set_ylabel("% of area between 45S and 45N"); ax.legend()
ms = lambda v: float(100*w[(v >= 9) & (v < 13)].sum())
made = float(100*w[(blurred[foot] >= 9) & (blurred[foot] < 13) & ((blurred[0] < 9) | (blurred[0] >= 13))].sum())
R.result("middle FeO share sharp pct", ms(blurred[0])); R.result("middle FeO share blurred pct", ms(blurred[foot]))
R.result("share of middle ground made by blur", made / ms(blurred[foot]))
R.fig(fig, "blur_histogram", f"Of the area that reads 9 to 13 wt% after blurring, {100*made/ms(blurred[foot]):.0f}% reads outside that range on the sharp map.", S)

# %% [markdown]
# ## B. Blind soil types
# Features: FeO, TiO2, Th, each divided by its spread. Baseline first (k-means), then mixtures.

# %%
S = "Soil types"
scale = np.array([np.sqrt(M.wmean((d[c]-M.wmean(d[c], d.w))**2, d.w)) for c in M.COLS])
Z = d[M.COLS].values / scale
ks = range(2, 8); stab = []
for k in ks:
    ari = []
    for rep in range(4):
        i = rng.permutation(len(Z))
        a, b = (KMeans(k, n_init=4, random_state=rep).fit(Z[h], sample_weight=d.w.values[h]).predict(Z) for h in np.array_split(i, 2))
        ari.append(adjusted_rand_score(a, b))
    stab.append(np.mean(ari))
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(ks, stab, "o-", color="#31688e"); ax.set_xlabel("number of k-means groups"); ax.set_ylabel("agreement between halves (ARI)")
R.fig(fig, "kmeans_stability", f"k-means repeats itself at {min(stab):.2f} to {max(stab):.2f} agreement for 2 to 7 groups, so stability alone does not pick a number of soil types.", S)

# %% [markdown]
# Four end members are the most that three measurements can pin down (a tetrahedron). The search looks for the four
# pixels that span the biggest one. Values are first clipped at the 0.2% and 99.8% points to stop single noisy
# pixels from becoming a soil type. A pixel gets a type only if one end member is at least 60% of it.

# %%
Zc = np.clip(Z, np.quantile(Z, .002, axis=0), np.quantile(Z, .998, axis=0))
E = M.extremes(Zc)
vals = E * scale
# order by rule: poorest in iron, then richest in Th, then of the other two the richer in TiO2
low = int(vals[:, 0].argmin()); rest = [i for i in range(4) if i != low]
kth = max(rest, key=lambda i: vals[i, 2]); rest.remove(kth)
rest.sort(key=lambda i: -vals[i, 1])
order = [low, kth] + rest
E, vals = E[order], vals[order]
TYPES = ["iron poor", "thorium rich", "iron and titanium rich", "iron rich, low titanium"]
F = M.unmix(Zc, E)
typ = np.where(F.max(1) >= .6, F.argmax(1), 4)
colors = ["#fde725", "#d1495b", "#440154", "#21918c", "#c8c8c8"]
fig, axs = plt.subplots(1, 3, figsize=(10, 3.4))
for ax, k in zip(axs, range(3)):
    ax.bar(range(4), vals[:, k], color=colors[:4]); ax.set_title(M.NAMES[M.COLS[k]]); ax.set_xticks(range(4), ["A", "B", "C", "D"])
fig.legend(handles=[Patch(color=colors[i], label=f"{'ABCD'[i]}: {TYPES[i]}") for i in range(4)], loc="lower center", ncol=4, frameon=False, fontsize=8, bbox_to_anchor=(.5, -.08))
R.result("end members FeO TiO2 Th", "; ".join(f"{'ABCD'[i]} {v[0]:.1f} {v[1]:.1f} {v[2]:.1f}" for i, v in enumerate(vals)))
R.fig(fig, "end_members", f"The search found soils at {', '.join(f'{v[0]:.0f}/{v[1]:.1f}/{v[2]:.0f}' for v in vals)} (FeO wt% / TiO2 wt% / Th ppm).", S)

# %%
fig, axs = plt.subplots(2, 2, figsize=(11, 6.8), subplot_kw={"projection": "mollweide"})
for ax, i in zip(axs.ravel(), range(4)):
    im = M.mollweide(ax, M.raster(d, F[:, i]), "magma", 0, 1, title=f"{'ABCD'[i]}: {TYPES[i]}", cbar=False)
    ax.set_xticklabels([]); ax.set_yticklabels([])
fig.colorbar(im, ax=axs, shrink=.7, label="fraction of the pixel")
mf = [float((F[:, i]*d.w).sum()) for i in range(4)]
for i in range(4):
    R.result(f"mean fraction {'ABCD'[i]}", mf[i])
R.fig(fig, "fraction_maps", f"Averaged over the whole Moon the mixture is {', '.join(f'{100*m:.0f}% {l}' for m, l in zip(mf, 'ABCD'))}.", S)

# %%
share = [float(d.w[typ == i].sum()) for i in range(5)]
fig = plt.figure(figsize=(9.5, 5.4)); ax = fig.add_subplot(111, projection="mollweide")
M.mollweide(ax, M.raster(d, typ), ListedColormap(colors), -.5, 4.5, cbar=False, title="Soil provinces (grey: no type reaches 60%)")
ax.legend(handles=[Patch(color=colors[i], label=(TYPES + ["mixed"])[i]) for i in range(5)], loc="lower center", bbox_to_anchor=(.5, -.18), ncol=3, frameon=False, fontsize=8)
R.result("area mixed", share[4])
for i in range(4):
    R.result(f"area dominated by {'ABCD'[i]}", share[i])
R.fig(fig, "province_map", f"{100*share[0]:.0f}% of the surface is dominated by the iron poor soil and {100*share[4]:.0f}% is left as mixed.", S)

# %% [markdown]
# The mixture map came out mostly one colour, because the four extreme pixels are far more extreme than ordinary
# ground. This k-means map was added after seeing that, to give a readable set of provinces. It takes no part in
# the frozen claims or the scoring.

# %%
km = KMeans(4, n_init=10, random_state=0).fit(Z, sample_weight=d.w.values)
cent = km.cluster_centers_ * scale
rank = np.argsort(cent[:, 0])
lab = np.argsort(rank)[km.labels_]
kc = ["#fde725", "#21918c", "#440154", "#d1495b"]
fig = plt.figure(figsize=(9.5, 5.4)); ax = fig.add_subplot(111, projection="mollweide")
M.mollweide(ax, M.raster(d, lab), ListedColormap(kc), -.5, 3.5, cbar=False, title="Four k-means provinces")
ax.legend(handles=[Patch(color=kc[i], label=f"FeO {cent[r,0]:.1f}, TiO2 {cent[r,1]:.1f}, Th {cent[r,2]:.1f}: {100*d.w[lab==i].sum():.0f}%") for i, r in enumerate(rank)], loc="lower center", bbox_to_anchor=(.5, -.18), ncol=2, frameon=False, fontsize=8)
R.fig(fig, "kmeans_provinces", f"k-means splits the Moon into provinces holding {', '.join(f'{100*d.w[lab==i].sum():.0f}%' for i in range(4))} of the surface, from the iron poorest to the iron richest.", S)

# %%
resid = np.sqrt((((F @ E) - Zc)**2).mean(1))
fig, ax = M.globe(M.raster(d, resid), "magma", "misfit (in units of each element's spread)", "What four soils cannot explain", 0, float(np.quantile(resid, .99)))
R.result("median unmixing misfit", float(np.median(resid)))
R.fig(fig, "misfit_map", f"The typical misfit is {np.median(resid):.3f} of an element's spread; {100*d.w[resid > .25].sum():.1f}% of the surface misses by more than a quarter.", S)

# %%
err = d[["e_feo", "e_tio2", "e_th"]].values / scale
runs = np.array([np.where((f := M.unmix(Z + rng.normal(0, 1, Z.shape)*err, E)).max(1) >= .6, f.argmax(1), 4) for _ in range(20)])
keep = (runs == typ).mean(0)
fig, ax = M.globe(M.raster(d, keep), "viridis", "share of noisy redraws with the same label", "How firm each label is", 0, 1)
firm = float(d.w[keep >= .9].sum())
R.result("area with firm label", firm)
R.fig(fig, "label_firmness", f"Adding the stated errors 20 times, {100*firm:.0f}% of the surface keeps its label in at least 18 runs.", S)

# %% [markdown]
# ## C. Freeze the claims and the scoring rules

# %%
S = "Frozen claims"
th_type = typ == 1
th_w = d.w.values * th_type
centre = lambda wt: (M.xyz(d.lat.values, d.lon.values) * wt[:, None]).sum(0)
def latlon(v):
    v = v / np.linalg.norm(v)
    return [float(np.degrees(np.arcsin(v[2]))), float(np.degrees(np.arctan2(v[1], v[0])))]
far_iron = d.w.values * ((d.lon.abs() > 90) & (d.feo > np.quantile(d.feo[d.lon.abs() > 90], .9))).values
claims = {
    "scale": scale.tolist(), "end_members": E.tolist(), "types": TYPES,
    "th_region": {"area_share": float(d.w[th_type].sum()), "centre": latlon(centre(th_w)), "mean_th": M.wmean(d.th[th_type], d.w[th_type])},
    "iron_poor": {"area_share": share[0], "far_side_part": float(d.w[(typ == 0) & (d.lon.abs() > 90)].sum() / max(share[0], 1e-9))},
    "far_side_iron_patch": {"centre": latlon(centre(far_iron))},
    "scoring_rules": {
        "sites": "per element: hit if |predicted - sample| is within FeO 2, TiO2 1 wt%, Th 1 ppm; partial within twice that; else miss",
        "terranes": "three published terranes, rules in notebook 03"},
}
text = json.dumps(claims, indent=1, sort_keys=True)
open("../reports/claims.json", "w").write(text)
digest = hashlib.sha256(text.encode()).hexdigest()
open("../reports/claims.sha256", "w").write(digest + "\n")
R.result("claims sha256", digest[:16])
tc, fc = claims["th_region"]["centre"], claims["far_side_iron_patch"]["centre"]
rows = [["thorium rich province", f"{100*claims['th_region']['area_share']:.0f}% of surface near {tc[0]:.0f}°, {tc[1]:.0f}°E, mean {claims['th_region']['mean_th']:.1f} ppm"],
        ["iron poor highlands", f"{100*share[0]:.0f}% of surface, {100*claims['iron_poor']['far_side_part']:.0f}% of it far side"],
        ["far side iron rich patch", f"centre {fc[0]:.0f}°, {fc[1]:.0f}°E"]]
fig, ax = plt.subplots(figsize=(9, 2.4)); ax.axis("off")
t = ax.table(cellText=rows, colLabels=["claim", "value"], loc="center", cellLoc="left", colWidths=[.28, .72]); t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.6)
R.fig(fig, "frozen_claims", f"Claims frozen with hash {digest[:12]} before any sample or published value was read by the code.", S)
