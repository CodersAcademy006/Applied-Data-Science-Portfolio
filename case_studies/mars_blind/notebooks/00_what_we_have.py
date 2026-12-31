# %% [markdown]
# # 00 What we have
# Six kinds of measurement of one planet, taken from orbit, and nothing else. The job of the whole study is to
# work out what sort of world this is from these grids. No names, no textbook facts.
#
# | Layer | Instrument and product | What a number means |
# |---|---|---|
# | Elevation | MOLA laser altimeter, MEGDR 16 pixels per degree | metres above the areoid (the "sea level" surface of equal gravity) |
# | Local relief | from the same MOLA grid | spread of heights inside each half degree cell |
# | Albedo | TES, Lambert bolometric albedo, 8 pixels per degree | share of sunlight reflected |
# | Thermal inertia | TES night temperatures (Putzig), 20 pixels per degree | how slowly the ground cools: dust is low, rock is high |
# | Magnetic field | MGS MAG/ER filtered radial field, 1 degree | change of the field along the orbit, a sign of magnetised crust |
# | Gravity | GMM-3 spherical harmonic model (radio tracking) | pull that is stronger or weaker than a smooth planet |
# | Craters | Robbins catalogue from the USGS service | position and diameter of each impact crater |
#
# Everything is public NASA or USGS data. `get_data.py` fetches it and writes sizes and checksums to
# `reports/data_manifest.json`.

# %%
import sys, json
sys.path[:0] = ["../src", "../../.."]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import marslib as M
from reportkit import Report

R = Report("..")
S = "What we have"
W = M.cell_area_weights()

# %% [markdown]
# ## Raw files first
# The first values of each binary file as stored, before any processing, so the units are visible.

# %%
man = json.load(open("../reports/data_manifest.json"))
display(pd.DataFrame({k: {"MB": round(v["bytes"] / 1e6, 2), "sha256": v["sha256"][:16]} for k, v in man.items()}).T)
print("MOLA, first row, metres:", np.fromfile(M.RAW / "megt90n000eb.img", ">i2", 8))
print("TES albedo, middle row:", np.fromfile(M.RAW / "global_albedo_8ppd.img", "<f4")[720 * 2880:720 * 2880 + 6])
with open(M.RAW / "gmm3_120_sha.tab") as f:
    for _ in range(5):
        print(f.readline().rstrip()[:110])
craters = M.read_craters()
display(craters.head())
display(craters.describe().round(2))
R.result("craters in catalogue", int(len(craters)))
R.result("smallest crater diameter km", float(craters.diamkm.min()))

# %%
L = M.layers()
topo = L["topo"]
R.result("lowest cell m", float(topo.min()))
R.result("highest cell m", float(topo.max()))

def one_map(key, name, cmap, label, title, take, vmin=None, vmax=None, norm=None, data=None):
    g = L[key] if data is None else data
    fig = plt.figure(figsize=(9, 5.2))
    ax = fig.add_subplot(111, projection="mollweide")
    M.mollweide(ax, g, cmap, vmin, vmax, label, norm=norm, title=title)
    R.fig(fig, name, take, S)

q = lambda g, p: float(M.wquantile(g, W, p))
one_map("topo", "map_elevation", "viridis", "elevation above the areoid (m)", "MOLA elevation",
        f"Heights run from {topo.min()/1000:.1f} to {topo.max()/1000:.1f} km at half degree resolution, and half of the surface lies below {q(topo, .5)/1000:.2f} km.",
        vmin=-8000, vmax=12000)

# %%
one_map("rough", "map_relief", "magma", "spread of height inside 0.5 degree cell (m)", "Local relief from MOLA",
        f"Typical cell relief is {q(L['rough'], .5):.0f} m; the roughest 5% of the surface exceeds {q(L['rough'], .95):.0f} m.",
        norm=LogNorm(10, 1500))

# %%
one_map("albedo", "map_albedo", "gray", "Lambert albedo (unitless)", "TES albedo",
        f"Brightness is patchy: the darkest tenth of the surface is below {q(L['albedo'], .1):.3f} and the brightest tenth above {q(L['albedo'], .9):.3f}.",
        vmin=.08, vmax=.33)

# %%
ti = L["ti"]
one_map("ti", "map_thermal_inertia", "inferno", "thermal inertia (J m$^{-2}$ K$^{-1}$ s$^{-1/2}$)", "TES thermal inertia (white: no data)",
        f"Thermal inertia has a median of {q(ti, .5):.0f} and is missing over {100*(1-np.sum(W*np.isfinite(ti))):.1f}% of the area.",
        vmin=50, vmax=450)

# %%
amag = np.abs(L["mag"])
one_map("mag", "map_magnetic", "magma", "|change in radial field| per degree (nT)", "MGS magnetic signal",
        f"Magnetic signal is concentrated: the strongest 10% of the area holds {100*np.sum(W*amag*(amag > q(amag, .9)))/np.sum(W*amag):.0f}% of the total.",
        data=np.maximum(amag, .3), norm=LogNorm(.3, 100))

# %%
one_map("freeair", "map_freeair", "berlin", "free-air gravity anomaly (mGal), flattening removed", "GMM-3 free-air gravity to degree 90",
        f"Gravity departs from a smooth planet by up to {np.abs(L['freeair']).max():.0f} mGal; the area weighted spread is {M.wstd(L['freeair'], W):.0f} mGal.",
        vmin=-500, vmax=500)

# %%
one_map("bouguer", "map_bouguer", "berlin", "Bouguer anomaly (mGal)", "Gravity after removing the pull of the hills (rock density 2900 kg/m$^3$)",
        f"Once the visible topography is subtracted the spread is {M.wstd(L['bouguer'], W):.0f} mGal; negative values point to thicker light crust under the ground.",
        vmin=-700, vmax=700)

# %% [markdown]
# ## Craters
# Each dot is one crater of 20 km or more. Smaller ones are far too many to plot as dots.

# %%
big = craters[craters.diamkm >= 20]
fig = plt.figure(figsize=(9, 4.8))
ax = fig.add_subplot(111, projection="mollweide")
ax.scatter(M.mx(big.lon_e), np.radians(big.lat), s=(big.diamkm / 40)**2, c="k", alpha=.35, lw=0)
ax.grid(alpha=.3)
ax.set_xticks(np.radians([-120, -60, 0, 60, 120]))
ax.set_xticklabels([f"{x}°E" for x in (60, 120, 180, 240, 300)], fontsize=7)
M.tidy_ticks(ax)
ax.set_title("Craters of 20 km and larger (dot size follows diameter)", pad=10)
south = float((big.lat < 0).mean())
R.fig(fig, "map_craters", f"Of {len(big):,} craters at least 20 km wide, {100*south:.0f}% sit south of the equator.", S)

# %% [markdown]
# ## The planet as a globe
# The same elevation grid seen from four directions, lit from the north west so that shape is readable.

# %%
shade = M.hillshade(topo)
fig, axs = plt.subplots(2, 2, figsize=(8.4, 8.4))
for ax, (la, lo) in zip(axs.ravel(), [(0, 0), (0, 90), (0, 180), (0, 270)]):
    sm = M.shaded_globe(ax, topo, shade, la, lo, "viridis", -8000, 12000)
fig.colorbar(sm, ax=axs, shrink=.6, label="elevation (m)")
faces = [float(M.wmean(np.where(np.abs((M.LON[None, :] - lo + 180) % 360 - 180) < 90, topo, np.nan), W)) for lo in (0, 90, 180, 270)]
R.fig(fig, "globes_equator", f"Mean elevation of the four faces runs from {min(faces)/1000:.2f} to {max(faces)/1000:.2f} km, so the planet looks different depending on where you stand.", S)

# %%
fig, axs = plt.subplots(1, 2, figsize=(8.6, 4.4))
for ax, la in zip(axs, (90, -90)):
    sm = M.shaded_globe(ax, topo, shade, la, 0, "viridis", -8000, 12000)
fig.colorbar(sm, ax=axs, shrink=.7, label="elevation (m)")
nm, sm_ = M.wmean(np.where(M.LAT[:, None] > 45, topo, np.nan), W), M.wmean(np.where(M.LAT[:, None] < -45, topo, np.nan), W)
R.result("mean elevation north of 45N m", round(nm)); R.result("mean elevation south of 45S m", round(sm_))
R.fig(fig, "globes_poles", f"North of 45°N the mean height is {nm/1000:.2f} km and south of 45°S it is {sm_/1000:.2f} km, a gap of {(sm_-nm)/1000:.1f} km between the two polar views.", S)

# %% [markdown]
# ## Values of each layer
# Histograms weighted by area: a cell near the pole covers far less ground than one at the equator.

# %%
fig, axs = plt.subplots(2, 3, figsize=(11, 6))
for ax, (k, lab, rng) in zip(axs.ravel(), [("topo", "elevation (m)", (-9000, 12000)), ("albedo", "albedo", (.07, .35)),
        ("ti", "thermal inertia (SI units)", (0, 600)), ("rough", "local relief (m)", (0, 800)),
        ("freeair", "free-air gravity (mGal)", (-400, 600)), ("bouguer", "Bouguer gravity (mGal)", (-700, 800))]):
    m = np.isfinite(L[k])
    ax.hist(L[k][m], bins=100, range=rng, weights=W[m] * 100, color="#31688e")
    ax.set_xlabel(lab); ax.set_ylabel("% of surface")
fig.tight_layout()
peaks = np.histogram(topo, bins=40, range=(-8000, 12000), weights=W)[0]
n_peaks = int(sum((peaks[i] > peaks[i-1]) and (peaks[i] > peaks[i+1]) and peaks[i] > .02 for i in range(1, 39)))
R.fig(fig, "layer_histograms", f"The elevation histogram shows {n_peaks} main peaks in 500 m bins, while the gravity layers have a single hump with long tails.", S)

# %%
fig, ax = plt.subplots(figsize=(7, 4))
bins = np.logspace(0, np.log10(500), 40)
ax.hist(craters.diamkm, bins=bins, color="#35b779")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("crater diameter (km)"); ax.set_ylabel("craters in bin")
R.fig(fig, "crater_sizes", f"Small craters dominate: {100*(craters.diamkm < 5).mean():.0f}% are under 5 km and only {int((craters.diamkm >= 100).sum()):,} reach 100 km.", S)

# %% [markdown]
# ## Why the projection matters
# A flat latitude by longitude picture stretches the poles. Below, circles of the same real size (1,000 km
# radius) are drawn at several latitudes on a plain grid and on the equal-area Mollweide map used here.

# %%
fig = plt.figure(figsize=(11, 3.8))
a1 = fig.add_subplot(121); a2 = fig.add_subplot(122, projection="mollweide")
for la in (0, 30, 60):
    c = M.xyz(la, 180); e1 = np.cross([0, 0, 1], c); e1 /= np.linalg.norm(e1); e2 = np.cross(c, e1)
    t = np.linspace(0, 2*np.pi, 200); a = 1000 / M.R_KM
    y, x = M.latlon(np.cos(a)*c + np.sin(a)*(np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2)))
    a1.plot(x, y, color="#440154")
    M.circle(a2, la, 180, 1000, color="#440154")
a1.set_xlim(90, 270); a1.set_ylim(-20, 80); a1.set_aspect("equal")
a1.set_xlabel("east longitude (degrees)"); a1.set_ylabel("latitude (degrees)"); a1.set_title("plain latitude-longitude grid")
a2.grid(alpha=.3); a2.set_xticklabels([]); M.tidy_ticks(a2); a2.set_title("Mollweide: areas are true", pad=10)
R.fig(fig, "projection_distortion", f"On the plain grid the circle at 60° looks {1/np.cos(np.radians(60)):.1f} times wider than at the equator although both cover the same ground.", S)

# %%
rows = []
for k, lab in [("topo", "elevation (m)"), ("albedo", "albedo"), ("ti", "thermal inertia"), ("rough", "relief (m)")]:
    plain = float(np.nanmean(L[k])); area = M.wmean(L[k], W)
    rows.append((lab, plain, area, 100*(plain-area)/M.wstd(L[k], W)))
tab = pd.DataFrame(rows, columns=["layer", "plain mean of cells", "area weighted mean", "error in standard deviations %"])
display(tab.round(3))
fig, ax = plt.subplots(figsize=(7, 3.2))
ax.barh(tab.layer, tab["error in standard deviations %"], color="#21918c")
ax.axvline(0, color="k", lw=.8); ax.set_xlabel("plain mean minus area weighted mean, % of the layer's spread")
worst = tab.loc[tab["error in standard deviations %"].abs().idxmax()]
R.fig(fig, "area_weighting_error", f"Averaging cells without area weights shifts {worst.layer} by {abs(worst['error in standard deviations %']):.0f}% of its spread, so every statistic here is area weighted.", S)
