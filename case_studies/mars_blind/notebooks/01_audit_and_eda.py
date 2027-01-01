# %% [markdown]
# # 01 Audit and first look
# Check every layer before believing it, then write down guesses about the planet and test them.

# %%
import sys, json
sys.path[:0] = ["../src", "../../.."]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.mixture import GaussianMixture
import marslib as M
from reportkit import Report

R = Report("..")
S, H = "Audit", "Hypotheses"
W = M.cell_area_weights()
L = M.layers()
craters = M.read_craters()

# %% [markdown]
# ## Which way round is the thermal inertia file?
# Its text header says longitude runs "0 to 360 West" and says nothing about row order. Guessing wrong would
# mirror the whole planet and everything would still look plausible. The dust pattern gives a check: the albedo
# file has a proper label, and the right orientation should line up with it far better than the other three.

# %%
scores = json.loads(str(L["ti_scores"]))
best = str(L["ti_orientation"])
ti_raw = M.read_ti20()
fig, axs = plt.subplots(2, 2, figsize=(10, 5.6), subplot_kw={"projection": "mollweide"})
for ax, (name, fn) in zip(axs.ravel(), M.TI_ORIENTATIONS.items()):
    g = M.block_mean(fn(ti_raw).astype(np.float32), 10, 0)
    M.mollweide(ax, g, "inferno", 50, 450, cbar=False, title=f"{name}: |r| with albedo {scores[name]:.2f}")
    ax.set_xticklabels([]); ax.set_yticklabels([])
second = sorted(scores.values())[-2]
R.result("thermal inertia orientation", best)
R.result("thermal inertia albedo correlation, chosen", scores[best])
R.result("thermal inertia albedo correlation, next best", second)
R.fig(fig, "ti_orientation_test", f"The '{best}' reading matches the albedo pattern with |r| {scores[best]:.2f} against {second:.2f} for the next best, so that one is used.", S)
del ti_raw

# %% [markdown]
# ## Holes and filled values

# %%
miss_ti = ~np.isfinite(L["ti"]); zero_mag = L["mag"] == 0
code = np.where(miss_ti, 1, 0) + np.where(zero_mag, 2, 0)
fig = plt.figure(figsize=(9, 4.6)); ax = fig.add_subplot(111, projection="mollweide")
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
cols = ["#eeeeee", "#440154", "#fde725", "#21918c"]
M.mollweide(ax, code, ListedColormap(cols), -.5, 3.5, cbar=False, title="Cells with no measurement")
ax.legend(handles=[Patch(color=c, label=l) for c, l in zip(cols[1:], ["no thermal inertia", "magnetic value exactly zero", "both"])], loc="lower center", bbox_to_anchor=(.5, -.18), ncol=3, fontsize=8, frameon=False)
R.fig(fig, "missing_data", f"Thermal inertia is missing over {100*W[miss_ti].sum():.1f}% of the area and the magnetic map is exactly zero over {100*W[zero_mag].sum():.1f}%, mostly near the poles.", S)

# %%
t16 = M.read_topo16()
lo16, hi16 = float(t16.min()), float(t16.max()); del t16
fig, ax = plt.subplots(figsize=(7, 3.2))
for k, (a, b) in enumerate([(lo16, hi16), (float(L["topo"].min()), float(L["topo"].max()))]):
    ax.plot([a/1000, b/1000], [k, k], lw=8, color=["#440154", "#21918c"][k])
    ax.text((a + b)/2000, k + .2, f"{a/1000:.2f} to {b/1000:.2f} km", ha="center", fontsize=8)
ax.axvline(-8.177, color="k", ls=":"); ax.axvline(21.171, color="k", ls=":")
ax.set_ylim(-.4, 1.5); ax.set_yticks([0, 1], ["native 16 ppd", "0.5 degree means"]); ax.set_xlim(-10, 28); ax.set_xlabel("elevation (km); dotted lines: range printed in the file label")
R.fig(fig, "topo_range_check", f"The native grid spans {lo16/1000:.2f} to {hi16/1000:.2f} km, matching the label to within {max(abs(lo16+8177), abs(hi16-21171))} m, and averaging cuts the highest point by {(hi16-L['topo'].max())/1000:.1f} km.", S)

# %% [markdown]
# ## How far can the gravity model be trusted?
# Each coefficient comes with an uncertainty. Once the uncertainty is as big as the signal, finer detail is noise.

# %%
raw = np.loadtxt(M.RAW / "gmm3_120_sha.tab", delimiter=",", skiprows=1)
l = raw[:, 0].astype(int)
sig = np.sqrt(np.bincount(l, raw[:, 2]**2 + raw[:, 3]**2)); err = np.sqrt(np.bincount(l, raw[:, 4]**2 + raw[:, 5]**2))
deg = np.arange(len(sig))
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.semilogy(deg[2:], sig[2:], label="signal", color="#440154"); ax.semilogy(deg[2:], err[2:], label="quoted uncertainty", color="#35b779")
ax.axvline(90, color="k", ls="--", lw=1); ax.set_xlabel("spherical harmonic degree (higher = finer detail)"); ax.set_ylabel("root summed square of coefficients"); ax.legend()
cross = next((int(k) for k in deg[10:] if err[k] >= sig[k]), int(deg[-1]))
R.result("gravity signal to noise at degree 90", float(sig[90]/err[90]))
R.fig(fig, "gravity_error_spectrum", f"At degree 90 the signal is {sig[90]/err[90]:.1f} times the uncertainty (they meet near degree {cross}), so the study stops at degree 90, about {180/90*np.pi/180*M.R_KM:.0f} km.", S)

# %%
sh = M.SH(90, 180, 360)
topo1 = M.block_mean(L["topo"], 2)
ct = sh.analyse(topo1)
pw = M.degree_power(ct)
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.loglog(np.arange(1, 91), pw[1:], color="#31688e"); ax.set_xlabel("degree"); ax.set_ylabel("elevation power (m$^2$)")
share1 = float(pw[1] / pw[1:].sum())
R.result("degree 1 share of elevation variance", share1)
recon = sh.synth(ct)
rms = float(M.wstd(recon - topo1, M.cell_area_weights(180, 360)))
R.fig(fig, "topo_power_spectrum", f"One term, degree 1 (one side high, the other low), carries {100*share1:.0f}% of all elevation variance; rebuilding the grid to degree 90 leaves {rms:.0f} m of error.", S)

# %%
ga = sh.analyse(M.block_mean(L["freeair"], 2))
cross_p = (ga * ct).sum(axis=(0, 2)); r_l = cross_p / np.sqrt(M.degree_power(ga) * pw + 1e-30)
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.plot(np.arange(2, 91), r_l[2:], color="#440154"); ax.axhline(0, color="k", lw=.7); ax.set_ylim(-.2, 1)
ax.set_xlabel("degree"); ax.set_ylabel("correlation between gravity and elevation")
R.fig(fig, "gravity_topo_coherence", f"Gravity and elevation agree with mean r {r_l[30:71].mean():.2f} at degrees 30 to 70 and {r_l[2:11].mean():.2f} at degrees 2 to 10, so small hills are held up by a stiff crust and the broad shape is partly balanced underneath.", S)

# %% [markdown]
# ## The crater table
# Small craters are easy to miss and can be secondary pits thrown out by bigger impacts. A size-frequency plot
# shows where the counts stop rising in a regular way.

# %%
d = np.sort(craters.diamkm.values)
thr = np.logspace(0, np.log10(300), 30)
cum = np.array([(d >= t).sum() for t in thr]) / M.AREA_KM2 * 1e6
slope = np.gradient(np.log(cum), np.log(thr))
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].loglog(thr, cum, "o-", ms=3, color="#440154"); axs[0].set_xlabel("diameter D (km)"); axs[0].set_ylabel("craters at least D per million km$^2$")
axs[1].semilogx(thr, slope, color="#21918c"); axs[1].set_xlabel("diameter D (km)"); axs[1].set_ylabel("local slope of the curve")
for a in axs: a.axvline(5, color="k", ls=":")
R.fig(fig, "crater_size_frequency", f"The slope is {slope[np.argmin(abs(thr-1.5))]:.1f} near 1.5 km and {slope[np.argmin(abs(thr-8))]:.1f} near 8 km; counts from 5 km up are used to reduce missed and secondary craters.", S)

# %%
edges = np.linspace(-90, 90, 19)
area_band = (np.sin(np.radians(edges[1:])) - np.sin(np.radians(edges[:-1]))) / 2 * M.AREA_KM2 / 1e6
mid = (edges[1:] + edges[:-1]) / 2
fig, ax = plt.subplots(figsize=(7.5, 3.8))
for dmin, col in [(1, "#440154"), (5, "#21918c"), (16, "#fde725")]:
    n = np.histogram(craters.lat[craters.diamkm >= dmin], edges)[0] / area_band
    ax.plot(mid, n / n.mean(), color=col, label=f"at least {dmin} km")
ax.set_xlabel("latitude (degrees)"); ax.set_ylabel("density relative to the all latitude mean"); ax.legend()
n5 = np.histogram(craters.lat[craters.diamkm >= 5], edges)[0] / area_band
R.fig(fig, "crater_density_latitude", f"Density of 5 km craters in the southern mid latitudes is {n5[mid<0][3:6].mean()/n5[mid>0][3:6].mean():.1f} times that in the matching northern bands.", S)

# %%
d5 = M.CraterField(craters, 5)
glat, glon = M.centres(180, 360); LA, LO = np.meshgrid(glat, glon, indexing="ij")
n5map = d5.density(LA, LO, 300)
np.save(M.CACHE / "n5map.npy", n5map)
fig, ax = M.globe_map(n5map, "magma", "craters of 5 km and up per million km$^2$ (300 km radius)", "Crater density", 0, float(np.quantile(n5map, .99)))
W1 = M.cell_area_weights(180, 360)
R.fig(fig, "crater_density_map", f"Crater density spans {M.wquantile(n5map, W1, .05):.0f} to {M.wquantile(n5map, W1, .95):.0f} per million km$^2$ (5th to 95th percentile), a wide spread in surface age.", S)

# %% [markdown]
# ## Relations between layers
# All numbers below use 40,000 points spread evenly by area.

# %%
pts = M.samples()
pts.to_pickle(M.CACHE / "samples.pkl")
C = pts[M.FEATURES + ["n5", "n16"]].corr(method="spearman")
fig, ax = plt.subplots(figsize=(6.6, 5.4))
im = ax.imshow(C, cmap="berlin", vmin=-1, vmax=1); ax.grid(False)
ax.set_xticks(range(len(C)), C.columns, rotation=45, ha="right"); ax.set_yticks(range(len(C)), C.columns)
for i in range(len(C)):
    for j in range(len(C)):
        ax.text(j, i, f"{C.values[i,j]:.1f}", ha="center", va="center", fontsize=7, color="w" if abs(C.values[i,j]) < .55 else "k")
fig.colorbar(im, ax=ax, label="Spearman rank correlation", shrink=.8)
off = C.where(~np.eye(len(C), dtype=bool)).drop(index="n16", columns="n16").abs().stack().idxmax()
R.fig(fig, "layer_correlations", f"The strongest link between layers is {off[0]} with {off[1]} (rank r {C.loc[off]:.2f}).", S)

# %%
m = pts.ti.notna()
fig, ax = plt.subplots(figsize=(6.4, 4.6))
h = ax.hist2d(pts.albedo[m], pts.ti[m], bins=90, range=[[.08, .33], [30, 500]], cmap="viridis", norm=LogNorm())
ax.grid(False); ax.set_xlabel("albedo"); ax.set_ylabel("thermal inertia"); fig.colorbar(h[3], ax=ax, label="points")
r_at = M.wcorr(pts.albedo[m].values, pts.ti[m].values, np.ones(m.sum()))
R.fig(fig, "albedo_vs_inertia", f"Bright ground tends to have low thermal inertia (r {r_at:.2f}), and the points fall in more than one cloud.", S)

# %%
hist, edges_e = np.histogram(pts.topo, bins=80, range=(-8000, 10000))
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.bar(edges_e[:-1]/1000, hist/len(pts)*100, width=np.diff(edges_e)/1000, align="edge", color="#31688e")
gm = {k: GaussianMixture(k, random_state=M.SEED).fit(pts[["topo"]]) for k in (1, 2)}
x = np.linspace(-8000, 10000, 400)[:, None]
ax.plot(x/1000, np.exp(gm[2].score_samples(pd.DataFrame(x, columns=["topo"])))*225*100, color="k", lw=1.5, label="two bell curve fit")
ax.set_xlabel("elevation (km)"); ax.set_ylabel("% of surface per 225 m"); ax.legend()
mu = np.sort(gm[2].means_.ravel())
dbic = gm[1].bic(pts[["topo"]]) - gm[2].bic(pts[["topo"]])
R.result("elevation peak separation km", float((mu[1]-mu[0])/1000))
R.fig(fig, "hypsometry", f"Two bell curves centred at {mu[0]/1000:.1f} and {mu[1]/1000:.1f} km fit the surface far better than one (BIC lower by {dbic:.0f}).", S)

# %%
bands = np.linspace(-90, 90, 37); idx = np.digitize(pts.lat, bands) - 1
z = pts.groupby(idx).topo.quantile([.1, .5, .9]).unstack() / 1000
xm = (bands[:-1] + bands[1:]) / 2
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.fill_between(xm, z[.1], z[.9], alpha=.3, color="#21918c", label="10th to 90th percentile"); ax.plot(xm, z[.5], color="#440154", label="median")
ax.set_xlabel("latitude (degrees)"); ax.set_ylabel("elevation (km)"); ax.legend()
dz = z[.5].diff().abs()
step = dz[np.abs(bands[dz.index]) < 70].idxmax()
R.fig(fig, "zonal_elevation", f"Away from the polar caps the median height changes fastest around latitude {bands[step]:.0f}°, falling from {z[.5][xm<-30].mean():.1f} km in the far south to {z[.5][xm>45].mean():.1f} km in the far north.", S)

# %%
fig, ax = plt.subplots(figsize=(6.4, 4.6))
h = ax.hist2d(pts.topo/1000, pts.bouguer, bins=90, range=[[-8, 9], [-700, 800]], cmap="viridis", norm=LogNorm())
ax.grid(False); ax.set_xlabel("elevation (km)"); ax.set_ylabel("Bouguer anomaly (mGal)"); fig.colorbar(h[3], ax=ax, label="points")
r_b = pts[["topo", "bouguer"]].corr().iloc[0, 1]
R.fig(fig, "bouguer_vs_elevation", f"High ground sits on negative Bouguer values (r {r_b:.2f}), which is what a thicker low density crust under the high side would give.", S)

# %% [markdown]
# ## Guesses first, then tests
# Each guess and its pass mark is written in the list below before the cell that computes it.
#
# 1. Elevation has two levels: two bell curves beat one and their centres are more than 2 km apart.
# 2. The two levels are mostly a matter of which side you stand on: degree 1 holds over 40% of elevation variance.
# 3. High ground is older: crater density (5 km and up) above the median height is more than twice that below.
# 4. Bright ground is dusty and fluffy: albedo and thermal inertia correlate below -0.3.
# 5. Old ground keeps magnetism: magnetic signal correlates with density of 16 km craters and beats 95% of random rotations.

# %%
hi = pts.topo > pts.topo.median()
ratio = float(pts.n5[hi].mean() / pts.n5[~hi].mean())
r5, null5, p5 = M.rotation_test(np.log10(np.abs(L["mag"]) + .3), pts.lat.values, pts.lon.values, pts.n16.values)
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(null5, bins=40, color="#bbbbbb", label="magnetic map turned at random"); ax.axvline(r5, color="#440154", lw=2, label="real position")
ax.set_xlabel("correlation between magnetic signal and 16 km crater density"); ax.set_ylabel("rotations"); ax.legend(fontsize=8)
R.fig(fig, "rotation_test_magnetic", f"The real correlation is {r5:.2f}; random rotations reach that size with probability {p5:.3f}.", H)

# %%
tests = [("two elevation levels", f"BIC gain {dbic:.0f}, gap {(mu[1]-mu[0])/1000:.1f} km", bool(dbic > 0 and mu[1]-mu[0] > 2000)),
         ("levels follow the side of the planet", f"degree 1 share {share1:.2f}", share1 > .4),
         ("high ground has more craters", f"density ratio {ratio:.2f}", ratio > 2),
         ("bright ground has low inertia*", f"r {r_at:.2f}", bool(r_at < -.3)),
         ("magnetism follows old ground", f"r {r5:.2f}, p {p5:.3f}", bool(r5 > 0 and p5 < .05))]
tab = pd.DataFrame(tests, columns=["guess", "measured", "held"])
display(tab)
tab.to_json("../reports/hypotheses.json", orient="records", indent=1)
R.result("hypotheses held", int(tab.held.sum())); R.result("hypotheses tested", len(tab))
R.result("crater density ratio high to low ground", ratio)
fig, ax = plt.subplots(figsize=(8, 2.8)); ax.axis("off")
t = ax.table(cellText=[[g, m_, "held" if ok else "failed"] for g, m_, ok in tests], colLabels=["guess", "measured", "verdict"], loc="center", cellLoc="left", colWidths=[.45, .4, .15])
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.6)
ax.text(0, -.02, "* weaker test: the row order of the inertia file was picked using this same link", transform=ax.transAxes, fontsize=8)
failed = [g for g, _, ok in tests if not ok]
R.fig(fig, "hypothesis_verdicts", f"{int(tab.held.sum())} of {len(tab)} guesses held" + (f"; failed: {', '.join(failed)}." if failed else "."), H)
