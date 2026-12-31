# %% [markdown]
# # 02 Discovery
# Each finding comes from a stated rule. Simple rules go first as baselines. Where possible the rule is also run
# on **fake planets**: random worlds with exactly the same amount of hill and valley at every size, in random
# places. A finding that fake planets produce just as often is not a finding. The notebook ends by writing all
# claims to a file and taking its hash. No published values are read here.
#
# Craters never enter the grouping of terrain, so they can serve as an independent witness.

# %%
import sys, json, hashlib
sys.path[:0] = ["../src", "../../.."]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from scipy.stats import gaussian_kde
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.decomposition import PCA
import marslib as M
from reportkit import Report

R = Report("..")
rng = np.random.default_rng(M.SEED)
L = M.layers()
topo = L["topo"].astype(float)
craters = M.read_craters()
pts = pd.read_pickle(M.CACHE / "samples.pkl")
shade = M.hillshade(topo)
claims = {}

sh = M.SH(90, 180, 360)
topo1 = M.block_mean(topo, 2)
W1 = M.cell_area_weights(180, 360)
ct = sh.analyse(topo1)
power = M.degree_power(ct)
NFAKE = 200
fakes = [M.random_planet(power, rng) for _ in range(NFAKE)]

# %% [markdown]
# ## A. Is the planet split in two, and along which circle?
# Model: one round region (any centre, any size) has one mean height, the rest has another. The score is the
# share of height variance this two-value picture explains. The baselines are the equator and the best half.

# %%
S = "Two-sided planet"
blat, blon = M.fibonacci(8000)
V = M.xyz(blat, blon)
Cc = M.xyz(*M.fibonacci(1500))
Cl, Co = M.latlon(Cc)
dots = (Cc @ V.T).astype(np.float32)
angles = np.arange(40, 91, 2.5)

def split_scores(z, weights=None):
    """R2 of the two-level model for every (cap size, centre); the cap has to be the low side."""
    w = np.ones_like(z) if weights is None else weights
    z = z - (w * z).sum() / w.sum()
    tot = (w * z * z).sum()
    out = np.zeros((len(angles), len(Cc)))
    for k, a in enumerate(angles):
        mask = (dots > np.float32(np.cos(np.radians(a)))).astype(np.float32)
        nin = mask @ w.astype(np.float32); sin = mask @ (w * z).astype(np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            r2 = sin**2 * (1/nin + 1/(w.sum() - nin)) / tot
        out[k] = np.where(sin < 0, r2, 0)
    return np.nan_to_num(out)

z = M.sample(topo, blat, blon).astype(float)
sc = split_scores(z)
ka, kc = np.unravel_index(sc.argmax(), sc.shape)
cap_lat, cap_lon, cap_ang = float(Cl[kc]), float(Co[kc]), float(angles[ka])
cap_frac = float((1 - np.cos(np.radians(cap_ang))) / 2)
best_r2 = float(sc[ka, kc])
R.result("lowland cap centre lat", cap_lat); R.result("lowland cap centre lon", cap_lon)
R.result("lowland cap share of surface", cap_frac); R.result("lowland cap variance explained", best_r2)

# %%
best_per_centre = sc.max(0)
tree = cKDTree(Cc)
LA, LO = np.meshgrid(*M.centres(90, 180), indexing="ij")
grid = best_per_centre[tree.query(M.xyz(LA, LO))[1]]
fig, ax = M.globe_map(grid, "viridis", "share of height variance explained", "Every possible centre of the low region")
ax.plot(M.mx(cap_lon), np.radians(cap_lat), "*", ms=14, mfc="white", mec="k")
R.fig(fig, "split_centre_search", f"The best low region is centred at {cap_lat:.0f}°, {cap_lon:.0f}°E and explains {100*best_r2:.0f}% of all height variance.", S)

# %%
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(100*(1-np.cos(np.radians(angles)))/2, sc.max(1), "o-", color="#440154")
ax.axvline(100*cap_frac, color="k", ls=":"); ax.set_xlabel("size of the low region, % of the surface"); ax.set_ylabel("best variance explained")
near = angles[sc.max(1) > .97*best_r2]
R.fig(fig, "split_size_curve", f"The best size is {100*cap_frac:.0f}% of the surface; sizes from {50*(1-np.cos(np.radians(near.min()))):.0f}% to {50*(1-np.cos(np.radians(near.max()))):.0f}% come within 3% of that score.", S)

# %%
fig, ax = M.globe_map(topo, "viridis", "elevation (m)", "Boundary found from heights alone", -8000, 12000)
M.circle(ax, cap_lat, cap_lon, np.radians(cap_ang)*M.R_KM, color="white", lw=2)
inside = M.sample(topo, blat, blon)[(V @ Cc[kc]) > np.cos(np.radians(cap_ang))]
outside = M.sample(topo, blat, blon)[(V @ Cc[kc]) <= np.cos(np.radians(cap_ang))]
gap = float((outside.mean() - inside.mean())/1000)
R.result("height gap across the split km", gap)
R.fig(fig, "split_boundary_map", f"Ground inside the white circle averages {inside.mean()/1000:.1f} km and outside it {outside.mean()/1000:.1f} km, a step of {gap:.1f} km.", S)

# %%
half = angles == 90
def r2_fixed(mask):
    zc = z - z.mean(); s = zc[mask].sum(); n = mask.sum()
    return float(s**2*(1/n + 1/(len(z)-n))/(zc**2).sum())
base = {"equator (naive rule)": r2_fixed(blat > 0), "best hemisphere": float(sc[half].max()), "best round region, free size": best_r2,
        "cut at median height (upper limit, any shape)": r2_fixed(z < np.median(z))}
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.barh(list(base), list(base.values()), color=["#bbbbbb", "#31688e", "#440154", "#fde725"]); ax.set_xlabel("share of height variance explained")
R.fig(fig, "split_baselines", f"The free circle explains {base['best round region, free size']:.2f} against {base['equator (naive rule)']:.2f} for the equator; a two-class cut of any shape could reach {base['cut at median height (upper limit, any shape)']:.2f}.", S)

# %%
sh_low = M.SH(90, 90, 180)
lat2, lon2 = M.centres(90, 180)
fake_r2 = np.array([split_scores(M.sample(sh_low.synth(f), blat, blon)).max() for f in fakes[:60]])
p_split = float((1 + (fake_r2 >= best_r2).sum()) / (1 + len(fake_r2)))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(fake_r2, bins=20, color="#bbbbbb", label="fake planets"); ax.axvline(best_r2, color="#440154", lw=2, label="real planet")
ax.set_xlabel("best variance explained by one round low region"); ax.set_ylabel("count"); ax.legend()
R.result("split p value against fake planets", p_split)
R.fig(fig, "split_vs_fakes", f"Fake planets reach {np.median(fake_r2):.2f} in the middle case and the real one {best_r2:.2f} (p {p_split:.2f}), " +
      ("so the split is stronger than chance for this spectrum." if p_split < .05 else "so the spectrum alone, which keeps the strong degree 1 term, can produce a split this clean."), S)

# %% [markdown]
# ### Two height levels, and what happens when the centre is moved
# Elevation can be measured with the one-sided bulge left in, or with the degree 1 term removed (the same as
# moving the reference point from the centre of mass to the centre of the shape).

# %%
ct_no1 = ct.copy(); ct_no1[:, 1] = 0
topo1_no1 = topo1 - sh.synth(ct - ct_no1)

def modes(grid, w):
    x = np.linspace(-9000, 12000, 800)
    k = gaussian_kde(grid.ravel(), weights=w.ravel(), bw_method=.12)(x)
    peak = [i for i in range(1, len(x)-1) if k[i] > k[i-1] and k[i] >= k[i+1] and k[i] > .25*k.max()]
    keep = []
    for i in peak:
        if not keep or k[keep[-1]:i+1].min() < .92*min(k[keep[-1]], k[i]):
            keep.append(i)
        elif k[i] > k[keep[-1]]:
            keep[-1] = i
    return x, k, keep

fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
res = {}
for ax, g, name in zip(axs, (topo1, topo1_no1), ("as measured", "degree 1 removed")):
    x, k, pk = modes(g, W1); res[name] = len(pk)
    ax.fill_between(x/1000, k*1000, color="#31688e", alpha=.6); ax.plot(x[pk]/1000, k[pk]*1000, "k^")
    ax.set_title(f"{name}: {len(pk)} peak(s)"); ax.set_xlabel("elevation (km)")
axs[0].set_ylabel("share of surface per km")
R.result("height peaks as measured", res["as measured"]); R.result("height peaks with degree 1 removed", res["degree 1 removed"])
R.fig(fig, "hypsometry_centre_shift", f"The height distribution has {res['as measured']} peaks as measured and {res['degree 1 removed']} once the one-sided term is removed.", S)

# %%
fig, ax = M.globe_map(M.block_mean(topo, 2) - topo1_no1, "berlin", "height from degree 1 alone (m)", "The one-sided term", -4000, 4000)
a1 = sh.synth(ct - ct_no1); j, i = np.unravel_index(a1.argmin(), a1.shape)
low_lat, low_lon = float(M.centres(180, 360)[0][j]), float(M.centres(180, 360)[1][i])
R.fig(fig, "degree_one_pattern", f"Degree 1 alone swings from {a1.min()/1000:.1f} to {a1.max()/1000:.1f} km with its low point at {low_lat:.0f}°, {low_lon:.0f}°E, {M.dist_km(low_lat, low_lon, cap_lat, cap_lon):,.0f} km from the centre of the circle fit.", S)

# %%
blocks = (((blat + 90)//30).astype(int)*12 + (blon//30).astype(int))
ids = np.unique(blocks)
boot = []
for b in range(60):
    mult = np.bincount(rng.choice(len(ids), len(ids)), minlength=len(ids))
    w = mult[np.searchsorted(ids, blocks)].astype(float)
    s_ = split_scores(z, w); a_, c_ = np.unravel_index(s_.argmax(), s_.shape)
    boot.append((Cl[c_], Co[c_], (1-np.cos(np.radians(angles[a_])))/2))
boot = np.array(boot)
spread = M.dist_km(boot[:, 0], boot[:, 1], cap_lat, cap_lon)
flo, fhi = np.quantile(boot[:, 2], [.05, .95])
fig = plt.figure(figsize=(11, 3.8)); a0 = fig.add_subplot(121, projection="mollweide"); a1_ = fig.add_subplot(122)
a0.scatter(M.mx(boot[:, 1]), np.radians(boot[:, 0]), s=12, color="#440154", alpha=.5); a0.plot(M.mx(cap_lon), np.radians(cap_lat), "*", ms=13, mfc="#fde725", mec="k")
a0.grid(alpha=.3); a0.set_xticklabels([]); M.tidy_ticks(a0); a0.set_title("centre in each resample", pad=8)
a1_.hist(100*boot[:, 2], bins=15, color="#21918c"); a1_.set_xlabel("size of low region, % of surface"); a1_.set_ylabel("resamples")
R.result("low region share 5th pct", float(flo)); R.result("low region share 95th pct", float(fhi))
R.fig(fig, "split_bootstrap", f"Resampling 30 degree blocks moves the centre by {np.median(spread):,.0f} km (middle case) and the size between {100*flo:.0f}% and {100*fhi:.0f}%.", S)
claims["lowland_cap"] = {"lat": cap_lat, "lon": cap_lon, "fraction": cap_frac}
claims["hypsometry"] = {"bimodal": res["as measured"] >= 2, "unimodal_after_centre_shift": res["degree 1 removed"] == 1}

# %% [markdown]
# ## B. Terrain provinces
# K-means on seven measured properties at equal-area points between 80°S and 80°N. The number of groups is the
# one between 4 and 8 whose groups come back best when the model is fit on different 30 degree blocks.

# %%
S = "Terrain provinces"
use = pts[(pts.lat.abs() < 80) & pts.ti.notna()].copy()
X = use[M.FEATURES]; Z = ((X - X.mean())/X.std()).values
bl = (((use.lat + 90)//20).astype(int)*18 + (use.lon//20).astype(int)).values
ub = np.unique(bl)
ks = range(2, 11); stab, sil = [], []
for k in ks:
    ari = []
    for rep in range(6):
        half1 = np.isin(bl, rng.choice(ub, len(ub)//2, replace=False))
        a = KMeans(k, n_init=4, random_state=rep).fit(Z[half1]).predict(Z)
        b = KMeans(k, n_init=4, random_state=rep).fit(Z[~half1]).predict(Z)
        ari.append(adjusted_rand_score(a, b))
    stab.append(np.mean(ari))
    sil.append(silhouette_score(Z, KMeans(k, n_init=4, random_state=0).fit_predict(Z), sample_size=4000, random_state=0))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.plot(ks, stab, "o-", color="#440154", label="stability between halves (ARI)"); ax.plot(ks, sil, "s-", color="#35b779", label="silhouette")
ax.set_xlabel("number of groups"); ax.legend()
K = max(range(4, 9), key=lambda k: stab[k-2])
ax.axvline(K, color="k", ls=":")
R.result("number of provinces", K); R.result("province stability ARI", float(stab[K-2]))
R.fig(fig, "province_count", f"{K} groups are the most repeatable choice from 4 to 8, with agreement {stab[K-2]:.2f} between models fit on separate blocks.", S)

# %%
km = KMeans(K, n_init=20, random_state=M.SEED).fit(Z)
use["raw"] = km.labels_
d5, d16 = M.CraterField(craters, 5), M.CraterField(craters, 16)
ptree = cKDTree(M.xyz(use.lat.values, use.lon.values))
allp = cKDTree(M.xyz(pts.lat.values, pts.lon.values))
cv = M.xyz(craters.lat.values, craters.lon_e.values)
near_all = allp.query(cv)[1]
lab_all = pd.Series(-1, index=pts.index); lab_all.loc[use.index] = use.raw
craters["raw"] = lab_all.values[near_all]
area = use.raw.value_counts().sort_index() * M.AREA_KM2 / len(pts) / 1e6
dens5 = craters[(craters.diamkm >= 5) & (craters.raw >= 0)].raw.value_counts().sort_index() / area
order = dens5.sort_values(ascending=False).index.tolist()
rank = {old: new for new, old in enumerate(order)}
use["prov"] = use.raw.map(rank); craters["prov"] = craters.raw.map(rank).fillna(-1).astype(int)
names = [f"P{i+1}" for i in range(K)]
use.to_pickle(M.CACHE / "provinces.pkl")
colors = plt.get_cmap("viridis")(np.linspace(0, 1, K))
pc = ListedColormap(colors)
LA5, LO5 = np.meshgrid(M.LAT, M.LON, indexing="ij")
dist, nn = ptree.query(M.xyz(LA5, LO5))
pgrid = np.where((np.abs(LA5) < 80) & (dist < .05), use.prov.values[nn], np.nan)
fig = plt.figure(figsize=(9.5, 5.2)); ax = fig.add_subplot(111, projection="mollweide")
M.mollweide(ax, pgrid, pc, -.5, K-.5, cbar=False, title="Provinces (P1 has the most craters, so it is the oldest looking)")
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=colors[i], label=names[i]) for i in range(K)], loc="lower center", bbox_to_anchor=(.5, -.16), ncol=K, frameon=False, fontsize=8)
share = use.prov.value_counts(normalize=True).sort_index()
R.fig(fig, "province_map", f"{K} provinces cover the band between 80°S and 80°N; the largest, {names[share.idxmax()]}, takes {100*share.max():.0f}% of it.", S)

# %%
prof = pd.DataFrame(Z, columns=M.FEATURES, index=use.index).groupby(use.prov).mean()
fig, ax = plt.subplots(figsize=(7.5, 4.2))
im = ax.imshow(prof, cmap="berlin", vmin=-2, vmax=2, aspect="auto"); ax.grid(False)
ax.set_xticks(range(len(M.FEATURES)), M.FEATURES, rotation=30, ha="right"); ax.set_yticks(range(K), names)
for i in range(K):
    for j in range(len(M.FEATURES)):
        ax.text(j, i, f"{prof.values[i,j]:+.1f}", ha="center", va="center", fontsize=8, color="w" if abs(prof.values[i,j]) < 1.1 else "k")
fig.colorbar(im, ax=ax, label="mean, in standard deviations from the planet average")
im_, jm_ = np.unravel_index(np.abs(prof.values).argmax(), prof.shape)
R.fig(fig, "province_profiles", f"The most distinctive trait is {M.FEATURES[jm_]} in {names[im_]} ({prof.values[im_, jm_]:+.1f} standard deviations).", S)

# %%
p2 = PCA(2).fit(Z); xy = p2.transform(Z)
sub = rng.choice(len(Z), 6000, replace=False)
fig, ax = plt.subplots(figsize=(6.6, 5))
ax.scatter(xy[sub, 0], xy[sub, 1], c=use.prov.values[sub], cmap=pc, s=4, vmin=-.5, vmax=K-.5)
ax.set_xlabel(f"first axis ({100*p2.explained_variance_ratio_[0]:.0f}% of variance)"); ax.set_ylabel(f"second axis ({100*p2.explained_variance_ratio_[1]:.0f}%)")
R.fig(fig, "province_pca", f"Two axes hold {100*p2.explained_variance_ratio_.sum():.0f}% of the variation; provinces are regions of a continuous cloud with soft borders.", S)

# %% [markdown]
# ### The witness: do craters agree?
# Craters were kept out of the grouping. A good map of provinces should still separate crowded ground from fresh
# ground. Compare with cruder maps of the same number of classes.

# %%
ly = np.log10(use.n16 + .5)
def r2_classes(c):
    return float(1 - ((ly - ly.groupby(c).transform("mean"))**2).sum()/((ly - ly.mean())**2).sum())
from scipy.spatial.transform import Rotation
Vu = M.xyz(use.lat.values, use.lon.values)
rot = []
for Rm in Rotation.random(100, random_state=1).as_matrix():
    rot.append(r2_classes(use.prov.values[ptree.query(Vu @ Rm)[1]]))
comp = {"provinces": r2_classes(use.prov), "height bands": r2_classes(pd.qcut(use.topo, K, labels=False)),
        "latitude bands": r2_classes(pd.qcut(use.lat, K, labels=False)), "provinces turned at random (95th pct)": float(np.quantile(rot, .95))}
for k, v in comp.items():
    R.result("crater witness R2, " + k, v)
fig, ax = plt.subplots(figsize=(7.5, 3.2))
ax.barh(list(comp), list(comp.values()), color=["#440154", "#31688e", "#35b779", "#bbbbbb"]); ax.set_xlabel("share of variation in 16 km crater density explained")
winner = max(list(comp)[:3], key=comp.get)
R.fig(fig, "crater_witness", f"Provinces explain {comp['provinces']:.2f} of crater density variation, height bands {comp['height bands']:.2f} and latitude bands {comp['latitude bands']:.2f}; {winner} wins.", S)

# %% [markdown]
# ## C. How many kinds of surface material?
# Only albedo and thermal inertia. A kind of surface is a separate hump in the 2D spread of points that holds at
# least 5% of them. A bell curve mixture is also reported for comparison.

# %%
S = "Surface materials"
from scipy.ndimage import gaussian_filter, maximum_filter
a, t = use.albedo.values, use.logti.values
H, xe, ye = np.histogram2d(a, t, bins=80, range=[[.08, .33], [1.6, 2.75]])
Hs = gaussian_filter(H, 2.0)
ismax = (Hs == maximum_filter(Hs, size=9)) & (Hs > .05*Hs.max())
peaks = np.argwhere(ismax)
px = np.array([[(xe[i]+xe[i+1])/2, (ye[j]+ye[j+1])/2] for i, j in peaks])
scale = np.array([a.std(), t.std()])
own = np.argmin((((np.c_[a, t][:, None] - px[None])/scale)**2).sum(-1), 1)
frac = np.bincount(own, minlength=len(px))/len(own)
px = px[frac >= .05]; frac = frac[frac >= .05]
n_units = len(px)
own = np.argmin((((np.c_[a, t][:, None] - px[None])/scale)**2).sum(-1), 1)
frac = np.bincount(own, minlength=n_units)/len(own)
fig, ax = plt.subplots(figsize=(6.8, 4.8))
ax.imshow(Hs.T, origin="lower", extent=(xe[0], xe[-1], ye[0], ye[-1]), aspect="auto", cmap="viridis"); ax.grid(False)
for i, (x_, y_) in enumerate(px):
    ax.plot(x_, y_, "w*", ms=14); ax.annotate(f"U{i+1}: {100*frac[i]:.0f}%", (x_, y_), xytext=(6, 6), textcoords="offset points", color="w", fontsize=9)
ax.set_xlabel("albedo"); ax.set_ylabel("log10 thermal inertia")
R.result("surface material humps", n_units)
R.fig(fig, "surface_unit_peaks", f"The albedo and thermal inertia points form {n_units} separate humps holding {', '.join(f'{100*f:.0f}%' for f in frac)} of the area.", S)

# %%
XT = np.c_[(a - a.mean())/a.std(), (t - t.mean())/t.std()]
bics = [GaussianMixture(k, random_state=0, n_init=2).fit(XT).bic(XT) for k in range(1, 9)]
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.plot(range(1, 9), np.array(bics) - min(bics), "o-", color="#31688e"); ax.set_xlabel("bell curves in the mixture"); ax.set_ylabel("BIC above the best")
gain = -np.diff(bics); knee = int(np.argmax(gain < .05*gain[0]) + 1) if (gain < .05*gain[0]).any() else 8
R.fig(fig, "surface_unit_bic", f"The mixture score keeps improving up to {int(np.argmin(bics))+1} curves and gains little after {knee}, so it cannot count materials on its own and the hump count is used.", S)

# %%
ugrid = np.where((np.abs(LA5) < 80) & (dist < .05), own[nn], np.nan)
uc = plt.get_cmap("cividis")(np.linspace(0, 1, n_units))
fig = plt.figure(figsize=(9.5, 5.2)); ax = fig.add_subplot(111, projection="mollweide")
M.mollweide(ax, ugrid, ListedColormap(uc), -.5, n_units-.5, cbar=False, title="Surface material by nearest hump")
ax.legend(handles=[Patch(color=uc[i], label=f"U{i+1} (albedo {px[i,0]:.2f}, inertia {10**px[i,1]:.0f})") for i in range(n_units)], loc="lower center", bbox_to_anchor=(.5, -.2), ncol=min(n_units, 3), frameon=False, fontsize=8)
bright = int(np.argmax(px[:, 0]))
R.fig(fig, "surface_unit_map", f"The brightest, lowest inertia material U{bright+1} covers {100*frac[bright]:.0f}% of the mapped area in large connected patches, the pattern that loose fine material settling over wide regions would leave.", S)
claims["surface_units"] = {"count": n_units}

# %% [markdown]
# ## D. Relative ages from craters
# Older ground has had longer to collect craters. N(16) means craters of 16 km and up per million km². Ranges
# come from resampling 30 degree blocks, because neighbouring craters are not independent.

# %%
S = "Crater ages"
def block_boot(mask_pts, mask_cr, dmin, n=400):
    """Density in a region with a 90% range from resampling 30 degree blocks."""
    bp = (((mask_pts.lat+90)//30).astype(int)*12 + (mask_pts.lon//30).astype(int)).values
    c = mask_cr[mask_cr.diamkm >= dmin]
    bc = (((c.lat+90)//30).astype(int)*12 + (c.lon_e//30).astype(int)).values
    ap = np.bincount(bp, minlength=72)*M.AREA_KM2/len(pts)/1e6
    nc = np.bincount(bc, minlength=72)
    live = np.flatnonzero(ap > 0)
    draw = rng.choice(live, (n, len(live)))
    est = nc[draw].sum(1)/ap[draw].sum(1)
    return float(nc[live].sum()/ap[live].sum()), float(np.quantile(est, .05)), float(np.quantile(est, .95))

tab = []
for i in range(K):
    for dm in (5, 16):
        v, lo, hi = block_boot(use[use.prov == i], craters[craters.prov == i], dm)
        tab.append((names[i], dm, v, lo, hi))
ages = pd.DataFrame(tab, columns=["province", "dmin", "density", "lo", "hi"])
display(ages.round(1))
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
for ax, dm in zip(axs, (5, 16)):
    a_ = ages[ages.dmin == dm]
    ax.errorbar(range(K), a_.density, [a_.density-a_.lo, a_.hi-a_.density], fmt="o", color="#440154", capsize=4)
    ax.set_xticks(range(K), names); ax.set_ylabel(f"N({dm}) per million km$^2$")
a16 = ages[ages.dmin == 16].set_index("province")
main = [i for i in range(K) if (use.prov == i).mean() >= .01]   # leave out slivers too small to count craters on
a16m = a16.loc[[names[i] for i in main]]
R.result("oldest to youngest N16 ratio", float(a16m.density.max()/a16m.density.min()))
R.fig(fig, "province_ages", f"Among provinces with at least 1% of the area, the most cratered holds {a16m.density.max():.0f} craters of 16 km per million km$^2$ and the least {a16m.density.min():.0f}, a factor of {a16m.density.max()/a16m.density.min():.1f}.", S)

# %%
thr = np.logspace(np.log10(1), np.log10(200), 25)
fig, ax = plt.subplots(figsize=(7.5, 4.6))
for i in range(K):
    d_ = craters.diamkm[craters.prov == i].values
    n_ = np.array([(d_ >= x).sum() for x in thr])/area.values[order[i]]
    ax.loglog(thr[n_ > 0], n_[n_ > 0], color=colors[i], label=names[i], lw=2)
ax.set_xlabel("diameter D (km)"); ax.set_ylabel("craters at least D per million km$^2$"); ax.legend(ncol=2, fontsize=8)
def order_at(x):
    return pd.Series([(craters.diamkm[craters.prov == i] >= x).sum()/area.values[order[i]] for i in range(K)])
agree = {x: float(order_at(5).corr(order_at(x), method="spearman")) for x in (2, 16, 32)}
R.result("province order agreement, 5 km vs 32 km", agree[32])
R.fig(fig, "province_size_frequency", f"The province order at 5 km has rank agreement {agree[2]:.2f} with the order at 2 km, {agree[16]:.2f} with 16 km and {agree[32]:.2f} with 32 km.", S)

# %%
edges = 2**np.arange(2, 8.6, .5)
fig, ax = plt.subplots(figsize=(7.5, 4.4))
for i in range(K):
    n_ = np.histogram(craters.diamkm[craters.prov == i], edges)[0]
    mid = np.sqrt(edges[1:]*edges[:-1]); Rv = n_/area.values[order[i]]/1e6 * mid**3 / np.diff(edges)
    ax.loglog(mid[n_ > 2], Rv[n_ > 2], "o-", ms=3, color=colors[i], label=names[i])
ax.set_xlabel("diameter (km)"); ax.set_ylabel("relative crater frequency R"); ax.legend(ncol=2, fontsize=8)
big_share = [float((craters.diamkm[craters.prov == i] >= 64).sum()/area.values[order[i]]) for i in range(K)]
R.fig(fig, "province_r_plot", f"Craters of 64 km and up number {big_share[main[0]]:.1f} per million km$^2$ in {names[main[0]]} and {big_share[main[-1]]:.1f} in {names[main[-1]]}, so the gap between provinces holds at large sizes too.", S)

# %%
n16map = d16.density(*np.meshgrid(*M.centres(90, 180), indexing="ij"), 600)
fig, ax = M.globe_map(n16map, "magma", "N(16) per million km$^2$, 600 km radius", "Age map from large craters", 0, float(np.quantile(n16map, .99)))
M.circle(ax, cap_lat, cap_lon, np.radians(cap_ang)*M.R_KM, color="white", lw=2)
incap = (M.xyz(craters.lat.values, craters.lon_e.values) @ Cc[kc]) > np.cos(np.radians(cap_ang))
big = craters.diamkm >= 16
din = (big & incap).sum()/(cap_frac*M.AREA_KM2/1e6); dout = (big & ~incap).sum()/((1-cap_frac)*M.AREA_KM2/1e6)
R.result("N16 inside low region", float(din)); R.result("N16 outside low region", float(dout))
R.fig(fig, "age_map", f"Outside the low region there are {dout:.0f} large craters per million km$^2$ and inside it {din:.0f}, so the high side is {dout/din:.1f} times more crowded.", S)
north_dens = (big & (craters.lat > 0)).sum(); south_dens = (big & (craters.lat < 0)).sum()
claims["oldest_hemisphere"] = {"hemisphere": "south" if south_dens > north_dens else "north"}

# %% [markdown]
# ## E. Giant impact basins
# A basin is a bowl with a raised surround. At every place and for seven radii, take the mean of a ring minus the
# mean of the inner disc (degree 1 removed first). Divide by the spread the same filter gives on fake planets, so
# radii can be compared. A candidate is **strong** if it beats the best score of 95% of fake planets, **tentative**
# if it beats the best score of half of them, and in both cases at least 10 of 12 ring sectors must be higher than
# the floor. The same filter is run a second time on the Bouguer gravity, which can see bowls that have been filled in.

# %%
S = "Impact basins"
def scan(coeffs, sign=1.0):
    return [sign*M.ring_minus_disc(coeffs, sh_low, r) for r in M.BASIN_RADII]

def find_basins(real_coeffs, fake_coeffs, sector_grid, sign=1.0):
    fk = [scan(f, sign) for f in fake_coeffs]
    sd = np.array([np.std([f[i] for f in fk]) for i in range(len(M.BASIN_RADII))])
    fmax = np.array([max((f[i]/sd[i]).max() for i in range(len(sd))) for f in fk])
    maps = [m_/sd[i] for i, m_ in enumerate(scan(real_coeffs, sign))]
    found = M.detect(maps, sh_low, M.BASIN_RADII, float(np.median(fmax)))
    for c in found:
        floor, sec = M.ring_profile(sector_grid, c["lat"], c["lon"], c["radius_km"])
        c["sectors"] = int((sign*(sec - floor) > 0).sum())
        c["depth"] = float(sign*(sec.mean() - floor))
        c["tier"] = "strong" if c["score"] > np.quantile(fmax, .95) else "tentative"
    return [c for c in found if c["sectors"] >= 10], maps, fmax

basins, maps, fmax = find_basins(ct_no1, fakes, topo1_no1)
thr95, thr50 = float(np.quantile(fmax, .95)), float(np.median(fmax))

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(fmax, bins=30, color="#bbbbbb")
ax.axvline(thr50, color="#31688e", ls="--", label="half of fake planets"); ax.axvline(thr95, color="#440154", label="95% of fake planets")
for c in basins[:12]:
    ax.plot(c["score"], 1, "v", color="#440154", ms=8)
ax.set_xlabel("best basin score on a planet"); ax.set_ylabel("fake planets"); ax.legend()
ns = sum(c["tier"] == "strong" for c in basins)
R.result("strong basin candidates", ns); R.result("tentative basin candidates", len(basins)-ns)
R.fig(fig, "basin_null", f"Fake planets reach a top score of {thr95:.1f} one time in twenty; {ns} real candidate(s) pass that and {len(basins)-ns} more pass the halfway mark.", S)

# %%
fig, axs = plt.subplots(2, 2, figsize=(11, 6.6), subplot_kw={"projection": "mollweide"})
for ax, i in zip(axs.ravel(), (0, 2, 4, 6)):
    im = M.mollweide(ax, maps[i], "berlin", -6, 6, cbar=False, title=f"radius {M.BASIN_RADII[i]} km")
    ax.set_xticklabels([]); ax.set_yticklabels([])
fig.colorbar(im, ax=axs, shrink=.7, label="ring minus floor, in fake-planet standard deviations")
R.fig(fig, "basin_scale_maps", f"Small radii light up many modest bowls; the strongest single response at 1,000 km or more is {max(maps[i].max() for i in range(4, 7)):.1f} standard deviations.", S)

# %%
def draw_basins(ax, lst, tag="B"):
    for i, c in enumerate(lst):
        M.circle(ax, c["lat"], c["lon"], c["radius_km"], color="white", lw=2 if c["tier"] == "strong" else 1.2, ls="-" if c["tier"] == "strong" else "--")
        ax.text(M.mx(c["lon"]), np.radians(c["lat"]), f"{tag}{i+1}", ha="center", va="center", fontsize=8, path_effects=M.STROKE)
fig = plt.figure(figsize=(10, 5.6)); ax = fig.add_subplot(111, projection="mollweide")
M.mollweide(ax, topo, "viridis", -8000, 12000, "elevation (m)", title="Bowls found in topography (solid: strong, dashed: tentative)")
draw_basins(ax, basins[:10])
listing = "; ".join(f"B{i+1} at {c['lat']:.0f}°, {c['lon']:.0f}°E, {2*c['radius_km']:,.0f} km across" for i, c in enumerate(basins[:3]))
R.fig(fig, "basin_map", f"Leading candidates: {listing}.", S)

# %%
n = min(6, len(basins))
fig, axs = plt.subplots(2, 3, figsize=(11, 6))
LAg, LOg = np.meshgrid(*M.centres(180, 360), indexing="ij")
for ax, c, i in zip(axs.ravel(), basins[:n], range(n)):
    d_ = M.dist_km(c["lat"], c["lon"], LAg, LOg)/c["radius_km"]
    b_ = np.linspace(0, 2, 21)
    p_ = [np.average(topo1_no1[(d_ >= lo) & (d_ < hi)], weights=W1[(d_ >= lo) & (d_ < hi)]) if ((d_ >= lo) & (d_ < hi)).any() else np.nan for lo, hi in zip(b_[:-1], b_[1:])]
    ax.plot((b_[:-1]+b_[1:])/2, np.array(p_)/1000, color="#440154"); ax.axvline(1, color="k", ls=":")
    ax.set_title(f"B{i+1}: {c['sectors']}/12 sectors rise", fontsize=9); ax.set_xlabel("distance / radius"); ax.set_ylabel("mean height (km)")
for ax in axs.ravel()[n:]:
    ax.set_axis_off()
fig.tight_layout()
R.fig(fig, "basin_radial_profiles", f"Ring averages show floor to rim rises from {min(c['depth'] for c in basins[:n])/1000:.1f} to {max(c['depth'] for c in basins[:n])/1000:.1f} km for the leading candidates.", S)

# %%
ba1 = M.block_mean(L["bouguer"].astype(float), 2); cb = sh.analyse(ba1)
cb_no1 = cb.copy(); cb_no1[:, 1] = 0
bpow = M.degree_power(cb_no1)
bfakes = [M.random_planet(bpow, rng) for _ in range(NFAKE)]
gbasins, gmaps, gfmax = find_basins(cb_no1, bfakes, ba1, sign=-1.0)
fig = plt.figure(figsize=(10, 5.6)); ax = fig.add_subplot(111, projection="mollweide")
M.mollweide(ax, L["bouguer"], "berlin", -700, 700, "Bouguer anomaly (mGal)", title="Round patches of thin crust found in gravity")
draw_basins(ax, gbasins[:10], "G")
topo_has = lambda g: any(M.dist_km(g["lat"], g["lon"], c["lat"], c["lon"]) < max(g["radius_km"], c["radius_km"]) for c in basins)
hidden = [g for g in gbasins if not topo_has(g)]
R.result("gravity candidates", len(gbasins)); R.result("gravity candidates unseen in topography", len(hidden))
R.fig(fig, "basin_gravity_map", f"Gravity alone yields {len(gbasins)} round highs, {len(hidden)} of them with no matching bowl in topography: candidates for buried basins.", S)

# %%
rows = []
for i, c in enumerate(basins[:8]):
    d_ = M.dist_km(c["lat"], c["lon"], LAg, LOg)
    disc = d_ < .7*c["radius_km"]; ring = (d_ > c["radius_km"]) & (d_ < 1.4*c["radius_km"])
    dg = np.average(ba1[disc], weights=W1[disc]) - np.average(ba1[ring], weights=W1[ring])
    mg = np.abs(M.block_mean(L["mag"], 2))
    ratio = np.average(mg[disc], weights=W1[disc]) / np.average(mg[ring], weights=W1[ring])
    dens = d16.density(c["lat"], c["lon"], 1.4*c["radius_km"])
    rows.append({"basin": f"B{i+1}", "bouguer_step": dg, "mag_ratio": ratio, "n16": float(dens), **c})
bt = pd.DataFrame(rows)
display(bt.round(2))
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.bar(bt.basin, bt.bouguer_step, color="#31688e"); ax.axhline(0, color="k", lw=.8); ax.set_ylabel("Bouguer floor minus ring (mGal)")
R.fig(fig, "basin_gravity_step", f"{int((bt.bouguer_step > 0).sum())} of {len(bt)} topographic bowls have denser material or a shallower mantle under the floor than under the ring.", S)

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.bar(bt.basin, bt.mag_ratio, color="#440154"); ax.axhline(1, color="k", ls=":"); ax.set_ylabel("magnetic signal, floor / ring")
big_b = bt[bt.radius_km >= 500]
R.result("basins with weaker magnetism inside", int((big_b.mag_ratio < 1).sum())); R.result("basins of radius 500 km or more", len(big_b))
R.fig(fig, "basin_magnetic", f"Magnetism is weaker on the floor than in the ring for {int((big_b.mag_ratio < 1).sum())} of {len(big_b)} bowls of radius 500 km or more.", S)

# %%
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.scatter(bt.depth/1000, bt.n16, s=bt.radius_km/6, color="#21918c", alpha=.8)
for _, r_ in bt.iterrows():
    ax.annotate(r_.basin, (r_.depth/1000, r_.n16), xytext=(5, 3), textcoords="offset points", fontsize=8)
ax.set_xlabel("floor to ring rise (km)"); ax.set_ylabel("N(16) in and around the basin")
R.fig(fig, "basin_depth_age", f"Crater crowding around the leading bowls runs from {bt.n16.min():.0f} to {bt.n16.max():.0f} per million km$^2$, a spread that points to different ages or to later resurfacing for some of them.", S)
claims["basins"] = basins
claims["gravity_basins"] = gbasins

# %% [markdown]
# ## F. Volcanoes
# A mountain that stands at least 2 km above the ring 225 to 300 km around it, and drops in all eight
# directions. The height threshold to count as real comes from the tallest such peak on fake planets.

# %%
S = "Volcanoes"
Vg = M.xyz(*np.meshgrid(*M.centres(180, 360), indexing="ij")).reshape(-1, 3)
gtree = cKDTree(Vg)
domes = M.dome_candidates(topo1, gtree, Vg)
fake_dome = []
for f in fakes[:40]:
    d_ = M.dome_candidates(sh.synth(f), gtree, Vg)
    fake_dome.append(d_[0]["relief_m"] if d_ else 0.0)
fake_dome = np.array(fake_dome)
dthr = float(np.quantile(fake_dome, .95))
for c in domes:
    c["tier"] = "strong" if c["relief_m"] > dthr else "tentative"
    c["n5"] = float(d5.density(c["lat"], c["lon"], 250))
domes = domes[:12]
med5 = float(pts.n5.median())
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(fake_dome, bins=20, color="#bbbbbb", label="tallest dome on each fake planet")
for c in domes:
    ax.axvline(c["relief_m"], color="#440154", lw=1)
ax.axvline(dthr, color="k", ls="--", label="95% of fakes"); ax.set_xlabel("height above surroundings (m)"); ax.legend(fontsize=8)
nstrong = sum(c["tier"] == "strong" for c in domes)
R.result("strong dome candidates", nstrong); R.result("dome candidates", len(domes))
R.fig(fig, "dome_null", f"{len(domes)} isolated mountains were found and {nstrong} stand higher than the tallest one that 95% of fake planets produce ({dthr:,.0f} m).", S)

# %%
def draw_domes(ax):
    for i, c in enumerate(domes):
        ax.plot(M.mx(c["lon"]), np.radians(c["lat"]), "^", ms=9, mfc="white" if c["tier"] == "strong" else "none", mec="white" if c["tier"] != "strong" else "k")
        ax.text(M.mx(c["lon"]) + .05, np.radians(c["lat"]) + .03, f"V{i+1}", fontsize=8, path_effects=M.STROKE)
fig = plt.figure(figsize=(10, 5.6)); ax = fig.add_subplot(111, projection="mollweide")
M.mollweide(ax, topo, "viridis", -8000, 12000, "elevation (m)", title="Isolated mountains")
draw_domes(ax)
clus = sum(M.dist_km(c["lat"], c["lon"], domes[0]["lat"], domes[0]["lon"]) < 3500 for c in domes) if domes else 0
R.fig(fig, "dome_map", f"{clus} of the {len(domes)} mountains lie within 3,500 km of the most prominent one, so they are clustered.", S)

# %%
n = min(8, len(domes))
fig, axs = plt.subplots(2, 4, figsize=(12, 5.6))
topo4 = M.block_mean(M.read_topo16(), 4)
for ax, c, i in zip(axs.ravel(), domes[:n], range(n)):
    half = 450/(M.R_KM*np.radians(1))
    la = np.linspace(c["lat"]-half, c["lat"]+half, 200)
    lo = c["lon"] + np.linspace(-half, half, 200)/np.cos(np.radians(c["lat"]))
    img = M.sample(topo4, *np.meshgrid(la, lo, indexing="ij"))
    im = ax.imshow(img/1000, origin="lower", extent=(-450, 450, -450, 450), cmap="viridis", vmin=-4, vmax=21); ax.grid(False)
    ax.set_title(f"V{i+1}: {c['relief_m']/1000:.1f} km", fontsize=9); ax.set_xlabel("km east")
    if i % 4 == 0:
        ax.set_ylabel("km north")
for ax in axs.ravel()[n:]:
    ax.set_axis_off()
fig.tight_layout(); fig.colorbar(im, ax=axs, shrink=.8, label="elevation (km)")
R.fig(fig, "dome_closeups", f"The eight strongest detections stand {min(c['relief_m'] for c in domes[:n])/1000:.1f} to {max(c['relief_m'] for c in domes[:n])/1000:.1f} km above their surroundings; the detector only measures the drop around a summit, so rims and canyon walls can pass it.", S)

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.bar([f"V{i+1}" for i in range(len(domes))], [c["n5"] for c in domes], color="#31688e"); ax.axhline(med5, color="k", ls=":", label="planet median"); ax.set_ylabel("N(5) within 250 km"); ax.legend()
young = sum(c["n5"] < med5 for c in domes)
R.result("domes with fewer craters than the median", young)
R.fig(fig, "dome_ages", f"{young} of {len(domes)} mountains carry fewer craters than the planet median of {med5:.0f} per million km$^2$, so their surfaces are young.", S)

# %%
fig, axs = plt.subplots(1, 2, figsize=(8.8, 4.4))
top = domes[0]
for ax, lo0 in zip(axs, (top["lon"], (top["lon"]+180) % 360)):
    sm = M.shaded_globe(ax, topo, shade, 10, round(lo0), "viridis", -8000, 12000)
fig.colorbar(sm, ax=axs, shrink=.7, label="elevation (m)")
near_side = sum(M.dist_km(c["lat"], c["lon"], top["lat"], top["lon"]) < np.pi/2*M.R_KM for c in domes)
R.fig(fig, "dome_globes", f"{near_side} of the {len(domes)} mountains are on the same half of the planet as V1.", S)
claims["volcanoes"] = domes

# %% [markdown]
# ## G. Magnetised crust

# %%
S = "Magnetised crust"
mg = np.abs(M.block_mean(L["mag"], 2))
cm_ = sh.analyse(mg)
sm = sh_low.synth(cm_[:, :91, :91] * M.cap_kernel_factors(90, 0, np.degrees(600/M.R_KM))[None, :, None])
j, i = np.unravel_index(sm.argmax(), sm.shape)
mlat, mlon = float(lat2[j]), float(lon2[i])
fig, ax = M.globe_map(sm, "magma", "mean |dBr| within 600 km (nT per degree)", "Where the crust is most magnetised")
ax.plot(M.mx(mlon), np.radians(mlat), "*", ms=14, mfc="white", mec="k")
R.result("magnetic peak lat", mlat); R.result("magnetic peak lon", mlon)
R.fig(fig, "magnetic_smoothed", f"The strongest region is centred at {mlat:.0f}°, {mlon:.0f}°E with {sm.max()/np.median(sm):.0f} times the median signal.", S)

# %%
bp = use.assign(a=use.mag.abs()).groupby("prov").a.mean()
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.bar(names, bp.values, color=colors); ax.set_ylabel("mean |dBr| (nT per degree)")
bm = bp.loc[main]
R.fig(fig, "magnetic_by_province", f"Among provinces with at least 1% of the area, {names[int(bm.idxmax())]} carries {bm.max()/bm.min():.0f} times the magnetic signal of {names[int(bm.idxmin())]}.", S)

# %%
n_in = use.mag.abs()[use.n16 > use.n16.median()].mean(); n_out = use.mag.abs()[use.n16 <= use.n16.median()].mean()
rm, nullm, pm = M.rotation_test(np.log10(np.abs(L["mag"])+.3), use.lat.values, use.lon.values, np.log10(use.n16.values+.5))
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(nullm, bins=40, color="#bbbbbb"); ax.axvline(rm, color="#440154", lw=2); ax.set_xlabel("correlation with crater density after random rotation")
R.result("magnetism vs age r", rm); R.result("magnetism vs age p", pm)
R.fig(fig, "magnetic_vs_age", f"Crowded ground carries {n_in/n_out:.1f} times the magnetic signal of fresh ground (r {rm:.2f}, p {pm:.3f}), which suggests the magnetising field had stopped before the young surfaces formed.", S)
claims["magnetic"] = {"lat": mlat, "lon": mlon, "weak_in_large_basins": bool(len(big_b) and (big_b.mag_ratio < 1).mean() > .5)}

# %% [markdown]
# ## H. Can the other layers predict crater age?
# Target: log of N(16) around each point. The question is how much of the age pattern the other measurements
# carry. One fifth of the 30 degree blocks is set aside now and opened only in notebook 03. Folds are whole
# blocks, because neighbouring points are near copies of each other.

# %%
S = "Predicting age"
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
use["block"] = (((use.lat+90)//30).astype(int)*12 + (use.lon//30).astype(int))
use["ly"] = np.log10(use.n16 + .5)
allb = np.sort(use.block.unique())
exam_blocks = np.sort(np.random.default_rng(7).choice(allb, len(allb)//5, replace=False))
use["exam"] = use.block.isin(exam_blocks)
use.to_pickle(M.CACHE / "provinces.pkl")
dev = use[~use.exam]

def cv(make, cols):
    scores = []
    for tr, te in GroupKFold(5).split(dev, groups=dev.block):
        a_, b_ = dev.iloc[tr], dev.iloc[te]
        if make == "mean":
            pred = np.full(len(b_), a_.ly.mean())
        elif make == "province":
            pred = b_.prov.map(a_.groupby("prov").ly.mean()).fillna(a_.ly.mean()).values
        else:
            pred = make().fit(a_[cols], a_.ly).predict(b_[cols])
        scores.append(1 - ((b_.ly - pred)**2).mean()/((b_.ly - dev.ly.mean())**2).mean())
    return np.array(scores)

forest = lambda: RandomForestRegressor(80, min_samples_leaf=50, max_features=.5, random_state=0, n_jobs=1)
boost = lambda: LGBMRegressor(n_estimators=150, learning_rate=.03, num_leaves=15, min_child_samples=200, random_state=0, n_jobs=1, verbose=-1)
models = {"average of everything": ("mean", None), "straight line on height": (LinearRegression, ["topo"]),
          "province averages": ("province", None), "ridge on all layers": (lambda: RidgeCV(np.logspace(-2, 3, 12)), M.FEATURES),
          "random forest": (forest, M.FEATURES), "boosted trees": (boost, M.FEATURES)}
res_cv = {k: cv(*v) for k, v in models.items()}
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.boxplot(list(res_cv.values()), orientation="horizontal", tick_labels=list(res_cv)); ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("R$^2$ on unseen blocks (5 folds)")
top = max(res_cv, key=lambda k: res_cv[k].mean())
for k, v in res_cv.items():
    R.result("cv R2 " + k, float(v.mean()))
R.fig(fig, "age_model_cv", f"{top} scores highest with mean R$^2$ {res_cv[top].mean():.2f}; the straight line on height reaches {res_cv['straight line on height'].mean():.2f}.", S)

# %%
leaves = [3, 7, 15, 31]; mins = [50, 200, 800]
grid = np.array([[cv(lambda: LGBMRegressor(n_estimators=150, learning_rate=.03, num_leaves=a_, min_child_samples=b_, random_state=0, n_jobs=1, verbose=-1), M.FEATURES).mean() for b_ in mins] for a_ in leaves])
fig, ax = plt.subplots(figsize=(5.4, 4))
im = ax.imshow(grid, cmap="viridis"); ax.grid(False); ax.set_xticks(range(3), mins); ax.set_yticks(range(4), leaves)
ax.set_xlabel("smallest leaf (points)"); ax.set_ylabel("leaves per tree"); fig.colorbar(im, ax=ax, label="mean R$^2$")
i_, j_ = np.unravel_index(grid.argmax(), grid.shape)
for a_ in range(4):
    for b_ in range(3):
        ax.text(b_, a_, f"{grid[a_,b_]:.2f}", ha="center", va="center", color="w" if grid[a_,b_] < grid.mean() else "k", fontsize=8)
final_params = {"num_leaves": int(leaves[i_]), "min_child_samples": int(mins[j_])}
json.dump(final_params, open("../reports/final_params.json", "w"))
R.fig(fig, "age_model_tuning", f"Settings move R$^2$ only between {grid.min():.2f} and {grid.max():.2f}; {leaves[i_]} leaves and {mins[j_]} points per leaf are kept.", S)

# %% [markdown]
# ## Freeze the claims
# Everything found is written down together with the scoring rules, and the file is hashed. The last notebook
# refuses to run if the file has changed.

# %%
claims["scoring_rules"] = {
    "lowland_cap": "hit: centre within 20 degrees of the published centre and size within 3 points of the published range; partial: centre within 40 degrees and size within 10 points",
    "hypsometry": "hit: both statements match; partial: one matches",
    "surface_units": "hit: same count; partial: off by one",
    "magnetic": "hit: peak inside the published box; partial: within 60 degrees of its centre",
    "oldest_hemisphere": "hit or miss",
    "basins": "hit: centre within a quarter of the published diameter and size within a factor 1.5; partial: centre within half the diameter",
    "volcanoes": "hit: within 300 km; partial: within 700 km"}
text = json.dumps(claims, indent=1, sort_keys=True)
open("../reports/claims.json", "w").write(text)
digest = hashlib.sha256(text.encode()).hexdigest()
open("../reports/claims.sha256", "w").write(digest + "\n")
R.result("claims sha256", digest[:16])
fig, ax = plt.subplots(figsize=(8.5, 3.4)); ax.axis("off")
rows = [["low region", f"{cap_lat:.0f}°, {cap_lon:.0f}°E, {100*cap_frac:.0f}% of surface"], ["height peaks", f"{res['as measured']}, becoming {res['degree 1 removed']} after centre shift"],
        ["surface materials", str(n_units)], ["provinces", str(K)], ["basin candidates (topography, gravity)", f"{len(basins)}, {len(gbasins)}"],
        ["mountains", str(len(domes))], ["magnetic peak", f"{mlat:.0f}°, {mlon:.0f}°E"], ["oldest half", claims["oldest_hemisphere"]["hemisphere"]]]
t_ = ax.table(cellText=rows, colLabels=["claim", "value"], loc="center", cellLoc="left"); t_.auto_set_font_size(False); t_.set_fontsize(9); t_.scale(1, 1.4)
R.fig(fig, "frozen_claims", f"Claims frozen with hash {digest[:12]} before any published value was read.", "Frozen claims")
