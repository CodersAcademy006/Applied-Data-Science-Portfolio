# %% [markdown]
# # Planet hunt, part 0: what we have
#
# NASA's Kepler telescope stared at one patch of sky between 2009 and 2013 and wrote down the brightness of about
# 200,000 stars every half hour. When a planet passes in front of its star, the star gets very slightly dimmer for a
# few hours, then again one orbit later. That repeating dip is called a **transit**.
#
# This study looks for those dips **blind**: the search gets time and brightness and has no idea which star is
# supposed to have a planet. The lists of known planets stay shut until it is time to score.
#
# **Words used here**
# * **Light curve**: brightness of one star against time.
# * **Quarter**: Kepler rolled a quarter turn every three months, so the data comes in 17 chunks.
# * **SAP and PDC flux**: the raw count of light, and the version the mission already cleaned of telescope effects. I use PDC.
# * **Centroid**: where on the camera the middle of the star's light sits.
# * **ppm**: parts per million. An Earth crossing a Sun dims it by about 84 ppm.
#
# **Sources** (public NASA data, free to use with credit to the Kepler mission and the NASA Exoplanet Archive):
# light curves from the MAST public bucket, star properties from the Exoplanet Archive table of Kepler stars.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display
from picked import Picked
from data import OUT
from data import DATA, stars, raw, CADENCE
rep = Picked(OUT); SEC = "What we have"
S = stars()
KEEP = ("t", "flux", "q", "cx", "cy")
def slim(d):
    """Times in full precision, everything else at half, so 300 stars fit comfortably in memory."""
    return {k: (v if k == "t" else v.astype(np.float32) if v.dtype.kind == "f" else v.astype(np.int16)) for k, v in d.items() if k in KEEP}
curves = {int(k): slim(raw(k)) for k in S.kepid}
display(S.head())
n_points = np.array([len(curves[k]["t"]) for k in S.kepid])
rep.result("stars searched", len(S)); rep.result("brightness measurements", int(n_points.sum()))
rep.result("download size, GB", round(sum(float(np.load(DATA / "lc" / f"{k}.npz")["n_bytes"]) for k in S.kepid) / 1e9, 2))

# %% [markdown]
# ## The stars
# Only the columns the search is allowed to see: brightness class, temperature, gravity, size, noise level and position.

# %%
fig, ax = plt.subplots(figsize=(7, 6))
sc = ax.scatter(S.ra, S.dec, c=S.kepmag, s=14, cmap="viridis_r")
plt.colorbar(sc, label="Kepler magnitude (smaller is brighter)")
ax.set_xlabel("right ascension (degrees)"); ax.set_ylabel("declination (degrees)"); ax.set_title("The stars on the sky")
rep.fig(fig, "sky", f"{len(S)} stars spread over {S.ra.max()-S.ra.min():.0f} by {S.dec.max()-S.dec.min():.0f} degrees of the Kepler field, in Cygnus and Lyra.", SEC)

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(S.kepmag, bins=30); ax.set_xlabel("Kepler magnitude"); ax.set_ylabel("stars"); ax.set_title("How bright are they")
rep.fig(fig, "magnitudes", f"Magnitudes run from {S.kepmag.min():.1f} to {S.kepmag.max():.1f} with a middle value of {S.kepmag.median():.1f}; all are far too faint to see by eye.", SEC)

fig, ax = plt.subplots(figsize=(7, 4.5))
sc = ax.scatter(S.teff, S.logg, c=np.log10(S.radius), s=14, cmap="coolwarm")
ax.invert_xaxis(); ax.invert_yaxis(); plt.colorbar(sc, label="log10 of radius (Sun = 0)")
ax.set_xlabel("temperature (K)"); ax.set_ylabel("surface gravity, log g"); ax.set_title("What kind of stars")
rep.fig(fig, "star_types", f"{(S.radius < 1.5).mean():.0%} of the stars are smaller than 1.5 Suns; low gravity points higher up the plot are swollen older stars, where the same planet makes a much shallower dip.", SEC)

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(np.clip(S.radius, 0, 4), bins=40); ax.set_xlabel("star radius (Suns, capped at 4)"); ax.set_ylabel("stars")
ax.set_title("Star sizes set how deep a transit is")
earth = 84 / np.median(S.radius) ** 2
rep.fig(fig, "radii", f"The middle star is {np.median(S.radius):.2f} Suns across, so an Earth sized planet would dim it by about {earth:.0f} ppm.", SEC)

# %% [markdown]
# ## One light curve, raw and cleaned

# %%
def show(k):
    z = np.load(DATA / "lc" / f"{k}.npz"); ok = z["SAP_QUALITY"] == 0
    return z, ok
pick = int(S.iloc[(S.kepmag - S.kepmag.median()).abs().argsort().iloc[0]].kepid)
z, ok = show(pick)
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ax[0].plot(z["TIME"][ok], z["SAP_FLUX"][ok], ".", ms=1); ax[0].set_ylabel("SAP (electrons/s)"); ax[0].set_title(f"KIC {pick}: four years of one star")
ax[1].plot(z["TIME"][ok], z["PDCSAP_FLUX"][ok], ".", ms=1, color="C1"); ax[1].set_ylabel("PDC (electrons/s)"); ax[1].set_xlabel("time (days, Kepler calendar)")
jump = lambda f: np.ptp([np.nanmedian(f[ok & (z['quarter'] == q)]) for q in np.unique(z['quarter'])]) / np.nanmedian(f[ok])
rep.fig(fig, "raw_vs_pdc", f"Each quarter lands on different pixels, so the raw level jumps by up to {jump(z['SAP_FLUX']):.1%}; the cleaned version still jumps by {jump(z['PDCSAP_FLUX']):.1%}, which is why every quarter is scaled by its own middle value.", SEC)

d = curves[pick]
fig, ax = plt.subplots(figsize=(11, 3.2))
m = (d["t"] > d["t"][0] + 100) & (d["t"] < d["t"][0] + 130)
ax.plot(d["t"][m], d["flux"][m] * 1e6, ".", ms=3); ax.set_xlabel("time (days)"); ax.set_ylabel("change (ppm)"); ax.set_title("Thirty days of the same star")
rep.fig(fig, "thirty_days", f"Point to point the brightness scatters by {np.std(np.diff(d['flux'][m]))/np.sqrt(2)*1e6:.0f} ppm, one measurement every {CADENCE*24*60:.0f} minutes.", SEC)

q = d["q"] == np.unique(d["q"])[3]
fig, ax = plt.subplots(figsize=(6, 5))
sc = ax.scatter(d["cx"][q], d["cy"][q], c=d["t"][q], s=3)
plt.colorbar(sc, label="time (days)"); ax.set_xlabel("centroid column (pixels)"); ax.set_ylabel("centroid row (pixels)"); ax.set_title("Where the light sits, one quarter")
rep.fig(fig, "centroid_drift", f"Over one quarter the light centre wanders by {np.nanstd(d['cx'][q])*1000:.1f} thousandths of a pixel across; a dip that drags it sideways is coming from a neighbouring star.", SEC)

# %% [markdown]
# ## Coverage, noise and variety

# %%
bins = np.arange(min(c["t"][0] for c in curves.values()), max(c["t"][-1] for c in curves.values()) + 5, 5)
cover = np.array([np.histogram(curves[k]["t"], bins)[0] / (5 / CADENCE) for k in S.kepid])
cover = cover[np.argsort(cover.mean(1))]
fig, ax = plt.subplots(figsize=(11, 5))
im = ax.imshow(cover, aspect="auto", extent=[bins[0], bins[-1], 0, len(S)], cmap="Blues", vmin=0, vmax=1)
plt.colorbar(im, label="share of 5 days observed"); ax.grid(False)
ax.set_xlabel("time (days)"); ax.set_ylabel("star (sorted by coverage)"); ax.set_title("When each star was watched")
rep.fig(fig, "coverage", f"The typical star is covered {np.median(cover.mean(1)):.0%} of the time; the pale vertical stripes are monthly data downloads and spacecraft pauses shared by every star.", SEC)

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(n_points, bins=30); ax.set_xlabel("good measurements per star"); ax.set_ylabel("stars")
rep.fig(fig, "points_per_star", f"A typical star has {np.median(n_points):,.0f} good measurements, the thinnest {n_points.min():,}.", SEC)

lost = []
for k in S.kepid:
    z = np.load(DATA / "lc" / f"{k}.npz"); lost.append(1 - len(curves[int(k)]["t"]) / len(z["TIME"]))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(np.array(lost) * 100, bins=30); ax.set_xlabel("points dropped by the quality flag or missing (%)"); ax.set_ylabel("stars")
rep.fig(fig, "dropped", f"The mission's quality flag and blank values remove {np.median(lost):.1%} of points on the typical star; only flag zero is kept.", SEC)

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(S.kepmag, S.cdpp6h, s=12); ax.set_yscale("log"); ax.set_xlabel("Kepler magnitude"); ax.set_ylabel("mission noise estimate over 6 hours (ppm)")
rho = S[["kepmag", "cdpp6h"]].corr("spearman").iloc[0, 1]
rep.fig(fig, "noise_vs_mag", f"Fainter stars are noisier (rank correlation {rho:.2f}), but the spread at any one brightness is large because some stars flicker by themselves.", SEC)

rng = np.random.default_rng(1)
some = rng.choice(S.kepid, 12, replace=False)
fig, ax = plt.subplots(6, 2, figsize=(12, 10), sharex=True)
for a, k in zip(ax.ravel(), some):
    c = curves[int(k)]; a.plot(c["t"], c["flux"] * 1e6, ".", ms=.7); a.set_title(f"KIC {k}", fontsize=9)
    lim = np.percentile(np.abs(c["flux"]), 99.5) * 1e6; a.set_ylim(-1.5 * lim, 1.5 * lim)
fig.supylabel("change in brightness (ppm)"); fig.supxlabel("time (days)")
swing = np.array([np.percentile(curves[int(k)]["flux"], 95) - np.percentile(curves[int(k)]["flux"], 5) for k in S.kepid]) * 1e6
rep.fig(fig, "gallery_curves", f"Twelve stars picked at random. Across all stars the middle 90% of points spans {np.median(swing):,.0f} ppm on the typical star and over {np.percentile(swing, 90):,.0f} ppm on the liveliest tenth.", SEC)

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(np.log10(swing), bins=40); ax.axvline(np.log10(84), color="C3", ls="--"); ax.set_xlabel("log10 of brightness swing (ppm)"); ax.set_ylabel("stars")
rep.fig(fig, "swing", f"{(swing > 840).mean():.0%} of stars swing more than ten Earth sized dips (dashed line marks one), so slow changes must be removed before searching.", SEC)
