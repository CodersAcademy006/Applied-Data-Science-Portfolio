# %% [markdown]
# # Planet hunt, part 1: clean the light and look at the noise
#
# A transit of a small planet is far smaller than the slow changes in a star's brightness. Before searching, the slow
# part has to go without taking the dips with it. This notebook checks the cleaning, measures what noise is left, and
# tests some guesses written down first.
#
# **Cleaning, one reason per rule**
# 1. Keep only points with quality flag 0, because flagged points have known telescope trouble.
# 2. Divide each quarter by its own middle value, because the level jumps between quarters.
# 3. Subtract a running median two days wide, fitted separately between holes, because spots and drift are slower than a transit.
# 4. Drop the first half day after each hole, because the camera is still warming up.
# 5. Remove upward spikes above 4 noise widths. Downward points are never removed, because a transit is downward.
# 6. Average pairs of points to one hour, which halves the running time.
#
# **Guesses written before looking** (verdicts are computed below)
# * H1: fainter stars are noisier after cleaning.
# * H2: the noise is independent from point to point, so averaging 12 points cuts it by the square root of 12.
# * H3: cleaning cuts the noise at least in half for most stars.
# * H4: most stars show a clear rotation ripple bigger than ten Earth sized dips.
# * H5: a transit of an Earth sized planet is below the single point noise on every star here.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.stats import spearmanr
from IPython.display import display
from picked import Picked
from data import OUT
from data import stars, raw, prepare, trend, bin_series, segments, scale, CADENCE
from vet import rotation
from search import frequencies, periodogram, duration_fraction
from inject import model
rep = Picked(OUT); SEC = "Cleaning and noise"; SEC2 = "Written guesses"; SEC3 = "What a transit looks like"
S = stars()
def slim(d):
    """Times in full precision, everything else at half, so 300 stars fit comfortably in memory."""
    return {k: (v if k == "t" else v.astype(np.float32) if v.dtype.kind == "f" else v.astype(np.int16)) for k, v in d.items() if k in KEEP}
R, D = {}, {}
for k in S.kepid:
    full = raw(k)
    KEEP = ("t", "flux", "q"); R[int(k)] = slim(full)
    KEEP = ("t", "y", "w", "q"); D[int(k)] = slim(prepare(full))
ids = [int(k) for k in S.kepid]
before = np.array([scale(R[k]["flux"]) for k in ids]) * 1e6
after = np.array([scale(D[k]["y"]) for k in ids]) * 1e6
S["noise_ppm"] = after
rep.result("typical noise before cleaning, ppm", round(float(np.median(before)), 1))
rep.result("typical noise per half hour after cleaning, ppm", round(float(np.median(after)), 1))

# %% [markdown]
# ## The cleaning, shown on a restless star

# %%
rot = {k: rotation(R[k]) for k in ids}
k = sorted(ids, key=lambda i: rot[i][2])[int(0.9 * len(ids))]
d = R[k]; tr = trend(d["t"], d["flux"])
m = (d["t"] > d["t"][0] + 200) & (d["t"] < d["t"][0] + 260)
fig, ax = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
ax[0].plot(d["t"][m], d["flux"][m] * 1e6, ".", ms=2); ax[0].plot(d["t"][m], tr[m] * 1e6, color="C3", lw=1); ax[0].set_ylabel("ppm"); ax[0].set_title(f"KIC {k}: brightness and the slow part (red)")
ax[1].plot(d["t"][m], (d["flux"] - tr)[m] * 1e6, ".", ms=2, color="C1"); ax[1].set_ylabel("what is left (ppm)"); ax[1].set_xlabel("time (days)")
rep.fig(fig, "detrend_example", f"On this star the slow part swings by {np.ptp(tr[m])*1e6:,.0f} ppm and what remains scatters by {scale((d['flux']-tr)[m])*1e6:,.0f} ppm.", SEC)

methods = [("median", 1.0), ("median", 2.0), ("median", 4.0), ("spline", 1.5)]
demo = d["flux"] + model(d["t"], 9.3, d["t"][m][0] + 5, 6.0, 0.2, S.mass[S.kepid == k].iloc[0], S.radius[S.kepid == k].iloc[0])
fig, ax = plt.subplots(len(methods), 1, figsize=(11, 7), sharex=True)
w = (d["t"] > d["t"][m][0] + 3.5) & (d["t"] < d["t"][m][0] + 6.5)
true_depth = -(demo - d["flux"])[w].min() * 1e6
kept = {}
for a, (meth, win) in zip(ax, methods):
    flat = demo - trend(d["t"], demo, meth, win)
    a.plot(d["t"][w], flat[w] * 1e6, ".", ms=3); a.set_title(f"{meth}, {win} days"); a.set_ylabel("ppm")
    inside = (demo - d["flux"])[w] < -0.8 * true_depth / 1e6
    kept[f"{meth} {win}"] = -(np.median(flat[w][inside]) - np.median(flat[w][~inside])) * 1e6 / true_depth
ax[-1].set_xlabel("time (days)")
rep.fig(fig, "detrend_dip", f"A planted {true_depth:,.0f} ppm dip keeps " + ", ".join(f"{v:.0%} of its depth with {n}" for n, v in kept.items()) + ". Narrow windows eat the dip they are meant to protect.", SEC)

fig, ax = plt.subplots(figsize=(6, 5.5))
ax.loglog(before, after, ".", ms=5); lim = [min(after.min(), before.min()), max(before.max(), after.max())]; ax.plot(lim, lim, "k--", lw=1)
ax.set_xlabel("noise before (ppm)"); ax.set_ylabel("noise after (ppm)"); ax.set_title("Each dot is a star")
ratio = before / after
rep.fig(fig, "noise_before_after", f"Cleaning cuts the noise by a factor of {np.median(ratio):.1f} on the typical star and leaves {(ratio < 1.1).mean():.0%} of stars almost unchanged.", SEC)

fig, ax = plt.subplots(figsize=(7, 4))
sc = ax.scatter(S.kepmag, after, c=np.log10(S.radius), s=14, cmap="coolwarm"); ax.set_yscale("log")
plt.colorbar(sc, label="log10 radius"); ax.set_xlabel("Kepler magnitude"); ax.set_ylabel("noise after cleaning (ppm)")
rho_mag = spearmanr(S.kepmag, after).statistic
rep.fig(fig, "noise_after_vs_mag", f"Rank correlation between faintness and leftover noise is {rho_mag:.2f}.", SEC)

clipped = np.array([len(R[k]["t"]) - len(D[k]["t"]) for k in ids]) / np.array([len(R[k]["t"]) for k in ids])
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.hist(clipped * 100, bins=30); ax.set_xlabel("points removed by warm up trim and spike clipping (%)"); ax.set_ylabel("stars")
rep.fig(fig, "trim_cost", f"The trim and the clipping together remove {np.median(clipped):.1%} of points on the typical star.", SEC)

nq = max(D[k]["q"].max() for k in ids) + 1
heat = np.full((len(ids), nq), np.nan)
for i, k in enumerate(ids):
    for q in np.unique(D[k]["q"]):
        heat[i, q] = scale(D[k]["y"][D[k]["q"] == q]) * 1e6 / after[i]
heat = heat[np.argsort(after)]
fig, ax = plt.subplots(figsize=(8, 6))
im = ax.imshow(heat, aspect="auto", cmap="RdBu_r", vmin=0.6, vmax=1.4); ax.grid(False)
plt.colorbar(im, label="quarter noise / that star's usual noise"); ax.set_xlabel("quarter file number"); ax.set_ylabel("star (quiet at top)")
col = np.nanmedian(heat, 0)
rep.fig(fig, "quarter_noise", f"Noise differs by quarter: the worst quarter is {col.max():.2f} times the usual and the best {col.min():.2f}, so each quarter gets its own weight in the search.", SEC)

sizes = np.array([1, 2, 4, 8, 12, 24, 48])
curve = []
for k in ids:
    t, y, w = D[k]["t"], D[k]["y"], D[k]["w"]
    base = scale(y)
    curve.append([scale(bin_series(t, y, w, s)[1]) / base for s in sizes])
curve = np.array(curve)
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.loglog(sizes / 2, np.median(curve, 0), "o-", label="typical star"); ax.fill_between(sizes / 2, np.percentile(curve, 10, 0), np.percentile(curve, 90, 0), alpha=.2, label="10th to 90th percentile")
ax.loglog(sizes / 2, 1 / np.sqrt(sizes), "k--", label="if every point were independent")
ax.set_xlabel("averaging time (hours)"); ax.set_ylabel("noise relative to one point"); ax.legend()
red = np.median(curve[:, 4]) * np.sqrt(12)
rep.fig(fig, "red_noise", f"Averaging 12 points (6 hours) leaves {red:.1f} times more noise than independent points would, so a simple signal to noise number overstates how sure a detection is.", SEC)

ac = np.array([[np.corrcoef(D[k]["y"][:-lag], D[k]["y"][lag:])[0, 1] for lag in range(1, 25)] for k in ids])
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(np.arange(1, 25) / 2, np.median(ac, 0), "o-"); ax.fill_between(np.arange(1, 25) / 2, np.percentile(ac, 10, 0), np.percentile(ac, 90, 0), alpha=.2)
ax.axhline(0, color="k", lw=.8); ax.set_xlabel("time between two points (hours)"); ax.set_ylabel("correlation")
rep.fig(fig, "autocorrelation", f"Neighbouring points are correlated at {np.median(ac[:,0]):.2f} on the typical star and above {np.percentile(ac[:,0],90):.2f} on the worst tenth.", SEC)

prot = np.array([rot[k][0] for k in ids]); pamp = np.array([rot[k][2] for k in ids]) * 1e6; ppow = np.array([rot[k][1] for k in ids])
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.hist(prot[ppow > 0.1], bins=np.arange(0, 47, 2)); ax.set_xlabel("strongest ripple period (days)"); ax.set_ylabel("stars with a clear ripple")
rep.fig(fig, "rotation_periods", f"{(ppow > 0.1).sum()} stars have a clear ripple (it explains over a tenth of their variance), with a middle period of {np.median(prot[ppow > 0.1]):.1f} days.", SEC)

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(S.teff, pamp, s=10); ax.set_yscale("log"); ax.invert_xaxis(); ax.set_xlabel("star temperature (K)"); ax.set_ylabel("ripple size (ppm)")
rep.fig(fig, "rotation_amp", f"Ripple size against temperature has rank correlation {spearmanr(S.teff, pamp).statistic:.2f}; cooler stars carry more spots on average when this is negative.", SEC)

# %% [markdown]
# ## Verdicts on the written guesses

# %%
big = ((ppow > 0.1) & (pamp > 840)).mean()
earth_depth = 84 / S.radius.to_numpy() ** 2
half = (ratio >= 2).mean()
table = pd.DataFrame([
    ("H1 fainter stars are noisier", f"rank correlation {rho_mag:.2f}", rho_mag > 0.3),
    ("H2 noise averages down like independent points", f"6 hour noise is {red:.1f} times the ideal", red < 1.2),
    ("H3 cleaning halves the noise for most stars", f"{half:.0%} of stars", half > 0.5),
    ("H4 most stars ripple more than ten Earth dips", f"{big:.0%} of stars", big > 0.5),
    ("H5 an Earth dip is below one point's noise everywhere", f"{(earth_depth < after).mean():.0%} of stars", (earth_depth < after).all()),
], columns=["guess", "measured", "held"])
table["verdict"] = np.where(table.held, "held", "failed")
display(table)
for i, r in table.iterrows():
    rep.result(f"H{i+1}", f"{r.verdict}: {r.measured}")
fig, ax = plt.subplots(figsize=(9, 2.6)); ax.axis("off"); ax.grid(False)
tb = ax.table(cellText=table[["guess", "measured", "verdict"]].values, colLabels=["guess", "measured", "verdict"], loc="center", cellLoc="left", colWidths=[.52, .36, .1])
tb.auto_set_font_size(False); tb.set_fontsize(9); tb.scale(1, 1.5)
rep.fig(fig, "verdicts", f"{table.held.sum()} of {len(table)} guesses held.", SEC2)

# %% [markdown]
# ## What the search is looking for

# %%
t = np.arange(-0.3, 0.3, CADENCE / 10)
fig, ax = plt.subplots(figsize=(8, 4.2))
for b in (0.0, 0.5, 0.8, 0.95):
    ax.plot(t * 24, model(t, 10, 0, 11, b, 1, 1) * 1e6, label=f"crossing height {b}")
ax.set_xlabel("hours from mid transit"); ax.set_ylabel("change (ppm)"); ax.legend(); ax.set_title("A giant planet on a 10 day orbit round a Sun")
rep.fig(fig, "transit_shapes", "A central crossing gives a flat floored dip; a grazing one gives a shallow V, the same shape two stars make when they barely clip each other.", SEC3)

radii = np.array([1, 2, 4, 11])
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(np.log10(after), bins=40, color=".75", label="star noise (one point)")
for r, c in zip(radii, ["C0", "C1", "C2", "C3"]):
    ax.axvline(np.log10(84 * r**2 / np.median(S.radius) ** 2), color=c, label=f"{r} Earth radii")
ax.set_xlabel("log10 of depth or noise (ppm)"); ax.set_ylabel("stars"); ax.legend()
rep.fig(fig, "depth_vs_noise", f"A 2 Earth radii planet dips {84*4/np.median(S.radius)**2:.0f} ppm, against a typical single point noise of {np.median(after):.0f} ppm, so it can only be seen by stacking many transits.", SEC3)

P = np.exp(np.linspace(np.log(1), np.log(60), 200))
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.plot(P, P * duration_fraction(1 / P) * 24); ax.set_xlabel("orbit period (days)"); ax.set_ylabel("expected transit length (hours)")
rep.fig(fig, "durations", f"For a Sun like star a transit lasts {duration_fraction(1.0)*24:.1f} hours at a 1 day orbit and {60*duration_fraction(1/60)*24:.1f} hours at 60 days; the search tries half to one and a half times this.", SEC3)

f = frequencies(1460)
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.semilogy(1 / f[1:], np.diff(f)); ax.set_xlabel("period (days)"); ax.set_ylabel("step between trial frequencies (1/day)")
rep.fig(fig, "frequency_grid", f"Over four years the search tries {len(f):,} periods, packed tighter at long periods where a small error would smear the dip away.", SEC3)

quiet = sorted(ids, key=lambda i: after[ids.index(i)])[len(ids) // 10]
q = R[quiet]; row = S[S.kepid == quiet].iloc[0]
fake = dict(q); fake["flux"] = (1 + q["flux"]) * (1 + model(q["t"], 11.7, q["t"][0] + 3, 2.0, 0.2, row.mass, row.radius)) - 1
fd = prepare(fake); bt = bin_series(fd["t"], fd["y"], fd["w"])
fr, snr, depth, phase, width = periodogram(*bt)
fig, ax = plt.subplots(figsize=(11, 3.6))
ax.plot(1 / fr, snr, lw=.5); ax.axvline(11.7, color="C3", ls="--", alpha=.6); ax.set_xlabel("trial period (days)"); ax.set_ylabel("dip strength (SNR)"); ax.set_title(f"A planted 2 Earth radii planet on KIC {quiet}")
best = 1 / fr[np.argmax(snr)]
rep.fig(fig, "periodogram_demo", f"The tallest peak sits at {best:.4f} days against the planted 11.7 (dashed), with smaller echoes at half and double the period.", SEC3)
