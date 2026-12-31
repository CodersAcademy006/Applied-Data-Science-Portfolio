# %% [markdown]
# # 01 Audit and first look
# Before any grouping: how big is each pixel, how large are the errors, and what shapes do the numbers have.
# Hypotheses are written down first and judged by code.

# %%
import sys, json
sys.path[:0] = ["../src", "../../.."]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d
import moonlib as M
from reportkit import Report

R = Report("..")
S = "Audit"
d = M.load_lp()
sharp = M.Sharp()
band = d[d.lat.abs() < 45].reset_index(drop=True)
coarse_area = float(d.w.max() / d.w.min())

# %% [markdown]
# ## Hypotheses (written before testing)
# - H1: area weighted FeO has two humps (dark plains and bright highlands).
# - H2: more than half of the thorium richest 5% of the surface lies within one 45 degree radius circle.
# - H3: blurring the sharp iron map to 150 km raises the share of area with middle values (9 to 13 wt% FeO).
# - H4: the blurred sharp map agrees with the gamma ray map better than the unblurred one does.

# %%
json.dump({"H1": "FeO has two humps", "H2": "over half of top 5% Th area within one 45 degree circle",
           "H3": "blur raises the middle FeO share", "H4": "blurred sharp map agrees better with gamma ray FeO"},
          open("../reports/hypotheses.json", "w"), indent=1)
fig, ax = plt.subplots(figsize=(7, 3.4))
g = d.groupby("lat").size()
ax.step(g.index, g.values, where="mid", color="#440154"); ax.set_xlabel("latitude (degrees)"); ax.set_ylabel("pixels in the band")
R.fig(fig, "pixels_by_latitude", f"Pixel areas differ by up to {coarse_area:.2f} times between bands, so every average and share below is weighted by area.", S)

# %%
for col in ("feo", "tio2"):
    fig, ax = M.globe(M.raster(d, d["e_" + col]), "magma", f"1 sigma error of {M.NAMES[col]}", f"Stated error, {col.replace('feo', 'FeO').replace('tio2', 'TiO2')}", 0, float(np.quantile(d["e_" + col], .99)))
    weak = float(d.w[d[col] < 2 * d["e_" + col]].sum())
    R.result(f"area with {col} below twice its error", weak); R.result(f"median error {col}", float(d["e_" + col].median()))
    R.fig(fig, f"error_{col}", f"Typical error is {d['e_'+col].median():.2f} wt%, and {100*weak:.0f}% of the surface has a value below twice its own error.", S)

# %%
x = np.linspace(0, 25, 126)
h = gaussian_filter1d(np.histogram(d.feo, x, weights=d.w)[0], 1.5)
peaks = [i for i in range(1, len(h)-1) if h[i] > h[i-1] and h[i] >= h[i+1] and h[i] > .1*h.max()]
mid = (x[1:] + x[:-1]) / 2
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.fill_between(mid, 100*h, color="#31688e", alpha=.7); ax.plot(mid[peaks], 100*h[peaks], "k^"); ax.set_xlabel("FeO (wt%)"); ax.set_ylabel("% of surface per 0.2 wt%")
R.result("FeO humps", len(peaks))
R.fig(fig, "feo_histogram", f"Area weighted FeO shows {len(peaks)} hump(s), the tallest at {mid[h.argmax()]:.1f} wt%.", S)

# %%
fig, axs = plt.subplots(1, 2, figsize=(10, 4))
for ax, col in zip(axs, ("tio2", "th")):
    hb = ax.hexbin(d.feo, d[col], C=d.w*100, reduce_C_function=np.sum, gridsize=60, cmap="viridis", bins="log", mincnt=1e-9)
    ax.set_xlabel("FeO (wt%)"); ax.set_ylabel(M.NAMES[col]); ax.grid(False)
fig.colorbar(hb, ax=axs, label="% of surface (log scale)")
rt, rh = M.wcorr(d.feo, d.tio2, d.w), M.wcorr(d.feo, d.th, d.w)
R.fig(fig, "element_pairs", f"FeO correlates {rt:.2f} with TiO2 and {rh:.2f} with Th, so thorium carries information iron does not.", S)

# %%
top = d.th >= np.quantile(np.repeat(d.th, np.round(d.w*1e6).astype(int)), .95)
V = M.xyz(d.lat.values, d.lon.values)
inside = (V[top.values] @ V.T >= np.cos(np.radians(45))).T   # rows: candidate centres
share = inside[:, :][:, :] @ d.w[top].values / d.w[top].sum()
c = int(share.argmax())
R.result("top Th share in best circle", float(share[c])); R.result("Th circle lat", float(d.lat[c])); R.result("Th circle lon", float(d.lon[c]))
fig, ax = M.globe(M.raster(d, np.where(top, d.th, np.nan)), "cividis", "Th (ppm)", "The thorium richest 5% of the surface")
R.fig(fig, "th_hotspot", f"{100*share[c]:.0f}% of the thorium richest ground lies within 45 degrees of {d.lat[c]:.0f}°, {d.lon[c]:.0f}°E.", S)

# %%
lat, lon, kg = M.load_kaguya()
fig, ax = M.globe(kg, "viridis", "FeO (wt%)", "Kaguya FeO from reflected light, 50S to 50N", 0, 22, lat=(-50, 50))
miss = float(np.isnan(kg).mean())
R.fig(fig, "kaguya_feo", f"The sharp map resolves individual dark plains; {100*miss:.1f}% of its cells are empty or out of range.", S)

# %%
raw = sharp.blur(band.lat.values, band.lon.values, 0)
blr = sharp.blur(band.lat.values, band.lon.values, 150)
mshare = lambda v: M.wmean(((v >= 9) & (v < 13)).astype(float), band.w)
rr, rb = M.wcorr(raw, band.feo.values, band.w.values), M.wcorr(blr, band.feo.values, band.w.values)
verdict = {"H1": len(peaks) == 2, "H2": bool(share[c] > .5), "H3": bool(mshare(blr) > mshare(raw)), "H4": bool(rb > rr)}
for k, v in verdict.items():
    R.result("verdict " + k, "held" if v else "failed")
fig, ax = plt.subplots(figsize=(8, 3)); ax.axis("off")
rows = [["H1 two FeO humps", f"{len(peaks)} hump(s)"], ["H2 thorium in one circle", f"{100*share[c]:.0f}% of top ground"],
        ["H3 blur adds middle values", f"{100*mshare(raw):.1f}% to {100*mshare(blr):.1f}%"], ["H4 blur improves agreement", f"r {rr:.3f} to {rb:.3f}"]]
t = ax.table(cellText=[r + [("held" if v else "failed")] for r, v in zip(rows, verdict.values())], colLabels=["hypothesis", "measured", "verdict"], loc="center", cellLoc="left")
t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1, 1.5)
R.fig(fig, "hypothesis_verdicts", f"{sum(verdict.values())} of 4 hypotheses held.", S)
