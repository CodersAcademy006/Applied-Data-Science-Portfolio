# %% [markdown]
# # 00 What we have
# Three public grids, no account needed.
#
# - **Lunar Prospector gamma ray spectrometer** (NASA PDS): the Moon's surface gives off gamma rays whose energies
#   name the elements in the top few tens of centimetres. We use iron (as FeO), titanium (as TiO2) and thorium.
#   Each value comes with an error. The instrument sees a blurred circle roughly 150 km wide.
# - **Kaguya multiband imager FeO** (USGS): iron worked out from reflected light, far sharper, 50S to 50N only.
# - **LOLA topography** (NASA PDS): heights.
#
# Units: weight percent (wt%) is grams per 100 g of soil. ppm is grams per million grams.

# %%
import sys, json
sys.path[:0] = ["../src", "../../.."]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
import moonlib as M
from reportkit import Report

R = Report("..")
S = "What we have"
d = M.load_lp()
print(json.dumps(json.load(open("../reports/data_manifest.json")), indent=1))
display(d.head())
R.result("gamma ray pixels", len(d))

# %%
for col, cm in (("feo", "viridis"), ("tio2", "magma"), ("th", "cividis")):
    hi = float(np.quantile(d[col], .995))
    fig, ax = M.globe(M.raster(d, d[col]), cm, M.NAMES[col], f"Lunar Prospector {col.replace('feo', 'FeO').replace('tio2', 'TiO2').replace('th', 'Th')}", 0, hi)
    near = M.wmean(d[col][d.lon.abs() < 90], d.w[d.lon.abs() < 90]); far = M.wmean(d[col][d.lon.abs() >= 90], d.w[d.lon.abs() >= 90])
    R.result(f"near side mean {col}", near); R.result(f"far side mean {col}", far)
    R.fig(fig, f"map_{col}", f"Area weighted {M.NAMES[col]} averages {near:.2f} on the near side and {far:.2f} on the far side.", S)

# %%
topo = M.load_topo()
fig, ax = M.globe(topo, "viridis", "height above the 1737.4 km sphere (km)", "LOLA topography")
i, j = np.unravel_index(topo.argmin(), topo.shape)
R.fig(fig, "map_topography", f"Heights run from {topo.min():.1f} to {topo.max():.1f} km; the lowest point is at {-90+.25*(i+.5):.0f}°, {-180+.25*(j+.5):.0f}°E.", S)
