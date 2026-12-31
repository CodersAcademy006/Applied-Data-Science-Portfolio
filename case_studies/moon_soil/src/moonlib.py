"""Loading, sphere geometry, footprint blur, unmixing and map drawing for the Moon study."""
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import nnls
from scipy.spatial import cKDTree

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
R_KM = 1737.4
COLS = ["feo", "tio2", "th"]
NAMES = {"feo": "FeO (wt%)", "tio2": "TiO2 (wt%)", "th": "Th (ppm)"}


def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def dist_km(lat1, lon1, lat2, lon2):
    return R_KM * np.arccos(np.clip((xyz(lat1, lon1) * xyz(lat2, lon2)).sum(-1), -1, 1))


def load_lp(path=None):
    """Lunar Prospector gamma ray pixels: FeO and TiO2 in weight percent, Th in ppm, with 1 sigma errors."""
    t = np.loadtxt(path or RAW / "lpgrs_high1_elem_abundance_2deg.tab")
    d = pd.DataFrame(t[:, 1:5], columns=["lat0", "lat1", "lon0", "lon1"])
    d["lat"], d["lon"] = (d.lat0 + d.lat1) / 2, (d.lon0 + d.lon1) / 2
    area = np.radians(d.lon1 - d.lon0) * (np.sin(np.radians(d.lat1)) - np.sin(np.radians(d.lat0)))
    d["w"] = area / area.sum()                      # share of the whole sphere
    d["tio2"], d["feo"], d["th"] = 100 * t[:, 11], 100 * t[:, 12], t[:, 14]
    pairs = [(i, j) for i in range(9) for j in range(i, 9)]    # order of the error matrix columns
    for name, k, scale in (("tio2", 4, 100), ("feo", 5, 100), ("th", 7, 1)):
        d["e_" + name] = scale * np.sqrt(np.clip(t[:, 16 + pairs.index((k, k))], 0, None))
    return d


def raster(d, values, step=.5):
    """Paint pixel values onto a regular latitude/longitude grid (south to north, -180 to 180)."""
    g = np.full((int(180 / step), int(360 / step)), np.nan)
    for r, v in zip(d[["lat0", "lat1", "lon0", "lon1"]].values, np.asarray(values, float)):
        i0, i1 = int(round((r[0] + 90) / step)), int(round((r[1] + 90) / step))
        j0, j1 = int(round((r[2] + 180) / step)), int(round((r[3] + 180) / step))
        g[i0:i1, j0:j1] = v
    return g


def load_topo():
    """LOLA heights in km on a quarter degree grid, south to north, -180 to 180."""
    a = np.fromfile(RAW / "ldem_4.img", "<i2").reshape(720, 1440) * .5 / 1000
    return np.roll(a[::-1], 720, axis=1)


def load_kaguya():
    """Kaguya multiband imager FeO (wt%), 50S to 50N, returned south to north. Values above 30 are dropped."""
    a = np.array(Image.open(RAW / "Lunar_Kaguya_MIMap_MineralDeconv_FeOWeightPercent_50N50S.tif"), float)[::-1]
    a[(a <= 0) | (a > 30)] = np.nan
    lat = -50 + .25 * (np.arange(400) + .5)
    lon = -180 + .25 * (np.arange(1440) + .5)
    return lat, lon, a


class Sharp:
    """The sharp map as area weighted points, ready to be blurred to any footprint."""

    def __init__(self):
        lat, lon, a = load_kaguya()
        LA, LO = np.meshgrid(lat, lon, indexing="ij")
        w = np.cos(np.radians(LA))
        ok = np.isfinite(a)
        # 2 x 2 block average, area weighted, to half a degree
        s = lambda x: x.reshape(200, 2, 720, 2).sum((1, 3))
        ws = s(np.where(ok, w, 0))
        with np.errstate(invalid="ignore"):
            self.v = s(np.where(ok, a * w, 0)) / ws
        self.lat, self.lon = lat.reshape(200, 2).mean(1), lon.reshape(720, 2).mean(1)
        LA, LO = np.meshgrid(self.lat, self.lon, indexing="ij")
        m = ws > 0
        self.pv, self.pw = self.v[m], ws[m]
        self.pos = xyz(LA[m], LO[m])
        self.tree = cKDTree(self.pos)

    def blur(self, lat, lon, fwhm_km):
        """Gaussian, area weighted average around each target point. fwhm 0 gives the nearest half degree cell."""
        q = xyz(lat, lon)
        if fwhm_km == 0:
            return self.pv[self.tree.query(q)[1]]
        sig = fwhm_km / 2.3548 / R_KM
        out = np.empty(len(q))
        for i, idx in enumerate(self.tree.query_ball_point(q, 2.5 * sig)):
            idx = np.asarray(idx)
            k = self.pw[idx] * np.exp(-((self.pos[idx] - q[i]) ** 2).sum(1) / (2 * sig ** 2))
            out[i] = (k * self.pv[idx]).sum() / k.sum()
        return out


def wmean(x, w):
    return float(np.sum(x * w) / np.sum(w))


def wcorr(a, b, w):
    a, b = a - wmean(a, w), b - wmean(b, w)
    return float(np.sum(w * a * b) / np.sqrt(np.sum(w * a * a) * np.sum(w * b * b)))


def volume(P):
    return abs(np.linalg.det(P[1:] - P[0]))


def extremes(Z, n=4, seed=0):
    """Blind end members: the n points that span the largest simplex (swap search from random starts)."""
    rng = np.random.default_rng(seed)
    best, bv = None, -1
    for _ in range(4):
        idx = list(rng.choice(len(Z), n, replace=False))
        for _ in range(4):
            for k in range(n):
                others = np.delete(Z[idx], k, 0)
                base = others[1:] - others[0]
                normal = np.linalg.svd(base)[2][-1]          # direction away from the opposite face
                idx[k] = int(np.argmax(np.abs((Z - others[0]) @ normal)))
        v = volume(Z[idx])
        if v > bv:
            best, bv = idx, v
    return Z[best]


def unmix(Z, E):
    """Non-negative fractions that sum to one (sum enforced by a heavy extra equation)."""
    A = np.vstack([E.T, 50 * np.ones(len(E))])
    F = np.array([nnls(A, np.r_[z, 50])[0] for z in Z])
    return F / F.sum(1, keepdims=True)


def mollweide(ax, grid, cmap="viridis", vmin=None, vmax=None, label="", title="", lat=(-90, 90), cbar=True):
    """grid runs south to north and -180 to 180. Longitude 0 (the middle of the near side) is in the centre."""
    ny, nx = grid.shape
    x = np.radians(np.linspace(-180, 180, nx + 1))
    y = np.radians(np.linspace(*lat, ny + 1))
    im = ax.pcolormesh(x, y, np.ma.masked_invalid(grid), cmap=cmap, vmin=vmin, vmax=vmax, shading="flat", rasterized=True)
    ax.set_xticks(np.radians([-90, 0, 90]), ["90°W", "0°", "90°E"])
    ax.set_yticks(np.radians([-60, -30, 0, 30, 60]), ["60°S", "30°S", "0°", "30°N", "60°N"])
    ax.tick_params(labelsize=7)
    ax.grid(True, alpha=.3)
    ax.set_title(title, pad=10)
    if cbar:
        ax.figure.colorbar(im, ax=ax, orientation="horizontal", shrink=.6, pad=.07, label=label)
    return im


def globe(grid, cmap, label, title, vmin=None, vmax=None, lat=(-90, 90)):
    fig = plt.figure(figsize=(9, 5.4))
    ax = fig.add_subplot(111, projection="mollweide")
    mollweide(ax, grid, cmap, vmin, vmax, label, title, lat)
    return fig, ax
