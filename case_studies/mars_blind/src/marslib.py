"""Shared code for the mars_blind study: loading layers, area weights, spherical harmonics, maps and detectors.

One grid everywhere: latitude south to north, longitude 0 to 360 east, 0.5 degree cells (360 x 720),
values at cell centres. This file holds no place names and no published results.
"""
import json
from functools import lru_cache
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

STUDY = Path(__file__).resolve().parents[1]
RAW = STUDY / "data" / "raw"
CACHE = STUDY / "data" / "cache"
R_KM = 3389.5            # mean radius used for distances and areas
AREA_KM2 = 4 * np.pi * R_KM**2
NY, NX = 360, 720
SEED = 42


def centres(ny, nx):
    """Cell-centre latitudes (south to north) and east longitudes of a global grid."""
    return -90 + (np.arange(ny) + .5) * 180 / ny, (np.arange(nx) + .5) * 360 / nx


LAT, LON = centres(NY, NX)


def cell_area_weights(ny=NY, nx=NX):
    """Fraction of the sphere covered by each cell: exact band area, so the sum is 1."""
    edges = np.sin(np.radians(np.linspace(-90, 90, ny + 1)))
    return np.repeat((np.diff(edges) / 2 / nx)[:, None], nx, axis=1)


def wmean(x, w):
    m = np.isfinite(x)
    return float((x[m] * w[m]).sum() / w[m].sum())


def wstd(x, w):
    return float(np.sqrt(wmean((x - wmean(x, w))**2, w)))


def wquantile(x, w, q):
    x, w = np.ravel(x), np.ravel(w)
    m = np.isfinite(x)
    o = np.argsort(x[m])
    c = np.cumsum(w[m][o])
    return np.interp(np.asarray(q) * c[-1], c, x[m][o])


def wcorr(a, b, w):
    m = np.isfinite(a) & np.isfinite(b)
    a, b, w = a[m], b[m], w[m]
    a = a - (a * w).sum() / w.sum()
    b = b - (b * w).sum() / w.sum()
    return float((w * a * b).sum() / np.sqrt((w * a * a).sum() * (w * b * b).sum()))


def block_mean(a, f, mask_value=None):
    """Average f x f blocks. With mask_value, blocks with no valid pixel become NaN."""
    ny, nx = a.shape[0] // f, a.shape[1] // f
    b = a.reshape(ny, f, nx, f)
    if mask_value is None:
        return b.mean((1, 3))
    ok = b != mask_value
    n = ok.sum((1, 3))
    return np.where(n > 0, np.where(ok, b, 0).sum((1, 3)) / np.maximum(n, 1), np.nan)


# ---------------------------------------------------------------- raw readers
def read_topo16():
    """MOLA MEGDR 16 pixels per degree, metres above the areoid. Returned south to north, 0..360 E."""
    return np.fromfile(RAW / "megt90n000eb.img", ">i2").reshape(2880, 5760)[::-1].astype(np.float32)


def read_albedo8():
    """TES Lambert albedo, 8 pixels per degree. File runs north to south and -180..180."""
    a = np.fromfile(RAW / "global_albedo_8ppd.img", "<f4").reshape(1440, 2880)[::-1]
    return np.roll(a, 1440, axis=1)


def read_ti20():
    """TES night thermal inertia (Putzig), 20 pixels per degree, exactly as stored (row and column order untested)."""
    raw = np.fromfile(RAW / "ti_nmap2003.bin", "<i2")
    a = raw[3600:].reshape(3600, 7200)
    if a.max() > 2000 or a.min() < 0:   # other byte order
        a = a.byteswap()
    return a


TI_ORIENTATIONS = {
    "as stored": lambda a: a,
    "rows flipped": lambda a: a[::-1],
    "columns flipped": lambda a: a[:, ::-1],
    "rows and columns flipped": lambda a: a[::-1, ::-1],
}


def read_mag1():
    """MGS magnetometer filtered radial field, nT per degree of latitude, 1 degree bins."""
    return np.fromfile(RAW / "am8e8_dbr_360x180.bin", ">f4").reshape(180, 360)


def read_craters():
    """The service gives longitude from -180 to 180; here it is turned into 0 to 360 like every other layer."""
    c = pd.read_csv(RAW / "robbins_craters.csv")
    c["lon_e"] = c.lon_e % 360
    return c


# ---------------------------------------------------------------- spherical harmonics
def legendre(lmax, x):
    """Fully normalised (geodesy, 4 pi) associated Legendre functions, P[l, m, i] at x = sin(latitude)."""
    x = np.asarray(x, float)
    u = np.sqrt(1 - x * x)
    P = np.zeros((lmax + 1, lmax + 1, x.size))
    P[0, 0] = 1
    for m in range(1, lmax + 1):
        P[m, m] = u * P[m - 1, m - 1] * np.sqrt((2 * m + 1) / (2 * m) * (2 if m == 1 else 1))
    for m in range(lmax + 1):
        if m + 1 <= lmax:
            P[m + 1, m] = x * np.sqrt(2 * m + 3) * P[m, m]
        for l in range(m + 2, lmax + 1):
            a = np.sqrt((2 * l - 1) * (2 * l + 1) / ((l - m) * (l + m)))
            b = np.sqrt((2 * l + 1) * (l + m - 1) * (l - m - 1) / ((2 * l - 3) * (l + m) * (l - m)))
            P[l, m] = a * x * P[l - 1, m] - b * P[l - 2, m]
    return P


class SH:
    """Analysis and synthesis on one global grid. coeffs[0] holds C[l, m], coeffs[1] holds S[l, m]."""

    def __init__(self, lmax, ny, nx):
        self.lmax, self.ny, self.nx = lmax, ny, nx
        lat, lon = centres(ny, nx)
        self.P = legendre(lmax, np.sin(np.radians(lat)))
        m = np.arange(lmax + 1)
        self.cos = np.cos(np.outer(m, np.radians(lon)))
        self.sin = np.sin(np.outer(m, np.radians(lon)))
        edges = np.sin(np.radians(np.linspace(-90, 90, ny + 1)))
        self.dmu = np.diff(edges)

    def analyse(self, f):
        fc = f @ self.cos.T * (2 * np.pi / self.nx)     # (ny, m)
        fs = f @ self.sin.T * (2 * np.pi / self.nx)
        out = np.zeros((2, self.lmax + 1, self.lmax + 1))
        out[0] = np.einsum("lmi,im,i->lm", self.P, fc, self.dmu, optimize=True)
        out[1] = np.einsum("lmi,im,i->lm", self.P, fs, self.dmu, optimize=True)
        return out / (4 * np.pi)

    def synth(self, c):
        a = np.einsum("lmi,lm->im", self.P, c[0, :self.lmax + 1, :self.lmax + 1], optimize=True)
        b = np.einsum("lmi,lm->im", self.P, c[1, :self.lmax + 1, :self.lmax + 1], optimize=True)
        return a @ self.cos + b @ self.sin


def degree_power(c):
    return (c**2).sum(axis=(0, 2))


def random_planet(power, rng):
    """Gaussian random coefficients with the given power in every degree: same roughness spectrum, random places."""
    L = len(power) - 1
    c = rng.standard_normal((2, L + 1, L + 1))
    c[:, np.triu_indices(L + 1, 1)[0], np.triu_indices(L + 1, 1)[1]] = 0
    c[1, :, 0] = 0
    p = degree_power(c)
    return c * np.sqrt(power / np.where(p > 0, p, 1))[None, :, None]


def read_gravity(lmax=90):
    """GMM-3 normalised coefficients, reference radius and GM from the first line of the PDS table."""
    with open(RAW / "gmm3_120_sha.tab") as f:
        head = f.readline().split(",")
        c = np.zeros((2, lmax + 1, lmax + 1))
        for line in f:
            p = line.split(",")
            l, m = int(p[0]), int(p[1])
            if l <= lmax:
                c[0, l, m], c[1, l, m] = float(p[2]), float(p[3])
    return c, float(head[0]) * 1e3, float(head[1]) * 1e9


def gravity_anomalies(topo, lmax=90, rho=2900.0):
    """Free-air and Bouguer anomaly in mGal on the working grid (flattening term C20 removed).

    The Bouguer value subtracts the pull of the topography treated as a thin sheet of rock of density rho.
    """
    sh = SH(lmax, NY, NX)
    c, a, gm = read_gravity(lmax)
    l = np.arange(lmax + 1)[None, :, None].astype(float)
    fa = c * gm / a**2 * np.clip(l - 1, 0, None) * 1e5
    fa[:, :2] = 0
    fa[0, 2, 0] = 0
    h = sh.analyse(topo)
    terr = h * (4 * np.pi * 6.674e-11 * rho * (l - 1) / (2 * l + 1)) * 1e5
    terr[:, :2] = 0
    terr[0, 2, 0] = 0
    return sh.synth(fa), sh.synth(fa - terr)


@lru_cache(maxsize=1)
def layers():
    """All layers on the 0.5 degree grid, built once and cached in data/cache."""
    f = CACHE / "layers.npz"
    if not f.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        t16 = read_topo16()
        topo = block_mean(t16, 8)
        rough = np.sqrt(np.maximum(block_mean(t16**2, 8) - topo**2, 0))
        del t16
        alb = block_mean(read_albedo8().astype(float), 4)
        ti_raw = read_ti20()
        # pick the storage order that agrees best with the albedo pattern (the audit notebook shows all four)
        score = {k: abs(wcorr(block_mean(fn(ti_raw).astype(np.float32), 10, 0), alb, cell_area_weights()))
                 for k, fn in TI_ORIENTATIONS.items()}
        best = max(score, key=score.get)
        ti = block_mean(TI_ORIENTATIONS[best](ti_raw).astype(np.float32), 10, 0)
        mag = np.repeat(np.repeat(read_mag1().astype(float), 2, 0), 2, 1)
        fa, ba = gravity_anomalies(topo.astype(float))
        np.savez_compressed(f, topo=topo, rough=rough, albedo=alb, ti=ti, mag=mag, freeair=fa, bouguer=ba,
                            ti_orientation=np.array(best), ti_scores=np.array(json.dumps(score)))
    z = np.load(f)
    return {k: z[k] for k in z.files}


# ---------------------------------------------------------------- geometry
def xyz(lat, lon):
    la, lo = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], -1)


def latlon(v):
    v = v / np.linalg.norm(v, axis=-1, keepdims=True)
    return np.degrees(np.arcsin(np.clip(v[..., 2], -1, 1))), np.degrees(np.arctan2(v[..., 1], v[..., 0])) % 360


def dist_km(lat1, lon1, lat2, lon2):
    d = np.clip((xyz(lat1, lon1) * xyz(lat2, lon2)).sum(-1), -1, 1)
    return R_KM * np.arccos(d)


def chord(radius_km):
    return 2 * np.sin(radius_km / R_KM / 2)


def cap_area_km2(radius_km):
    return 2 * np.pi * R_KM**2 * (1 - np.cos(radius_km / R_KM))


def fibonacci(n):
    """n points spread evenly by area over the sphere."""
    i = np.arange(n) + .5
    lat = np.degrees(np.arcsin(1 - 2 * i / n))
    lon = (i * 180 * (3 - 5**.5)) % 360
    return lat, lon


def sample(grid, lat, lon):
    """Nearest-cell lookup on any global grid stored south to north, 0..360 E."""
    ny, nx = grid.shape
    j = np.clip(((np.asarray(lat) + 90) / 180 * ny).astype(int), 0, ny - 1)
    i = ((np.asarray(lon) % 360) / 360 * nx).astype(int) % nx
    return grid[j, i]


class CraterField:
    """Craters per million square km inside a moving spherical cap, so no map projection gets involved."""

    def __init__(self, craters, dmin):
        c = craters[craters.diamkm >= dmin]
        self.n = len(c)
        self.tree = cKDTree(xyz(c.lat.values, c.lon_e.values))

    def density(self, lat, lon, radius_km):
        n = self.tree.query_ball_point(xyz(lat, lon), chord(radius_km), return_length=True)
        return n / cap_area_km2(radius_km) * 1e6


# ---------------------------------------------------------------- detectors
def cap_kernel_factors(lmax, inner_deg, outer_deg):
    """Funk-Hecke factors of 'average over a ring between two angles' for each degree l."""
    t = np.linspace(np.cos(np.radians(outer_deg)), np.cos(np.radians(inner_deg)), 4001)
    Pl = np.zeros((lmax + 1, t.size))
    Pl[0] = 1
    Pl[1] = t
    for l in range(2, lmax + 1):
        Pl[l] = ((2 * l - 1) * t * Pl[l - 1] - (l - 1) * Pl[l - 2]) / l
    return np.trapezoid(Pl, t, axis=1) / (t[-1] - t[0])


def ring_minus_disc(coeffs, sh, radius_km):
    """Mean elevation of the ring (1 to 1.4 radii) minus mean of the inner disc (0.7 radius), at every grid point.

    Positive over a bowl with a raised surround. Done as a filter on the harmonic coefficients.
    """
    r = np.degrees(radius_km / R_KM)
    k = cap_kernel_factors(sh.lmax, r, min(1.4 * r, 179)) - cap_kernel_factors(sh.lmax, 0, .7 * r)
    return sh.synth(coeffs[:, :sh.lmax + 1, :sh.lmax + 1] * k[None, :, None])


BASIN_RADII = (300, 450, 600, 800, 1000, 1300, 1600)


def detect(score_maps, sh, radii, threshold, spacing=1.0, max_n=40):
    """Non-overlapping peaks of a stack of score maps (one per radius), strongest first."""
    lat, lon = centres(sh.ny, sh.nx)
    stack = np.stack(score_maps)
    best_r = stack.argmax(0)
    best = stack.max(0)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    flat = np.argsort(best.ravel())[::-1]
    flat = flat[best.ravel()[flat] > threshold]
    out = []
    V = xyz(LA.ravel(), LO.ravel())
    alive = np.ones(best.size, bool)
    for k in flat:
        if not alive[k]:
            continue
        r = radii[best_r.ravel()[k]]
        out.append({"lat": float(LA.ravel()[k]), "lon": float(LO.ravel()[k]), "radius_km": float(r),
                    "score": float(best.ravel()[k])})
        d = R_KM * np.arccos(np.clip(V @ V[k], -1, 1))
        rr = np.array(radii)[best_r.ravel()]
        alive &= d > spacing * np.maximum(r, rr)
        if len(out) >= max_n:
            break
    return out


def ring_profile(grid, lat, lon, radius_km, nsec=12):
    """Mean of the grid inside the inner disc and in nsec azimuth sectors of the surrounding ring."""
    d_lat, d_lon = centres(*grid.shape)
    LA, LO = np.meshgrid(d_lat, d_lon, indexing="ij")
    d = dist_km(lat, lon, LA, LO)
    w = cell_area_weights(*grid.shape)
    disc = d <= .7 * radius_km
    ring = (d > radius_km) & (d <= 1.4 * radius_km)
    p1, p2 = np.radians(lat), np.radians(LA[ring])
    dl = np.radians(LO[ring] - lon)
    az = np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))
    sec = ((az + np.pi) / (2 * np.pi) * nsec).astype(int) % nsec
    num = np.bincount(sec, grid[ring] * w[ring], nsec)
    den = np.bincount(sec, w[ring], nsec)
    return float((grid[disc] * w[disc]).sum() / w[disc].sum()), num / np.maximum(den, 1e-30)


def scan_basins(coeffs, sh, sign=1.0):
    return [sign * ring_minus_disc(coeffs, sh, r) for r in BASIN_RADII]


def calibrate_basins(fake_coeffs, sh, sign=1.0):
    """Spread of the filter at each radius, and the best score each fake planet reaches."""
    fk = [scan_basins(f, sh, sign) for f in fake_coeffs]
    sd = np.array([np.std([f[i] for f in fk]) for i in range(len(BASIN_RADII))])
    return sd, np.array([max((f[i] / sd[i]).max() for i in range(len(sd))) for f in fk])


def find_basins(coeffs, sh, sector_grid, sd, thr50, thr95, sign=1.0):
    """The whole detector: scan, peaks above the halfway mark, then at least 10 of 12 ring sectors above the floor."""
    maps = [m_ / sd[i] for i, m_ in enumerate(scan_basins(coeffs, sh, sign))]
    found = detect(maps, sh, BASIN_RADII, thr50)
    for c in found:
        floor, sec = ring_profile(sector_grid, c["lat"], c["lon"], c["radius_km"])
        c["sectors"] = int((sign * (sec - floor) > 0).sum())
        c["depth"] = float(sign * (sec.mean() - floor))
        c["tier"] = "strong" if c["score"] > thr95 else "tentative"
    return [c for c in found if c["sectors"] >= 10], maps


def dome_candidates(grid, tree, V, radius_km=300, min_relief=2000.0, spacing_km=500):
    """Isolated, roughly round mountains: a summit that stands above its surroundings in nearly every direction.

    grid is elevation on a global grid; tree and V are the KD-tree and unit vectors of its cells.
    """
    z = grid.ravel()
    lat, lon = latlon(V)
    order = np.argsort(z)[::-1]
    alive = np.ones(z.size, bool)
    out = []
    near = chord(spacing_km)
    for k in order:
        if not alive[k]:
            continue
        alive[tree.query_ball_point(V[k], near)] = False
        inner = np.array(tree.query_ball_point(V[k], chord(radius_km)))
        d = R_KM * np.arccos(np.clip(V[inner] @ V[k], -1, 1))
        ring = inner[d > .75 * radius_km]
        p1, p2 = np.radians(lat[k]), np.radians(lat[ring])
        dl = np.radians(lon[ring] - lon[k])
        az = np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))
        sec = ((az + np.pi) / (2 * np.pi) * 8).astype(int) % 8
        cnt = np.bincount(sec, minlength=8)
        if (cnt == 0).any():
            continue
        drop = z[k] - np.bincount(sec, z[ring], 8) / cnt
        relief = float(np.median(drop))
        if relief >= min_relief and drop.min() >= .3 * relief:
            out.append({"lat": float(lat[k]), "lon": float(lon[k]), "height_m": float(z[k]),
                        "relief_m": relief, "weakest_side_m": float(drop.min())})
    return sorted(out, key=lambda r: -r["relief_m"])


# ---------------------------------------------------------------- maps
STROKE = [pe.withStroke(linewidth=2.5, foreground="white")]


def mollweide(ax, grid, cmap="viridis", vmin=None, vmax=None, label="", norm=None, cbar=True, title=""):
    """Equal-area global map. Centre longitude 180 E; labels are east longitude."""
    ny, nx = grid.shape
    lat_e = np.radians(np.linspace(-90, 90, ny + 1))
    lon_e = np.radians(np.linspace(-180, 180, nx + 1))
    im = ax.pcolormesh(lon_e, lat_e, grid, cmap=cmap, vmin=vmin, vmax=vmax, norm=norm, rasterized=True)
    ax.grid(True, color="k", alpha=.25, lw=.5)
    xt = [-120, -60, 0, 60, 120]
    ax.set_xticks(np.radians(xt))
    ax.set_xticklabels([f"{(x + 180) % 360}°E" for x in xt], fontsize=7, path_effects=STROKE)
    yt = [-60, -30, 0, 30, 60]
    ax.set_yticks(np.radians(yt))
    ax.set_yticklabels([f"{abs(y)}°{'N' if y > 0 else 'S' if y < 0 else ''}" for y in yt], fontsize=7)
    if title:
        ax.set_title(title, pad=8, fontsize=10)
    if cbar:
        cb = ax.figure.colorbar(im, ax=ax, orientation="horizontal", fraction=.05, pad=.05, shrink=.75)
        cb.set_label(label, fontsize=8)
        cb.ax.tick_params(labelsize=7)
    return im


def tidy_ticks(ax):
    """The same few latitude labels on every Mollweide axis, so they never pile up."""
    yt = [-60, -30, 0, 30, 60]
    ax.set_yticks(np.radians(yt))
    ax.set_yticklabels([f"{abs(y)}°{'N' if y > 0 else 'S' if y < 0 else ''}" for y in yt], fontsize=7)


def mx(lon):
    """East longitude to the x coordinate (radians) of the maps above."""
    return np.radians(np.asarray(lon) % 360 - 180)


def globe_map(grid, cmap="viridis", label="", title="", vmin=None, vmax=None, size=(9, 4.8)):
    fig = plt.figure(figsize=size)
    ax = fig.add_subplot(111, projection="mollweide")
    mollweide(ax, grid, cmap, vmin, vmax, label, title=title)
    return fig, ax


def circle(ax, lat, lon, radius_km, **kw):
    """Small circle on the sphere drawn on a mollweide axis (split where it wraps)."""
    c = xyz(lat, lon)
    e1 = np.cross([0, 0, 1], c)
    e1 = e1 / (np.linalg.norm(e1) + 1e-12)
    e2 = np.cross(c, e1)
    t = np.linspace(0, 2 * np.pi, 361)
    a = radius_km / R_KM
    la, lo = latlon(np.cos(a) * c + np.sin(a) * (np.outer(np.cos(t), e1) + np.outer(np.sin(t), e2)))
    x, y = mx(lo), np.radians(la)
    cut = np.where(np.abs(np.diff(x)) > np.pi)[0] + 1
    for xs, ys in zip(np.split(x, cut), np.split(y, cut)):
        ax.plot(xs, ys, **kw)


def ortho_image(grid, lat0, lon0, n=600, shade=None):
    """Orthographic view (the planet as seen from far away) by looking up each pixel's latitude and longitude."""
    u = np.linspace(-1, 1, n)
    X, Y = np.meshgrid(u, u)
    rho2 = X**2 + Y**2
    Z = np.sqrt(np.clip(1 - rho2, 0, None))
    la0 = np.radians(lat0)
    lat = np.degrees(np.arcsin(np.clip(Z * np.sin(la0) + Y * np.cos(la0), -1, 1)))
    lon = (lon0 + np.degrees(np.arctan2(X, Z * np.cos(la0) - Y * np.sin(la0)))) % 360
    img = np.where(rho2 <= 1, sample(grid, lat, lon), np.nan)
    s = np.where(rho2 <= 1, sample(shade, lat, lon), np.nan) if shade is not None else None
    return img, s


def hillshade(topo, zfac=12.0):
    """Light from the north-west on the 0.5 degree grid, 0 (dark) to 1 (lit)."""
    cell = np.radians(.5) * R_KM * 1e3
    gy = np.gradient(topo, cell, axis=0)
    gx = np.gradient(topo, axis=1) / (cell * np.clip(np.cos(np.radians(LAT)), .2, None)[:, None])
    s = (1 + zfac * (gx - gy) * .7071) / np.sqrt(1 + zfac**2 * (gx**2 + gy**2))
    return np.clip(s, 0, 1)


def shaded_globe(ax, grid, shade, lat0, lon0, cmap, vmin, vmax):
    img, s = ortho_image(grid, lat0, lon0, shade=shade)
    rgb = plt.get_cmap(cmap)(plt.Normalize(vmin, vmax)(img))
    rgb[..., :3] *= (.45 + .75 * np.nan_to_num(s))[..., None]
    rgb = np.clip(rgb, 0, 1)
    rgb[np.isnan(img)] = 1
    ax.imshow(rgb, origin="lower", extent=(-1, 1, -1, 1), interpolation="bilinear")
    ax.set_axis_off()
    ax.set_title(f"view centred {abs(lat0)}°{'N' if lat0 >= 0 else 'S'}, {lon0}°E", fontsize=9)
    return plt.cm.ScalarMappable(plt.Normalize(vmin, vmax), cmap)


# ---------------------------------------------------------------- equal-area sample table
FEATURES = ["topo", "logrough", "albedo", "logti", "freeair", "bouguer", "logmag"]


def samples(n=40000, density_radius_km=300):
    """Every layer read at n points spread evenly by area, plus crater density around each point.

    Because each point stands for the same area, plain averages over rows are already area weighted.
    """
    L = layers()
    lat, lon = fibonacci(n)
    d = pd.DataFrame({"lat": lat, "lon": lon})
    for k in ["topo", "rough", "albedo", "ti", "mag", "freeair", "bouguer"]:
        d[k] = sample(L[k], lat, lon)
    d["logrough"] = np.log10(d.rough + 1)
    d["logti"] = np.log10(d.ti)
    d["logmag"] = np.log10(d.mag.abs() + .3)
    c = read_craters()
    for dmin in (5, 16):
        d[f"n{dmin}"] = CraterField(c, dmin).density(lat, lon, density_radius_km)
    return d


def clear_of(train, test, radius_km=300):
    """Training rows whose crater-counting circle does not overlap the circle of any test row."""
    d, _ = cKDTree(xyz(test.lat.values, test.lon.values)).query(xyz(train.lat.values, train.lon.values))
    return train[d >= chord(2 * radius_km)]


def rotation_test(field_grid, lat, lon, other, n=500, seed=SEED):
    """Correlation between a field and point values, against the same after random rotations of the field."""
    from scipy.spatial.transform import Rotation
    V = xyz(lat, lon)
    w = np.ones(len(lat))
    real = wcorr(sample(field_grid, lat, lon).astype(float), other, w)
    null = np.array([wcorr(sample(field_grid, *latlon(V @ Rm)).astype(float), other, w)
                     for Rm in Rotation.random(n, random_state=seed).as_matrix()])
    p = (1 + (np.abs(null) >= abs(real)).sum()) / (n + 1)
    return real, null, float(p)
