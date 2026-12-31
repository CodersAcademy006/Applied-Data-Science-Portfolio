"""Turn one star's raw file into the flat, detrended brightness series the search reads."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

HERE = Path(__file__).resolve().parents[1]
DATA = HERE / ("data_sample" if os.environ.get("PH_SAMPLE") == "1" else "data")
# where figures and results go; the smoke run points this somewhere throwaway
OUT = Path(os.environ.get("PH_REPORT_DIR", HERE))
CADENCE = 0.0204340  # days between Kepler long-cadence points (29.4 minutes)
GAP = 0.3            # a hole longer than this (days) starts a new segment
TRIM = 0.5           # days dropped after each hole, while the detector warms back up
BIN = 2              # search on one-hour points (two cadences) to halve the run time


def stars():
    return pd.read_csv(DATA / "sample.csv")


def raw(kepid):
    """Quality-clean raw series. Flux is each quarter divided by its own median, minus 1."""
    z = np.load(DATA / "lc" / f"{kepid}.npz")
    ok = (z["SAP_QUALITY"] == 0) & np.isfinite(z["TIME"]) & np.isfinite(z["PDCSAP_FLUX"])
    d = {"t": z["TIME"][ok].astype(float), "flux": z["PDCSAP_FLUX"][ok].astype(float), "q": z["quarter"][ok].astype(int),
         "cx": z["MOM_CENTR1"][ok].astype(float), "cy": z["MOM_CENTR2"][ok].astype(float)}
    for q in np.unique(d["q"]):
        m = d["q"] == q
        d["flux"][m] = d["flux"][m] / np.median(d["flux"][m]) - 1
    return d


def segments(t):
    """Start and end index of each stretch with no hole in it."""
    cut = np.flatnonzero(np.diff(t) > GAP) + 1
    return list(zip(np.r_[0, cut], np.r_[cut, len(t)]))


def _spline(t, y, knot):
    """Least-squares cubic spline that ignores points more than 3 sigma from the last fit (three rounds)."""
    from scipy.interpolate import LSQUnivariateSpline
    if len(t) < 12 or t[-1] - t[0] < knot:
        return np.full(len(t), np.median(y))
    n = max(int((t[-1] - t[0]) / knot), 1)
    knots = np.linspace(t[0], t[-1], n + 1)[1:-1]
    use = np.ones(len(t), bool)
    for _ in range(3):
        try:
            fit = LSQUnivariateSpline(t[use], y[use], knots)(t)
        except ValueError:
            return np.full(len(t), np.median(y))
        r = y - fit
        use = np.abs(r) < 3 * 1.4826 * np.median(np.abs(r)) + 1e-12
    return fit


def trend(t, y, method="median", window=2.0):
    """Slow changes (star spots, telescope drift) to subtract, fitted segment by segment."""
    out = np.zeros(len(y))
    if method == "none":
        return out
    for a, b in segments(t):
        if method == "median":
            half = int(window / CADENCE / 2)
            out[a:b] = median_filter(y[a:b], size=min(2 * half + 1, b - a), mode="mirror")
        else:
            out[a:b] = _spline(t[a:b], y[a:b], window)
    return out


def scale(y):
    """Noise width: the size that 80% of points stay within, turned into a bell-curve sigma.
    The usual median-based width can come out as exactly zero on fast-varying stars, which then get endless weight."""
    return max(float(np.percentile(np.abs(y - np.median(y)), 80)) / 1.2816, 2e-5)


def prepare(d, method="median", window=2.0, invert=False):
    """Detrend, trim, and clip upward spikes. Dips are never clipped, since a transit is a dip.
    invert=True flips the brightness first: real transits become bumps, so anything found is invented."""
    t, y = d["t"], d["flux"] - trend(d["t"], d["flux"], method, window)
    if invert:
        y = -y
    keep = np.ones(len(t), bool)
    for a, _ in segments(t):
        keep[(t >= t[a]) & (t < t[a] + TRIM)] = False
    noise = {}
    w = np.zeros(len(t))
    for q in np.unique(d["q"]):
        m = d["q"] == q
        s = scale(y[m])
        noise[q] = s
        keep[m & (y > 4 * s)] = False
        w[m] = 1 / s ** 2
    out = {k: v[keep] for k, v in d.items()}
    out["y"], out["w"] = y[keep], w[keep]
    return out


def bin_series(t, y, w, size=BIN):
    """Average neighbouring points that sit in the same hole-free stretch."""
    k = np.round(t / (CADENCE * size)).astype(np.int64)
    _, idx = np.unique(k, return_inverse=True)
    W = np.bincount(idx, w)
    return np.bincount(idx, w * t) / W, np.bincount(idx, w * y) / W, W
