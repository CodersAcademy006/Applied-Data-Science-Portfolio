"""Questions asked of every dip the search finds. Each one returns a number; `reasons` turns numbers into a verdict."""
import numpy as np
from scipy.signal import lombscargle
from data import segments, trend, CADENCE
from search import in_transit
from inject import R_SUN_IN_EARTH, a_over_rstar


def _mean(y, w):
    return np.sum(w * y) / np.sum(w), 1 / np.sqrt(np.sum(w))


def _depth(y, w, mask, base):
    if mask.sum() < 3:
        return np.nan, np.nan
    m, e = _mean(y[mask], w[mask])
    return base - m, e


def rotation(raw):
    """Strongest slow ripple in the brightness (star spots turning with the star), from the data before detrending."""
    k = np.floor(raw["t"] / 0.25).astype(int)
    _, i = np.unique(k, return_inverse=True)
    n = np.bincount(i)
    t, y = np.bincount(i, raw["t"]) / n, np.bincount(i, raw["flux"]) / n
    y = y - y.mean()
    periods = np.exp(np.linspace(np.log(0.5), np.log(45), 2500))
    power = lombscargle(t, y, 2 * np.pi / periods, normalize=True)
    j = int(np.argmax(power))
    amp = np.percentile(y, 95) - np.percentile(y, 5)
    return float(periods[j]), float(power[j]), float(amp)


def centroid_shift(d, inside, P, t0, dur):
    """Does the star's light centre move when the dip happens? Then the dip belongs to a neighbour.

    The light centre wanders for many reasons, so error bars computed from single points are far too small.
    Instead the same measurement is repeated at six pretend transit times where nothing should happen, and
    the answer is the real shift divided by the typical pretend shift."""
    t, q = d["t"], d["q"]
    flat = []
    for key in ("cx", "cy"):
        c = np.where(np.isfinite(d[key]), d[key], np.nanmedian(d[key]) if np.isfinite(d[key]).any() else 0.0)
        flat.append(c - trend(t, c))

    def shift(mask):
        total = 0.0
        for c in flat:
            for k in np.unique(q):
                m = q == k
                a = m & mask
                if a.sum() >= 3:
                    total += (c[a].mean() - np.median(c[m])) ** 2 * a.sum()
        return total

    pretend = [shift(in_transit(t, P, t0 + ph * P, dur) & ~inside) for ph in (0.13, 0.27, 0.41, 0.59, 0.73, 0.87)]
    base = np.median(pretend)
    return float(shift(inside) / base) if base > 0 else 0.0


def features(d, raw, s, star, rot=None):
    """d = prepared series, raw = series before detrending, s = one signal from the search."""
    t, y, w = d["t"], d["y"], d["w"]
    P, t0, dur, depth = s["period"], s["t0"], s["duration"], s["depth"]
    inside = in_transit(t, P, t0, dur)
    outside = ~in_transit(t, P, t0, dur, 2.0)
    base, _ = _mean(y[outside], w[outside])
    number = np.round((t - t0) / P).astype(int)
    events = np.unique(number[inside])
    need = max(1, int(0.3 * dur / CADENCE))
    n_events = int(sum((inside & (number == e)).sum() >= need for e in events))
    share = np.array([np.sum(w[inside & (number == e)] * (base - y[inside & (number == e)])) for e in events])
    top = float(share.max() / share.sum()) if len(share) and share.sum() > 0 else 1.0

    per_event = np.array([base - _mean(y[inside & (number == e)], w[inside & (number == e)])[0] for e in events])
    odd, even = per_event[events % 2 == 1], per_event[events % 2 == 0]
    if len(odd) > 1 and len(even) > 1:
        spread = max(1.4826 * np.median(np.abs(per_event - np.median(per_event))), 1e-9)
        odd_even = float(abs(np.median(odd) - np.median(even)) / (1.25 * spread * np.hypot(len(odd) ** -0.5, len(even) ** -0.5)))
    else:
        odd_even = 0.0

    # a second dip elsewhere in the orbit: a planet's far side barely shows, a companion star's does
    sec, sec_sigma, sec_phase, bump = 0.0, 0.0, 0.5, 0.0
    for ph in np.arange(0.15, 0.851, min(max(dur / P / 2, 0.002), 0.05)):
        dp, e = _depth(y, w, in_transit(t, P, t0 + ph * P, dur) & outside, base)
        if np.isfinite(dp):
            bump = max(bump, float(-dp / e))
            if dp / e > sec_sigma:
                sec, sec_sigma, sec_phase = float(dp), float(dp / e), float(ph)

    away = np.abs((t - t0 + P / 2) % P - P / 2)
    core, _ = _depth(y, w, away < dur / 4, base)
    wing, _ = _depth(y, w, (away >= dur / 4) & (away < dur / 2), base)
    flatness = float(np.clip(wing / core, -1, 2)) if np.isfinite(core) and np.isfinite(wing) and core > 0 else 1.0

    R, M = star["radius"], star["mass"]
    expected = P / np.pi * np.arcsin(min(1 / a_over_rstar(P, M, R), 1))
    rp = R_SUN_IN_EARTH * R * np.sqrt(max(depth, 0))

    # slow waves at the orbit period itself (tidally stretched or spotted companion)
    ph = 2 * np.pi * (t[outside] - t0) / P
    X = np.column_stack([np.ones(len(ph)), np.sin(ph), np.cos(ph), np.sin(2 * ph), np.cos(2 * ph)]) * np.sqrt(w[outside])[:, None]
    coef = np.linalg.lstsq(X, raw_at(raw, t[outside]) * np.sqrt(w[outside]), rcond=None)[0]
    wave = float(max(np.hypot(*coef[1:3]), np.hypot(*coef[3:5])) / max(depth, 1e-9))

    prot, ppow, pamp = rot or rotation(raw)
    near_rot = float(min(abs(P / (prot * m) - 1) for m in (0.5, 1, 2)))

    centroid = centroid_shift(d, inside, P, t0, dur)

    return {"n_events": n_events, "top_event_share": top, "odd_even_sigma": odd_even,
            "secondary_sigma": sec_sigma, "secondary_excess": sec_sigma - bump, "secondary_ratio": sec / max(depth, 1e-9), "secondary_phase": sec_phase,
            "flatness": flatness, "rp_earth": float(rp), "duration_ratio": float(dur / expected), "wave_ratio": wave,
            "rot_period": prot, "rot_power": ppow, "rot_amp": pamp, "rot_mismatch": near_rot, "centroid_ratio": centroid}


def raw_at(raw, times):
    """Brightness before detrending at the requested times (they are a subset of the raw times)."""
    return raw["flux"][np.searchsorted(raw["t"], times)]


# name -> (plain reason, test). Thresholds are the textbook starting values; notebook 02 checks each on development stars.
TESTS = {
    "too few transits": lambda f: f["n_events"] < 3,
    "one event carries it": lambda f: f["top_event_share"] > 0.5,
    "odd and even dips differ": lambda f: f["odd_even_sigma"] > 3.5,
    "second dip (eclipsing pair)": lambda f: f["secondary_excess"] > 3 and f["secondary_sigma"] > 5 and f["secondary_ratio"] > 0.05,
    "too big to be a planet": lambda f: f["rp_earth"] > 22,
    "dip lasts too long for this star": lambda f: f["duration_ratio"] > 2.0,
    "light centre moves (neighbour)": lambda f: f["centroid_ratio"] > 6,
    "wave at the orbit period": lambda f: f["wave_ratio"] > 0.5,
    "matches the star's own ripple": lambda f: f["rot_mismatch"] < 0.02 and f["rot_amp"] > 5 * f.get("depth", 0),
}


def reasons(f, use=None):
    return [name for name, test in TESTS.items() if (use is None or name in use) and test(f)]
