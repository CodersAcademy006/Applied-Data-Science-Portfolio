"""Blind box search. It takes time, brightness and weights, and nothing else about the star.

For each trial period the series is folded on that period and cut into phase bins. A box of a few bins is
slid round the fold, and the depth of the best dip is scored by how many noise widths it sits below the rest."""
import numpy as np
from numba import njit

P_MIN, P_MAX = 1.0, 60.0
OVERSAMPLE = 1.5


def duration_fraction(freq):
    """Share of the orbit a transit lasts for a Sun-like star: 13 hours for a one-year orbit, shorter orbits more."""
    return 0.0756 * freq ** (2 / 3)


def frequencies(baseline, p_min=P_MIN, p_max=P_MAX):
    """Trial frequencies spaced so a transit cannot drift by more than a fraction of its own length between trials."""
    out, f = [], 1 / p_max
    while f <= 1 / p_min:
        out.append(f)
        f += duration_fraction(f) / (OVERSAMPLE * baseline)
    return np.array(out)


@njit(cache=True)
def _fold_search(t, wy, w, freqs, snr, depth, phase, width):
    W = w.sum()
    n = len(t)
    for j in range(len(freqs)):
        f = freqs[j]
        q = 0.0756 * f ** (2.0 / 3.0)
        nb = int(np.ceil(6.0 / q))
        s = np.zeros(nb); r = np.zeros(nb)
        for i in range(n):
            x = t[i] * f
            b = int((x - np.floor(x)) * nb)
            if b == nb:
                b = 0
            s[b] += wy[i]; r[b] += w[i]
        best, bd, bp, bw = 0.0, 0.0, 0.0, 0.0
        for k in (3, 4, 6, 9):               # box widths: 0.5, 0.67, 1 and 1.5 times the Sun-like length
            ss = 0.0; rr = 0.0
            for i in range(k):
                ss += s[i]; rr += r[i]
            for start in range(nb):
                if ss < 0 and rr > 0 and W > rr:
                    v = ss * ss * W / (rr * (W - rr))
                    if v > best:
                        best, bd, bp, bw = v, -ss * W / (rr * (W - rr)), (start + 0.5 * k) / nb, k / nb
                e = (start + k) % nb
                ss += s[e] - s[start]; rr += r[e] - r[start]
        snr[j] = np.sqrt(best); depth[j] = bd; phase[j] = bp; width[j] = bw


def periodogram(t, y, w, p_min=P_MIN, p_max=P_MAX):
    freqs = frequencies(t[-1] - t[0], p_min, p_max)
    y = y - np.average(y, weights=w)
    out = [np.zeros(len(freqs)) for _ in range(4)]
    _fold_search(t - t[0], w * y, w, freqs, *out)
    return (freqs, *out)


def peak_strength(snr):
    """How far the best peak stands above the typical peak nearby (the noise level changes with period)."""
    block = 2000
    base = np.array([np.median(snr[i:i + block]) for i in range(0, len(snr), block)])
    mid = np.arange(len(base)) * block + block / 2
    resid = snr - np.interp(np.arange(len(snr)), mid, base)
    mad = 1.4826 * np.median(np.abs(resid))
    return float((resid[np.argmax(snr)]) / mad)


def best_signal(t, y, w, keep_curve=False):
    freqs, snr, depth, phase, width = periodogram(t, y, w)
    j = int(np.argmax(snr))
    period = 1 / freqs[j]
    out = {"period": period, "t0": t[0] + phase[j] * period, "duration": width[j] * period,
           "depth": depth[j], "snr": snr[j], "sde": peak_strength(snr)}
    if keep_curve:  # the tallest point in each of 1500 slices, enough to draw the periodogram
        p = 1 / freqs
        edges = np.linspace(0, len(p), 1501).astype(int)
        pick = [a + int(np.argmax(snr[a:b])) for a, b in zip(edges[:-1], edges[1:]) if b > a]
        out["curve"] = (p[pick].astype(np.float32), snr[pick].astype(np.float32))
    return out


def in_transit(t, period, t0, duration, scale=1.0):
    """True for points within scale half-durations of a transit middle."""
    return np.abs((t - t0 + period / 2) % period - period / 2) < scale * duration / 2
