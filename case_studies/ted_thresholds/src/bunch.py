"""Do values pile up just under a line? Compare the count in a window below it with a smooth curve fitted around it."""
import numpy as np

WIDTH = 0.6          # log-value range on each side used for the fit


def bunching(values, T, window=0.05, degree=3, bin_w=0.025):
    """Ratio of seen to expected counts in [T*(1-window), T) and in [T, T*(1+window)), plus a z score for below."""
    x = np.log(np.asarray(values, float) / T)
    k = int(round(WIDTH / bin_w))
    edges = np.arange(-k, k + 1) * bin_w
    h = np.histogram(x, edges)[0].astype(float)
    mid = edges[:-1] + bin_w / 2
    lo, hi = np.log(1 - window), np.log(1 + window)
    out = (mid > lo - bin_w / 2) & (mid < hi + bin_w / 2)
    coef = np.polyfit(mid[~out], h[~out], degree)
    fit = np.clip(np.polyval(coef, mid), 0.5, None)
    below, above = out & (mid < 0), out & (mid > 0)
    eb, ea = fit[below].sum(), fit[above].sum()
    ob, oa = h[below].sum(), h[above].sum()
    return {"below": ob / eb, "above": oa / ea, "z": (ob - eb) / np.sqrt(eb), "seen": ob, "expected": eb,
            "mid": mid, "h": h, "fit": fit, "out": out}


def naive_z(values, T, window=0.05):
    """The quick test: is the window below busier than the window above?"""
    v = np.asarray(values, float)
    a = ((v >= T * (1 - window)) & (v < T)).sum()
    b = ((v >= T) & (v < T * (1 + window))).sum()
    return (a - b) / np.sqrt(max(a + b, 1))


def placebo(values, T, n=200, seed=0, **kw):
    """The same statistic at made-up lines near the real one, kept away from it."""
    rng = np.random.default_rng(seed)
    f = np.exp(rng.uniform(np.log(0.5), np.log(2.0), n * 2))
    f = f[np.abs(np.log(f)) > 0.12][:n]
    return np.array([bunching(values, T * m, **kw)["z"] for m in f]), T * f


def honest(n, seed, round_share=0.3, mu=np.log(150_000), sd=1.8):
    """Invented values with no rule at all: a smooth spread, with a share of people rounding to tidy numbers."""
    rng = np.random.default_rng(seed)
    v = rng.lognormal(mu, sd, n)
    r = rng.random(n) < round_share
    unit = 10.0 ** np.floor(np.log10(v[r])) / 10
    v[r] = np.round(v[r] / unit) * unit
    return v


def inject(values, T, share, seed=0, window=0.05):
    """Move a share of the notices just above the line to just below it."""
    rng = np.random.default_rng(seed)
    v = np.array(values, float)
    idx = np.flatnonzero((v >= T) & (v < T * (1 + 2 * window)))
    pick = rng.choice(idx, int(share * len(idx)), replace=False)
    v[pick] = T * rng.uniform(1 - window, 1, len(pick))
    return v
