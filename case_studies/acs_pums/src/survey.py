"""Survey-weighted statistics with replicate-weight standard errors.

Every function that ends in _v returns a vector of 81 numbers: the estimate with the main weight (position 0) and the
same estimate re-computed with each of the 80 replicate weights (positions 1..80). The standard error is
sqrt(4/80 * sum of squared gaps between the replicate estimates and the main estimate), the formula the Census Bureau
publishes for the ACS. The 90% margin of error is 1.645 standard errors (the Census convention).
"""
import numpy as np

Z90 = 1.645


def weights_matrix(df):
    """(n, 81) float64 matrix: column 0 = PWGTP, columns 1..80 = PWGTP1..PWGTP80."""
    return df[["PWGTP"] + [f"PWGTP{i}" for i in range(1, 81)]].to_numpy(dtype="float64")


def se(v):
    v = np.asarray(v, float)
    return float(np.sqrt(4 / 80 * np.sum((v[1:] - v[0]) ** 2)))


def summ(v):
    """(estimate, standard error, low, high) with the 90% range."""
    s = se(v)
    return float(v[0]), s, float(v[0] - Z90 * s), float(v[0] + Z90 * s)


def wmean_v(x, W):
    x = np.asarray(x, float)
    return (x @ W) / W.sum(0)


def wsum_v(x, W):
    return np.asarray(x, float) @ W


def wquantile_v(x, W, q=0.5):
    """Weighted quantile for all 81 weight columns at once (sort once, then cumulate)."""
    x = np.asarray(x, float)
    o = np.argsort(x, kind="stable")
    cum = np.cumsum(W[o], axis=0)
    idx = (cum >= q * cum[-1]).argmax(0)
    return x[o][idx]


def wvar(x, w):
    m = np.average(x, weights=w)
    return np.average((x - m) ** 2, weights=w)


def wols(X, y, w, ridge=1e-8):
    """Weighted least squares, X already holds a constant column. Returns coefficients."""
    Xw = X * w[:, None]
    A = X.T @ Xw + ridge * np.eye(X.shape[1])
    return np.linalg.solve(A, Xw.T @ y)


def wols_v(X, y, W):
    """(81, p) coefficients, one row per weight column."""
    return np.vstack([wols(X, y, W[:, j]) for j in range(W.shape[1])])


def oaxaca_v(X, y, W, g):
    """Two-fold Oaxaca-Blinder split of the mean gap in y between group g==True (A) and g==False (B), weighted.

    Reference coefficients come from the pooled weighted regression (Neumark 1988). Returns a dict of 81-vectors:
    total gap (A minus B), explained (different average characteristics), unexplained (different payoff for the same characteristics).
    """
    out = {"total": [], "explained": [], "unexplained": []}
    for j in range(W.shape[1]):
        w = W[:, j]
        a, b = g, ~g
        Xa = np.average(X[a], axis=0, weights=w[a]); Xb = np.average(X[b], axis=0, weights=w[b])
        ba, bb, bp = wols(X[a], y[a], w[a]), wols(X[b], y[b], w[b]), wols(X, y, w)
        out["total"].append(np.average(y[a], weights=w[a]) - np.average(y[b], weights=w[b]))
        out["explained"].append((Xa - Xb) @ bp)
        out["unexplained"].append(Xa @ (ba - bp) + Xb @ (bp - bb))
    return {k: np.array(v) for k, v in out.items()}


def group_stat(values, labels, W, stat="mean", q=0.5, min_n=30):
    """Estimate (+ SE and 90% range) per group. Groups with fewer than min_n rows are skipped with a printed note.
    stat: 'mean' (use 0/1 values for shares) or 'quantile'. Returns a list of dicts."""
    out = []
    values, labels = np.asarray(values, float), np.asarray(labels)
    for g in sorted(set(labels.tolist()), key=str):
        m = labels == g
        if m.sum() < min_n:
            print(f"  skipped group {g!r}: only {int(m.sum())} rows"); continue
        v = wmean_v(values[m], W[m]) if stat == "mean" else wquantile_v(values[m], W[m], q)
        e, s, lo, hi = summ(v)
        out.append({"group": g, "est": e, "se": s, "lo": lo, "hi": hi, "n": int(m.sum()), "pop": float(W[m, 0].sum())})
    return out


def cluster_bootstrap_mean(x, w, hh, n_boot=200, seed=0):
    """Household bootstrap of a weighted mean: resample whole households, so people living together stay together."""
    rng = np.random.default_rng(seed)
    codes = np.unique(hh, return_inverse=True)[1]
    k = codes.max() + 1
    sx = np.bincount(codes, weights=w * x, minlength=k); sw = np.bincount(codes, weights=w, minlength=k)
    draws = rng.integers(0, k, size=(n_boot, k))
    return sx[draws].sum(1) / sw[draws].sum(1)


def eta2_v(y, labels, W):
    """Share of the weighted spread of y that sits between groups (0 = groups tell nothing, 1 = groups explain everything).
    Returns an 81-vector (one value per weight column)."""
    codes = np.unique(np.asarray(labels).astype(str), return_inverse=True)[1]
    G = np.zeros((codes.max() + 1, len(y))); G[codes, np.arange(len(y))] = 1
    Sw = G @ W; Swy = G @ (W * y[:, None])
    gm = Swy / np.maximum(Sw, 1e-12)
    tot = W.sum(0); mean = (W * y[:, None]).sum(0) / tot
    between = (Sw * (gm - mean) ** 2).sum(0) / tot
    var = (W * (y[:, None] - mean) ** 2).sum(0) / tot
    return between / var
