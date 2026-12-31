"""Survival tools written by hand (numpy only). Times are ages in days. Every drive is watched on ages (entry, exit]:
it enters the risk set after `entry` (delayed entry, because we only start watching when the quarter starts) and leaves
at `exit`, either by failing (event = 1) or by being censored (event = 0)."""
import numpy as np, pandas as pd
from scipy import stats


def at_risk_and_events(entry, exit_, event, times):
    """n at risk and d events at each time in `times`. At risk at t means entry < t <= exit."""
    entry, exit_, event = map(np.asarray, (entry, exit_, event))
    es, xs = np.sort(entry), np.sort(exit_)
    n = np.searchsorted(es, times, side="left") - np.searchsorted(xs, times, side="left")
    ev = np.sort(exit_[event == 1])
    d = np.searchsorted(ev, times, side="right") - np.searchsorted(ev, times, side="left")
    return n, d


def km(entry, exit_, event, z=1.96):
    """Kaplan-Meier with delayed entry. Returns a DataFrame: time, n_risk, d, S, lo, hi (log-log interval from Greenwood)."""
    entry, exit_, event = map(np.asarray, (entry, exit_, event))
    times = np.unique(exit_[event == 1])
    if len(times) == 0:
        return pd.DataFrame({"time": [0.0], "n_risk": [len(entry)], "d": [0], "S": [1.0], "lo": [1.0], "hi": [1.0]})
    n, d = at_risk_and_events(entry, exit_, event, times)
    ok = n > 0
    times, n, d = times[ok], n[ok], d[ok]
    S = np.cumprod(1 - d / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        gw = np.cumsum(d / (n * np.maximum(n - d, 1e-9)))                    # Greenwood sum
        se_ll = np.sqrt(gw) / np.abs(np.log(S))                              # delta method on log(-log S)
        lo, hi = S ** np.exp(z * se_ll), S ** np.exp(-z * se_ll)
    lo, hi = np.where(np.isfinite(lo), lo, S), np.where(np.isfinite(hi), hi, S)
    return pd.DataFrame({"time": times, "n_risk": n, "d": d, "S": S, "lo": np.minimum(lo, S), "hi": np.maximum(hi, S)})


def km_at(curve, t):
    """Survival (S, lo, hi) at age t from a km() table."""
    i = np.searchsorted(curve.time.to_numpy(), t, side="right") - 1
    if i < 0: return 1.0, 1.0, 1.0
    r = curve.iloc[i]; return r.S, r.lo, r.hi


def step_xy(curve, tmax):
    """x, y arrays to draw a step curve from time 0 to tmax."""
    if len(curve) == 0: return np.array([0, tmax]), np.ones(2), np.ones(2), np.ones(2)
    x = np.r_[0, curve.time.to_numpy(), tmax]
    return x, np.r_[1, curve.S.to_numpy(), curve.S.iloc[-1]], np.r_[1, curve.lo.to_numpy(), curve.lo.iloc[-1]], np.r_[1, curve.hi.to_numpy(), curve.hi.iloc[-1]]


def nelson_aalen(entry, exit_, event):
    times = np.unique(np.asarray(exit_)[np.asarray(event) == 1])
    n, d = at_risk_and_events(entry, exit_, event, times)
    ok = n > 0
    return pd.DataFrame({"time": times[ok], "H": np.cumsum(d[ok] / n[ok])})


def poisson_ci(k, exposure, alpha=0.05):
    """Exact (Garwood) confidence range for a rate k / exposure. Works for k = 0."""
    k = np.asarray(k, dtype=float)
    lo = np.where(k > 0, stats.chi2.ppf(alpha / 2, 2 * np.maximum(k, 1)) / 2, 0.0)
    hi = stats.chi2.ppf(1 - alpha / 2, 2 * k + 2) / 2
    return lo / exposure, hi / exposure


def funnel_limits(rate, exposure, alpha=0.05):
    """Lowest and highest failure rate chance alone would give a fleet with this exposure, if its true rate were `rate`.
    Uses Poisson count limits, so the lower edge is 0 whenever seeing no failure at all is still likely."""
    mu = rate * np.asarray(exposure, dtype=float)
    return stats.poisson.ppf(alpha / 2, mu) / exposure, stats.poisson.ppf(1 - alpha / 2, mu) / exposure


def afr_table(df, by):
    """Annualised failure rate = failures per drive-year, as a percent, with exact 95% range. df needs event, exposure_days."""
    g = df.groupby(by, observed=True).agg(drives=("event", "size"), failures=("event", "sum"), drive_days=("exposure_days", "sum")).reset_index()
    yrs = g.drive_days / 365.25
    g["afr"] = 100 * g.failures / yrs
    lo, hi = poisson_ci(g.failures, yrs)
    g["lo"], g["hi"] = 100 * lo, 100 * hi
    return g


def hazard_by_age(entry, exit_, event, edges):
    """Failures per drive-year inside each age band. Exposure in a band = days each drive spends inside it (from entry to exit)."""
    entry, exit_, event = map(np.asarray, (entry, exit_, event))
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        days = np.clip(np.minimum(exit_, b) - np.maximum(entry, a), 0, None)
        d = int(((event == 1) & (exit_ > a) & (exit_ <= b)).sum())
        yrs = days.sum() / 365.25
        lo, hi = poisson_ci(d, max(yrs, 1e-9))
        rows.append({"a": a, "b": b, "failures": d, "drive_years": yrs, "afr": 100 * d / yrs if yrs > 0 else np.nan, "lo": 100 * float(lo), "hi": 100 * float(hi) if yrs > 0 else np.nan})
    return pd.DataFrame(rows)


def logrank(entry, exit_, event, group):
    """Log-rank test across 2 or more groups with delayed entry. Returns (chi-square, degrees of freedom, p value)."""
    entry, exit_, event, group = map(np.asarray, (entry, exit_, event, group))
    labs = [g for g in np.unique(group) if ((group == g) & (event == 1)).sum() > 0 or True]
    times = np.unique(exit_[event == 1])
    if len(labs) < 2 or len(times) == 0: return np.nan, 0, np.nan
    N = np.zeros((len(labs), len(times))); D = np.zeros_like(N)
    for i, g in enumerate(labs):
        m = group == g
        N[i], D[i] = at_risk_and_events(entry[m], exit_[m], event[m], times)
    n, d = N.sum(0), D.sum(0)
    ok = n > 1
    N, D, n, d = N[:, ok], D[:, ok], n[ok], d[ok]
    O_E = (D - d * N / n).sum(1)
    k = len(labs) - 1
    V = np.zeros((k, k))
    c = d * (n - d) / (n ** 2 * (n - 1))
    for i in range(k):
        for j in range(k):
            V[i, j] = (c * N[i] * ((n if i == j else 0) - N[j])).sum()
    try:
        chi = float(O_E[:k] @ np.linalg.solve(V, O_E[:k]))
    except np.linalg.LinAlgError:
        return np.nan, k, np.nan
    return chi, k, float(stats.chi2.sf(chi, k))


def cox_fit(X, entry, exit_, event, iters=30, ridge=1e-4):
    """Cox proportional hazards by Newton-Raphson on the Breslow partial likelihood, with delayed entry.
    X is an (n, p) float array. Returns dict(beta, se, loglik, converged)."""
    X = np.asarray(X, float); entry, exit_, event = map(np.asarray, (entry, exit_, event))
    n, p = X.shape
    ev = np.unique(exit_[event == 1])
    ex_ord, en_ord = np.argsort(exit_), np.argsort(entry)
    ex_sorted, en_sorted = exit_[ex_ord], entry[en_ord]
    # for each event time t: risk set = {exit >= t} minus {entry >= t}
    ix = np.searchsorted(ex_sorted, ev, side="left"); ie = np.searchsorted(en_sorted, ev, side="left")
    ev_rows = np.where(event == 1)[0]
    cnt_ev = np.searchsorted(ev, exit_[ev_rows])                                    # index of the event time of each failed drive
    d_t = np.bincount(cnt_ev, minlength=len(ev))
    sumx_ev = np.zeros((len(ev), p))
    np.add.at(sumx_ev, cnt_ev, X[ev_rows])
    beta = np.zeros(p)
    XXb = (X[:, :, None] * X[:, None, :]).reshape(n, -1)
    def tail(order, idx, arr):
        c = np.cumsum(arr[order][::-1], axis=0)[::-1]                              # sum over sorted positions >= i
        c = np.concatenate([c, np.zeros((1,) + c.shape[1:])]); return c[idx]
    def s0(b):
        w = np.exp(np.clip(X @ b, -30, 30)); return tail(ex_ord, ix, w) - tail(en_ord, ie, w)
    def parts(b):
        w = np.exp(np.clip(X @ b, -30, 30))
        S0 = tail(ex_ord, ix, w) - tail(en_ord, ie, w)
        S1 = tail(ex_ord, ix, w[:, None] * X) - tail(en_ord, ie, w[:, None] * X)
        XX = w[:, None] * XXb
        S2 = (tail(ex_ord, ix, XX) - tail(en_ord, ie, XX)).reshape(-1, p, p)
        return S0, S1, S2
    def ll(b):
        return float((sumx_ev.sum(0) @ b) - (d_t * np.log(np.maximum(s0(b), 1e-300))).sum())
    cur, ok = ll(beta), False
    for _ in range(iters):
        S0, S1, S2 = parts(beta)
        m = S1 / S0[:, None]
        grad = sumx_ev.sum(0) - (d_t[:, None] * m).sum(0)
        info = (d_t[:, None, None] * (S2 / S0[:, None, None] - m[:, :, None] * m[:, None, :])).sum(0) + ridge * np.eye(p)
        step = np.linalg.solve(info, grad)
        t = 1.0
        while t > 1e-4:
            new = ll(beta + t * step)
            if new >= cur - 1e-9: break
            t /= 2
        beta = beta + t * step
        if abs(new - cur) < 1e-7: cur, ok = new, True; break
        cur = new
    S0, S1, S2 = parts(beta); m = S1 / S0[:, None]
    info = (d_t[:, None, None] * (S2 / S0[:, None, None] - m[:, :, None] * m[:, None, :])).sum(0) + ridge * np.eye(p)
    return {"beta": beta, "se": np.sqrt(np.diag(np.linalg.inv(info))), "loglik": cur, "converged": ok}
