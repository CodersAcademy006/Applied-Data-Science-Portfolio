"""Building blocks: monthly panels, like-for-like index, season split, change points, forecasts and scores."""
import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import STL
from data import POLS, good

DEV_START, DEV_END, EXAM_END = "2000-01-01", "2013-12-01", "2016-05-01"
DEV_MONTHS = pd.date_range(DEV_START, DEV_END, freq="MS")
ALL_MONTHS = pd.date_range(DEV_START, EXAM_END, freq="MS")


def make_wide(t, pol, months, key="site"):
    """Months down the rows, one column per site, one number per cell (the monthly mean, NaN when the monitor was quiet)."""
    x = good(t[t.pol == pol]).pivot_table(index="month", columns=key, values="v", aggfunc="mean")
    return x.reindex(months)


def floors(t_dev):
    """Smallest value allowed before taking logs: the 1st percentile of positive monthly means, per pollutant."""
    g = good(t_dev)
    return {p: float(g[(g.pol == p) & (g.v > 0)].v.quantile(.01)) for p in POLS}


def two_way(L, iters=60):
    """Like-for-like index. Fits log value = site level + month effect by alternating averages; returns the month effects
    (NaN for months with no monitor) and the site levels. Monitors that open or close change nothing here because each
    site is compared with its own level."""
    M = ~np.isnan(L); X = np.where(M, L, 0.0); nt = M.sum(1); ns = M.sum(0)
    a = np.zeros(L.shape[1])
    for _ in range(iters):
        b = np.where(nt > 0, ((X - a) * M).sum(1) / np.maximum(nt, 1), 0.0)
        a = np.where(ns > 0, ((X - b[:, None]) * M).sum(0) / np.maximum(ns, 1), 0.0)
    return np.where(nt > 0, b, np.nan), a


def rebase(s, n=12):
    """Subtract the average of the first n valid months so every index starts near zero (log units)."""
    v = s.dropna()
    return s - v.iloc[:n].mean()


def raw_index(W, floor):
    """What a plain average gives: log of the mean over whichever monitors reported that month."""
    m = W.mean(axis=1, skipna=True)
    return np.log(m.clip(lower=floor)).where(W.notna().any(axis=1))


def adj_index(W, floor):
    L = np.log(W.clip(lower=floor)).values
    b, a = two_way(L)
    return pd.Series(b, index=W.index)


def stl(y):
    """Split a monthly series into trend, season and leftover. Internal gaps are filled by straight lines first."""
    y = y.interpolate(limit_area="inside").dropna()
    r = STL(y, period=12, robust=True).fit()
    return r.trend, r.seasonal, r.resid


def usable(y, min_cover=.75, max_gap=12):
    """True when a series has enough months and no giant hole."""
    v = y.notna().values
    if v.mean() < min_cover or v.sum() < 60:
        return False
    idx = np.flatnonzero(v); gaps = np.diff(idx) - 1
    return (gaps.max() if len(gaps) else 0) <= max_gap


def cp_input(y):
    """Series ready for change-point search: season removed, straight-line drift removed, scaled to unit spread.
    Returns (x, index, phi) where phi is the lag-1 correlation of x."""
    tr, se, re = stl(y)
    x = (tr + re).values
    t = np.arange(len(x)); k = np.polyfit(t, x, 1); x = x - np.polyval(k, t)
    x = x / (x.std() + 1e-12)
    phi = float(np.corrcoef(x[:-1], x[1:])[0, 1])
    return x, tr.index, phi


def pelt(x, pen, ms=18):
    """Best split of x into pieces with different averages. Each piece needs at least ms points; every extra
    piece must cut the squared error by more than pen. Returns the positions where a new piece starts."""
    n = len(x); c1 = np.r_[0, np.cumsum(x)]; c2 = np.r_[0, np.cumsum(x * x)]
    F = np.full(n + 1, np.inf); F[0] = -pen; prev = np.zeros(n + 1, int)
    for j in range(ms, n + 1):
        i = np.arange(0, j - ms + 1); i = i[np.isfinite(F[i])]
        if len(i) == 0:
            continue
        s = c1[j] - c1[i]; q = c2[j] - c2[i]
        tot = F[i] + q - s * s / (j - i) + pen
        k = int(np.argmin(tot)); F[j] = tot[k]; prev[j] = i[k]
    cuts, j = [], n
    while j > 0:
        j = prev[j]
        if j > 0:
            cuts.append(j)
    return sorted(cuts)


def ar1_null(n, phi, rng):
    e = rng.standard_normal(n + 50); x = np.zeros(n + 50)
    for i in range(1, n + 50):
        x[i] = phi * x[i - 1] + e[i]
    x = x[50:]; t = np.arange(n); x = x - np.polyval(np.polyfit(t, x, 1), t)
    return x / x.std()


# ---------------------------------------------------------------- forecasting
def eligible(W, T):
    """Sites with at least 60 valid months up to T and a reading in the 24 months before T."""
    h = W.loc[:T]
    return [c for c in h.columns if h[c].notna().sum() >= 60 and h[c].iloc[-24:].notna().any()]


def base_and_season(L, T, years=3, since=None):
    """Per site: average log level and the calendar-month deviations over the last `years` years up to T.
    `since` optionally gives per-site first month allowed (used by the break-aware variant)."""
    h = L.loc[:T].iloc[-12 * years:]
    if since is not None:
        h = h.where(h.index.values[:, None] >= since.values[None, :])
    lvl = h.mean()
    cm = h.groupby(h.index.month).mean()
    season = cm - lvl
    # months a site never had in the window get zero deviation
    return lvl, season.reindex(range(1, 13)).fillna(0.0), h


def slope_per_year(idx, T, K):
    """Straight-line slope (log units per year) of a monthly index over its last K years up to T, season removed by 12-month mean."""
    s = idx.loc[:T].iloc[-12 * K:].dropna()
    if len(s) < 18:
        return 0.0
    sm = s.rolling(12, min_periods=8).mean().dropna()
    if len(sm) < 6:
        return 0.0
    x = (sm.index.year - 2000) + (sm.index.month - 1) / 12
    return float(np.polyfit(x, sm.values, 1)[0])


def forecast_core(L, T, targets, years=3, slope=None, cap=0.0, since=None):
    """Prediction in log units for each site and target month.
    level at window centre + calendar-month deviation + slope * years elapsed (capped at `cap` years; cap 0 means no trend)."""
    lvl, season, h = base_and_season(L, T, years, since)
    out = {}
    centre_back = 6 * years - 0.5   # months between window centre and T
    for m in targets:
        hz = (m.year - T.year) * 12 + (m.month - T.month)
        base = lvl + season.loc[m.month].reindex(lvl.index)
        if slope is not None and cap > 0:
            el = min((hz + centre_back) / 12.0, cap)
            base = base + slope.reindex(base.index).fillna(0.0) * el
        out[m] = base
    return pd.DataFrame(out).T   # rows = target months, cols = sites


def snaive_pred(L, T, targets):
    h = L.loc[:T]
    out = {}
    for m in targets:
        same = h[h.index.month == m.month]
        out[m] = same.ffill().iloc[-1]   # latest available same-calendar-month reading
    return pd.DataFrame(out).T


def clim_pred(L, T, targets, last=None):
    h = L.loc[:T]
    out = {}
    for m in targets:
        same = h[h.index.month == m.month]
        if last: same = same.iloc[-last:]
        out[m] = same.mean()
    return pd.DataFrame(out).T


def last_break_since(L, T, pen, ms=18):
    """For each site, the first month after its last detected level shift (None if no shift found) using data up to T only."""
    since = {}
    for c in L.columns:
        y = L.loc[:T, c]
        if not usable(y, .6, 18):
            since[c] = pd.Timestamp(DEV_START); continue
        x, ix, _ = cp_input(y)
        cuts = pelt(x, pen, ms)
        since[c] = ix[cuts[-1]] if cuts else pd.Timestamp(DEV_START)
    return pd.Series(since)


def mae_pct(pred, truth):
    """Mean absolute error in log units times 100, per site (about a percent error). NaN truth cells are skipped."""
    return (pred - truth).abs().mean(axis=0) * 100


def cluster_boot(err_by_site, n=1000, seed=42):
    """95% range for the average of per-site errors, resampling whole sites with replacement."""
    r = np.random.default_rng(seed); v = err_by_site.dropna().values
    m = np.array([v[r.integers(0, len(v), len(v))].mean() for _ in range(n)])
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


# ---------------------------------------------------------------- grouped indices
def net_change(s, n=12):
    """Average of the last n valid months minus the average of the first n valid months (the series is in log units)."""
    v = s.dropna()
    return float(v.iloc[-n:].mean() - v.iloc[:n].mean()) if len(v) >= 2 * n else np.nan


def group_indices(t, months, fl, by):
    """Raw and like-for-like monthly indices for every (group, pollutant); `by` is 'city', 'State' or None for the whole country.
    Returns (raw, adj, n_sites) as DataFrames with (group, pollutant) columns plus a dict of site counts."""
    raw, adj, ns = {}, {}, {}
    meta = t.drop_duplicates("site").set_index("site")
    for pol in POLS:
        Ws = make_wide(t, pol, months)
        if by is None:
            groups = {"US": list(Ws.columns)}
        else:
            lab = meta[by].reindex(Ws.columns)
            groups = {k: list(v) for k, v in lab.groupby(lab).groups.items()}
        for g, cols in groups.items():
            W = Ws[cols]
            if W.notna().sum().sum() < 24:
                continue
            raw[(g, pol)] = rebase(raw_index(W, fl[pol])); adj[(g, pol)] = rebase(adj_index(W, fl[pol])); ns[(g, pol)] = len(cols)
    return pd.DataFrame(raw), pd.DataFrame(adj), ns


# ---------------------------------------------------------------- forecast suite (one origin)
KS = (3, 5, 8)


def slopes_at(t_hist, T, FL):
    """Trend slopes (log units per year) known at origin T, using only rows up to T.
    Returns {K: {'raw': {pol: Series by site}, 'adj': {...}, 'own': {...}}}. A site uses its state's index when the state has 3 or more
    monitors in the data, otherwise the national index."""
    months = pd.date_range(DEV_START, T, freq="MS"); h = t_hist[t_hist.month <= T]
    nraw, nadj, _ = group_indices(h, months, FL, None)
    sraw, sadj, ns = group_indices(h, months, FL, "State")
    meta = h.drop_duplicates("site").set_index("site").State
    out = {K: {"raw": {}, "adj": {}, "own": {}} for K in KS}
    for pol in POLS:
        Lw = np.log(make_wide(h, pol, months).clip(lower=FL[pol]))
        sites = list(Lw.columns)
        for K in KS:
            r, a, o = {}, {}, {}
            for s in sites:
                st = meta.get(s)
                if (st, pol) in sraw and ns.get((st, pol), 0) >= 3:
                    r[s] = slope_per_year(sraw[(st, pol)], T, K); a[s] = slope_per_year(sadj[(st, pol)], T, K)
                else:
                    r[s] = slope_per_year(nraw[("US", pol)], T, K); a[s] = slope_per_year(nadj[("US", pol)], T, K)
                o[s] = slope_per_year(Lw[s], T, K)
            out[K]["raw"][pol] = pd.Series(r); out[K]["adj"][pol] = pd.Series(a); out[K]["own"][pol] = pd.Series(o)
    return out


def logwide(t_hist, pol, months, FL):
    return np.log(make_wide(t_hist, pol, months).clip(lower=FL[pol]))


def rule_models(t_hist, T, targets, FL, cfg, pen, with_break=True):
    """All the simple forecasters at origin T. Returns {pol: {model: DataFrame(targets x sites)}} and {pol: eligible sites}."""
    months = pd.date_range(DEV_START, T, freq="MS"); sl = slopes_at(t_hist, T, FL)
    res, el = {}, {}
    for pol in POLS:
        L = logwide(t_hist[t_hist.month <= T], pol, months, FL); sites = eligible(L, T); L = L[sites]; el[pol] = sites
        m = {}
        m["seasonal naive"] = snaive_pred(L, T, targets)
        m["climatology, all years"] = clim_pred(L, T, targets)
        m["climatology, last 3 years"] = clim_pred(L, T, targets, last=3)
        y = cfg.get("years", 3)
        m["level + season"] = forecast_core(L, T, targets, years=y)
        K, cap = cfg.get("K", 5), cfg.get("cap", 2.0)
        m["plus plain state trend"] = forecast_core(L, T, targets, y, sl[K]["raw"][pol].reindex(sites), cap)
        m["plus like-for-like trend"] = forecast_core(L, T, targets, y, sl[K]["adj"][pol].reindex(sites), cap)
        m["plus own-monitor trend"] = forecast_core(L, T, targets, y, sl[K]["own"][pol].reindex(sites), cap)
        if with_break:
            since = last_break_since(L, T, pen)
            m["level + season since last break"] = forecast_core(L, T, targets, y, since=since)
        res[pol] = m
    return res, el, sl


def gbm_frame(t_hist, o, FL, H, sl, truth_months=None):
    """Rows (one per site, pollutant, horizon) with features known at origin o. If truth_months is a (max month), the target is attached."""
    months = pd.date_range(DEV_START, o, freq="MS"); rows = []
    for pi, pol in enumerate(POLS):
        L = logwide(t_hist[t_hist.month <= o], pol, months, FL); sites = [c for c in L.columns if L[c].notna().sum() >= 36 and L[c].iloc[-24:].notna().any()]
        L = L[sites]; lvl, season, h = base_and_season(L, o, 3)
        vol = L.iloc[-36:].sub(L.iloc[-36:].mean()).abs().mean()
        s5 = {k: sl[5][k][pol].reindex(sites) for k in ("raw", "adj", "own")}
        sn = snaive_pred(L, o, [o + pd.DateOffset(months=i) for i in range(1, 13)])
        for hz in range(1, H + 1):
            m = o + pd.DateOffset(months=hz)
            sn_dev = (sn.loc[o + pd.DateOffset(months=((hz - 1) % 12) + 1)] - lvl)
            rows.append(pd.DataFrame({"site": sites, "pol": pi, "origin": o, "h": hz, "month": m.month, "target_month": m, "lvl": lvl.values,
                                      "season": season.loc[m.month].reindex(sites).values, "sn_dev": sn_dev.reindex(sites).values,
                                      "s_raw": s5["raw"].values, "s_adj": s5["adj"].values, "s_own": s5["own"].values, "vol": vol.reindex(sites).values,
                                      "p": pol}))
    return pd.concat(rows, ignore_index=True)


GB_FEATS = ["pol", "h", "month", "lvl", "season", "sn_dev", "s_raw", "s_adj", "s_own", "vol"]


def attach_truth(F, t_all, FL, last_month):
    truth = []
    for pol in POLS:
        W = logwide(t_all, pol, pd.date_range(DEV_START, last_month, freq="MS"), FL)
        s = W.stack().rename("y").reset_index(); s.columns = ["target_month", "site", "y"]; s["p"] = pol; truth.append(s)
    truth = pd.concat(truth)
    return F.merge(truth, on=["target_month", "site", "p"], how="inner")


def gbm_fit_predict(t_hist, T, targets_H, FL, origins, sl_cache=None, seed=42):
    """Train on origins strictly before T (targets no later than T), predict the horizons after T. Returns frame with column 'pred' (log level)."""
    import lightgbm as lgb
    sl_cache = sl_cache or {}
    parts = []
    for o in origins:
        if o not in sl_cache:
            sl_cache[o] = slopes_at(t_hist, o, FL)
        F = gbm_frame(t_hist[t_hist.month <= T], o, FL, 24, sl_cache[o])
        F = F[F.target_month <= T]
        parts.append(attach_truth(F, t_hist[t_hist.month <= T], FL, T))
    tr = pd.concat(parts); tr["z"] = tr.y - tr.lvl
    mdl = lgb.LGBMRegressor(objective="l1", n_estimators=100, learning_rate=.07, num_leaves=15, min_child_samples=60, subsample=.8, subsample_freq=1,
                            colsample_bytree=.8, n_jobs=1, random_state=seed, verbose=-1).fit(tr[GB_FEATS], tr.z)
    if T not in sl_cache:
        sl_cache[T] = slopes_at(t_hist, T, FL)
    Fp = gbm_frame(t_hist[t_hist.month <= T], T, FL, targets_H, sl_cache[T])
    Fp["pred"] = Fp.lvl + mdl.predict(Fp[GB_FEATS])
    return Fp, mdl, len(tr)


def rel_mae(pred_log, truth_level, hist_level):
    """Error per site in percent of the site's recent level: mean |forecast - truth| (original units) divided by the
    site's average over its last 36 training months. Logs are only used inside the models; scoring is on real units."""
    p = np.exp(pred_log.reindex(index=truth_level.index, columns=truth_level.columns))
    e = (p - truth_level).abs().mean(axis=0)
    return e / hist_level.reindex(truth_level.columns) * 100


def hist_levels(t_hist, pol, T):
    W = make_wide(t_hist[t_hist.month <= T], pol, pd.date_range(DEV_START, T, freq="MS"))
    return W.iloc[-36:].mean()


def verdict_fig(H, w=11):
    """A picture of the hypothesis table. H is a list of (hypothesis, evidence, held). Long text is wrapped so nothing is cut off."""
    import textwrap
    import matplotlib.pyplot as plt
    rows = [[textwrap.fill(h[0], 34), textwrap.fill(h[1], 70), "held" if h[2] else "failed"] for h in H]
    nl = [max(c.count("\n") + 1 for c in r) for r in rows]
    total = .45 + .2 * sum(nl) + .25 * len(nl)
    fig, ax = plt.subplots(figsize=(w, total)); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=["hypothesis", "evidence", "verdict"], loc="upper center", cellLoc="left", colWidths=[.3, .6, .08])
    tb.auto_set_font_size(False); tb.set_fontsize(8)
    for j in range(3):
        tb[0, j].set_height(.45 / total)
        for i, n in enumerate(nl, 1):
            tb[i, j].set_height((.2 * n + .25) / total)
    return fig
