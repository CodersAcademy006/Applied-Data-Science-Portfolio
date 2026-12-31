"""Shared code: loading, gap bookkeeping, the hide-and-fill test, fill rules, city rankings and the lockdown comparison."""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)  # means of all-empty slices are expected here

ROOT = Path(__file__).resolve().parents[1]
DATA, REPORTS = ROOT / "data", ROOT / "reports"
EXAM_START = pd.Timestamp("2020-01-01")
LOCK = pd.Timestamp("2020-03-25")
WINDOW = ((3, 25), (5, 31))          # the lockdown window used in every year
MAX_BLOCK = 60                       # longest artificial gap, in days
POLS = ["PM2.5", "PM10", "NO2", "CO", "SO2", "O3"]


def load():
    st = pd.read_csv(DATA / "stations.csv")
    sd = pd.read_csv(DATA / "station_day.csv", parse_dates=["Date"]).merge(st[["StationId", "City"]], on="StationId", how="left")
    cd = pd.read_csv(DATA / "city_day.csv", parse_dates=["Date"])
    return st, sd, cd


def wide(sd, pol="PM2.5"):
    """Days x stations table. Also returns `alive`: True from a station's first row to its last row."""
    days = pd.date_range(sd.Date.min(), sd.Date.max())
    w = sd.pivot(index="Date", columns="StationId", values=pol).reindex(days)
    alive = sd.assign(one=1).pivot(index="Date", columns="StationId", values="one").reindex(days).notna()
    city = sd.groupby("StationId").City.first().reindex(w.columns)
    return w, alive, city


def runs(missing):
    """Lengths and start positions of runs of True in a 1-D boolean array."""
    m = np.r_[False, np.asarray(missing, bool), False].astype(np.int8)
    d = np.diff(m)
    start = np.flatnonzero(d == 1)
    return start, np.flatnonzero(d == -1) - start


def gap_table(w, alive):
    out = []
    for s in w.columns:
        miss = (w[s].isna() & alive[s]).to_numpy()
        for a, n in zip(*runs(miss)):
            out.append((s, w.index[a], int(n)))
    return pd.DataFrame(out, columns=["StationId", "start", "length"])


def make_mask(w, lengths, lo, hi, frac=0.12, seed=0, single=False):
    """Hide observed readings between lo and hi in blocks whose lengths copy the real gaps (or single days)."""
    rng = np.random.default_rng(seed)
    obs = w.notna().to_numpy() & ((w.index >= lo) & (w.index <= hi))[:, None]
    hide = np.zeros_like(obs)
    lengths = np.minimum(np.asarray(lengths), MAX_BLOCK)
    for j in range(obs.shape[1]):
        idx = np.flatnonzero(obs[:, j])
        if len(idx) < 30:
            continue
        want, got, tries = int(frac * len(idx)), 0, 0
        while got < want and tries < 400:
            tries += 1
            n = 1 if single else int(rng.choice(lengths))
            a = int(rng.choice(idx))
            cells = a + np.flatnonzero(obs[a:a + n, j] & ~hide[a:a + n, j])
            hide[cells, j] = True
            got += len(cells)
    return hide


def features(w, alive, city, hide=None, clim_until=EXAM_START):
    """One table of clues for every (day, station) cell that is hidden or really missing.

    Everything is built from the table after hiding, so a hidden reading can never help fill itself.
    The station month averages use only days before `clim_until`.
    """
    v = w.to_numpy(float).copy()
    if hide is not None:
        v[hide] = np.nan
    target = hide if hide is not None else (np.isnan(v) & alive.to_numpy())
    L = np.log1p(v)
    T, S = L.shape
    have = ~np.isnan(L)
    zero = np.where(have, L, 0.0)
    codes = pd.factorize(city.to_numpy())[0]
    other = np.full((T, S), np.nan)
    n_other = np.zeros((T, S))
    for c in np.unique(codes):
        cols = np.flatnonzero(codes == c)
        tot, cnt = zero[:, cols].sum(1), have[:, cols].sum(1)
        for j in cols:
            k = cnt - have[:, j]
            n_other[:, j] = k
            other[:, j] = np.where(k > 0, (tot - zero[:, j]) / np.maximum(k, 1), np.nan)
    nat_k = have.sum(1)[:, None] - have
    national = (zero.sum(1)[:, None] - zero) / np.maximum(nat_k, 1)
    # how this station usually sits against its city, looking 45 days each way
    off = pd.DataFrame(L - other).rolling(91, center=True, min_periods=5).mean().to_numpy()
    off_all = np.nanmean(L - other, axis=0)
    off = np.where(np.isnan(off), off_all[None, :], off)
    days = np.arange(T)[:, None]
    seen = np.where(have, days, np.nan)
    prev_day = pd.DataFrame(seen).ffill().to_numpy()
    next_day = pd.DataFrame(seen).bfill().to_numpy()
    prev = pd.DataFrame(L).ffill().to_numpy()
    nxt = pd.DataFrame(L).bfill().to_numpy()
    interp = pd.DataFrame(L).interpolate(limit_area="inside").to_numpy()
    interp = np.where(np.isnan(interp), np.where(np.isnan(prev), nxt, prev), interp)
    past = w.index < clim_until
    month = w.index.month.to_numpy()
    mmean = np.full((12, S), np.nan)
    smean = np.nanmean(np.where(past[:, None], L, np.nan), axis=0)
    for m in range(1, 13):
        mmean[m - 1] = np.nanmean(np.where((past & (month == m))[:, None], L, np.nan), axis=0)
    national_m = np.array([np.nanmean(L[past & (month == m)]) for m in range(1, 13)])
    clim = mmean[month - 1]
    clim = np.where(np.isnan(clim), smean[None, :], clim)
    clim = np.where(np.isnan(clim), national_m[month - 1][:, None], clim)
    r, c = np.nonzero(target)
    doy = w.index.dayofyear.to_numpy()[r]
    X = pd.DataFrame({
        "city_today": other[r, c], "n_city": n_other[r, c], "offset": off[r, c],
        "city_plus_offset": other[r, c] + off[r, c], "national_today": national[r, c],
        "prev": prev[r, c], "next": nxt[r, c], "days_since": r - prev_day[r, c], "days_until": next_day[r, c] - r,
        "interp": interp[r, c], "station_month": clim[r, c],
        "doy_sin": np.sin(2 * np.pi * doy / 365.25), "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "weekday": w.index.dayofweek.to_numpy()[r],
    })
    meta = pd.DataFrame({"r": r, "c": c, "Date": w.index[r], "StationId": w.columns[c], "City": city.to_numpy()[c]})
    meta["y"] = np.log1p(w.to_numpy(float)[r, c])
    if hide is not None:
        length = np.zeros((T, S), int)
        for j in range(S):
            for a, n in zip(*runs(hide[:, j])):
                length[a:a + n, j] = n
        meta["gap"] = length[r, c]
    return X, meta


FEATURES = ["city_today", "n_city", "offset", "city_plus_offset", "national_today", "prev", "next", "days_since",
            "days_until", "interp", "station_month", "doy_sin", "doy_cos", "weekday"]


def rule_predictions(X):
    """Simple fill rules, all on the log scale. Each falls back to the station month average when it has nothing."""
    f = X["station_month"]
    return {
        "station month average": f,
        "last value carried forward": X["prev"].fillna(f),
        "straight line across gap": X["interp"].fillna(f),
        "city average today": X["city_today"].fillna(f),
        "city average plus station habit": X["city_plus_offset"].fillna(X["city_today"]).fillna(X["interp"]).fillna(f),
    }


def mae(y_log, p_log):
    return float(np.mean(np.abs(np.expm1(np.asarray(y_log)) - np.expm1(np.asarray(p_log)))))


def fit_hgb(X, y, **kw):
    from sklearn.ensemble import HistGradientBoostingRegressor
    p = dict(loss="absolute_error", max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40,
             l2_regularization=1.0, random_state=0, early_stopping=False)
    p.update(kw)
    return HistGradientBoostingRegressor(**p).fit(X, y)


def training_rows(w, alive, city, lengths, lo, hi, seeds=(1, 2, 3), single=False):
    """Stack several random hide-and-fill rounds so the model sees many different gaps."""
    parts = [features(w.loc[:hi], alive.loc[:hi], city, make_mask(w.loc[:hi], lengths, lo, hi, seed=s, single=single),
                      clim_until=hi + pd.Timedelta(days=1)) for s in seeds]
    return pd.concat([p[0] for p in parts], ignore_index=True), pd.concat([p[1] for p in parts], ignore_index=True)


def boot_ci(values, groups, n=1000, seed=0, q=(2.5, 97.5)):
    """Range for a mean, redrawing whole groups (stations)."""
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"v": values, "g": groups}).groupby("g").v.agg(["sum", "count"]).to_numpy()
    pick = rng.integers(0, len(g), (n, len(g)))
    means = g[pick, 0].sum(1) / g[pick, 1].sum(1)
    return tuple(float(x) for x in np.percentile(means, q))


# ---------------------------------------------------------------- city values and rankings
def pooled(w, city, mask=None):
    """Mean of every station-day in a city."""
    x = w if mask is None else w.where(mask)
    s = x.sum().groupby(city).sum() / x.count().groupby(city).sum()
    return s.dropna()


def city_rules(w, alive, city, cd, filled=None, year=2019):
    """City PM2.5 under several reasonable ways of treating the holes. Returns a cities x rules table."""
    y = w.loc[str(year)]
    ndays = len(y)
    cy = cd[cd.Date.dt.year == year]
    cover = y.count() / ndays
    since = w.apply(pd.Series.first_valid_index)
    old = since <= pd.Timestamp(f"{year - 2}-12-31")
    cyg = cy.groupby("City")["PM2.5"]
    out = {
        "city file, all years mixed": cd.groupby("City")["PM2.5"].mean(),
        "city file, one year": cyg.mean(),
        "city file, median day": cyg.median(),
        "city file, 75% of days needed": cyg.mean()[cyg.count() >= 0.75 * ndays],
        "all station-days": pooled(y, city),
        "each station counts once": y.mean().groupby(city).mean(),
        "stations with 75% of days": y.loc[:, cover >= 0.75].mean().groupby(city).mean(),
        "stations open two years earlier": y.loc[:, old.to_numpy()].mean().groupby(city).mean(),
        "each month counts once": y.groupby(y.index.month).mean().mean().groupby(city).mean(),
    }
    daily = y.T.groupby(city).mean().T
    keep = daily.columns[daily.count() >= 0.75 * ndays]
    out["only days all cities reported"] = daily[keep].dropna().mean()
    if filled is not None:
        out["holes filled by model"] = pooled(filled.loc[str(year)], city, alive.loc[str(year)])
    cities = pooled(y, city).index
    return pd.DataFrame(out).reindex(cities)


def window(year, start=WINDOW[0], end=WINDOW[1]):
    return slice(pd.Timestamp(year, *start), pd.Timestamp(year, *end))


def lockdown_specs(w, city, cd, filled=None, alive=None, pol="PM2.5"):
    """Percent change in the lockdown window of 2020 under many defensible choices. One row per (city, choice set)."""
    rows = []
    pre = ((1, 1), (3, 24))
    sources = ["city file", "all station-days", "each station once", "same stations both years"]
    if filled is not None:
        sources.append("same stations, holes filled")
    cdw = cd.pivot(index="Date", columns="City", values=pol).reindex(w.index)
    cities_of = pd.Series(cdw.columns, index=cdw.columns)

    def period(source, years, span, stat, cover):
        idx = np.zeros(len(w), bool)
        for yr in years:
            s = window(yr, *span)
            idx |= (w.index >= s.start) & (w.index <= s.stop)
        if source == "city file":
            x = cdw[idx]
            ok = x.count() >= max(1, cover * len(x))
            return getattr(x, stat)()[ok]
        x = (filled if source == "same stations, holes filled" else w)[idx]
        raw = w[idx]
        ok = raw.count() >= max(1, cover * len(raw))
        if source == "same stations, holes filled":
            x = x.where(alive[idx])
        x = x.loc[:, ok]
        if source == "all station-days":
            long = x.T.groupby(city[x.columns]).apply(lambda g: getattr(np, "nan" + stat)(g.to_numpy()))
            return long.dropna()
        return getattr(x, stat)().groupby(city[x.columns]).mean().dropna()

    for source in sources:
        for stat in ["mean", "median"]:
            for cover in [0.0, 0.5, 0.75]:
                for base_name, years in [("2019", [2019]), ("2018 and 2019", [2018, 2019]), ("2019, adjusted for Jan to Mar", [2019])]:
                    matched = source.startswith("same")
                    adj = base_name.endswith("Mar")
                    spans = [WINDOW] + ([pre] if adj else [])
                    if matched:
                        need = [window(yr, *sp) for sp in spans for yr in years + [2020]]
                        ok = pd.Series(True, index=w.columns)
                        for s in need:
                            ok &= w.loc[s].count() >= max(1, cover * len(w.loc[s]))
                        cols = ok[ok].index
                        a_ = w.columns.isin(cols)

                        def get(yrs, span):
                            idx = np.zeros(len(w), bool)
                            for yr in yrs:
                                one = window(yr, *span)
                                idx |= (w.index >= one.start) & (w.index <= one.stop)
                            x = (filled if source.endswith("filled") else w)[idx].loc[:, a_]
                            if source.endswith("filled"):
                                x = x.where(alive[idx].loc[:, a_])
                            return getattr(x, stat)().groupby(city[x.columns]).mean().dropna()
                    else:
                        def get(yrs, span):
                            return period(source, yrs, span, stat, cover)
                    ratio = get([2020], WINDOW) / get(years, WINDOW)
                    if adj:
                        ratio = ratio / (get([2020], pre) / get(years, pre))
                    for c, v in ratio.dropna().items():
                        rows.append((c, source, stat, cover, base_name, 100 * (v - 1)))
    return pd.DataFrame(rows, columns=["City", "source", "statistic", "coverage", "baseline", "change"])
