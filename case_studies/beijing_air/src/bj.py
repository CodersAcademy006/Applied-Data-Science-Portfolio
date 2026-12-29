"""Everything the four notebooks share: loading, the time-ordered splits, the wind-aware neighbour features, the models and the scoring.

The one rule that matters: every feature for the row (station i, hour t) is built from readings at hour t or earlier. The target is PM2.5 at hour t+h.
tests/test_bj.py checks that rule by scrambling the future and seeing that no feature moves.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("BJ_SMOKE") == "1"
OUT_DIR = "/tmp/bj_smoke" if SMOKE else str(ROOT)
SEED = 42

# Approximate positions of the 12 sites (degrees north, east). They are NOT in the dataset: I typed them from public maps of the
# Beijing monitoring network and they can be off by a couple of km. Notebook 01 checks them against the data (H3, H4).
COORD = {"Aotizhongxin": (39.982, 116.397), "Changping": (40.217, 116.230), "Dingling": (40.292, 116.220), "Dongsi": (39.929, 116.417),
         "Guanyuan": (39.929, 116.339), "Gucheng": (39.914, 116.184), "Huairou": (40.328, 116.628), "Nongzhanguan": (39.937, 116.461),
         "Shunyi": (40.127, 116.655), "Tiantan": (39.886, 116.407), "Wanliu": (39.987, 116.287), "Wanshouxigong": (39.878, 116.352)}
STATIONS = sorted(COORD)
COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
H = pd.Timedelta(hours=1)
GAP = pd.Timedelta(days=7)           # empty time between the last training hour and the first scored hour
FOLDS = [("2014-09-01", "2015-02-28 23:00"), ("2015-03-01", "2015-08-31 23:00"), ("2015-09-01", "2016-02-29 23:00")]
EXAM = ("2016-03-01", "2017-02-28 23:00")
HORIZONS = [1, 3, 6, 12, 24]
HAZE, CLEAN = 150.0, 75.0            # ug/m3 on the Chinese index: 150 and up is "heavy pollution", under 75 is "excellent or good"


def knob(full, small):
    return small if SMOKE else full


def load_raw():
    d = pd.read_parquet(DATA / "raw.parquet")
    d["t"] = pd.to_datetime(d[["year", "month", "day", "hour"]])
    return d


def load():
    """Panel of arrays shaped (hours, 12 stations), columns in alphabetical station order."""
    d = load_raw()
    t = pd.date_range(d.t.min(), d.t.max(), freq="h")
    D = {"t": t}
    for c in ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        D[c] = d.pivot(index="t", columns="station", values=c).reindex(index=t, columns=STATIONS).to_numpy(np.float32)
    deg = {k: i * 22.5 for i, k in enumerate(COMPASS)}
    D["WD"] = d.assign(w=d.wd.map(deg)).pivot(index="t", columns="station", values="w").reindex(index=t, columns=STATIONS).to_numpy(np.float32)
    return D


def geometry(perm=None):
    """East and north unit vectors and distance (km) from station i to station j. perm shuffles who sits where (the placebo map)."""
    lat = np.array([COORD[s][0] for s in STATIONS]); lon = np.array([COORD[s][1] for s in STATIONS])
    if perm is not None:
        lat, lon = lat[perm], lon[perm]
    dn = (lat[None, :] - lat[:, None]) * 111.2
    de = (lon[None, :] - lon[:, None]) * 111.2 * np.cos(np.radians(40))
    dist = np.hypot(de, dn); np.fill_diagonal(dist, np.inf)
    return de / dist, dn / dist, dist


PERM = np.array([8, 10, 3, 5, 11, 0, 9, 2, 4, 7, 6, 1])    # fixed shuffle with nobody at their own place (checked in the tests)


def weights(D, mode="up", radius=25.0, perm=None, power=2):
    """Weight (hours, i, j): how much neighbour j counts for target i at each hour.
    wind 'from' direction phi blows from the point at bearing phi toward i. A neighbour is upwind when its bearing from i is near phi.
    mode up: cos(angle)^power where positive; down: the same with the wind turned round (placebo); any: all neighbours equal."""
    ue, un, dist = geometry(perm)
    phi = np.radians(D["WD"]) + (np.pi if mode == "down" else 0.0)
    cos = ue[None] * np.sin(phi)[:, :, None] + un[None] * np.cos(phi)[:, :, None]
    if mode == "any":
        cos = np.ones_like(cos)
    w = np.clip(cos, 0, None) ** power * np.exp(-dist / radius)[None]
    w = np.nan_to_num(w.astype(np.float32), nan=0.0)             # unknown wind direction means no weight
    w[:, np.arange(12), np.arange(12)] = 0
    return w


def wmean(w, L):
    """Weighted mean of L over neighbours, ignoring unknown readings. NaN where no neighbour has weight."""
    ok = np.isfinite(L)[:, None, :]
    ww = w * ok
    den = ww.sum(2)
    num = (ww * np.nan_to_num(L)[:, None, :]).sum(2)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 1e-4, num / den, np.nan).astype(np.float32), den.astype(np.float32)


def lag(a, k):
    out = np.full_like(a, np.nan); out[k:] = a[:-k]; return out


def roll(a, n, fn="mean"):
    return getattr(pd.DataFrame(a).rolling(n, min_periods=max(2, n // 2)), fn)().to_numpy(np.float32)


def base_frame(D):
    """Own-station features, one array per name, all (hours, 12)."""
    L = np.log1p(D["PM2.5"]); F = {"pm": L}
    for k in (1, 2, 3, 6, 12, 24):
        F[f"pm_l{k}"] = lag(L, k)
    F["pm_m6"], F["pm_m24"], F["pm_max6"] = roll(L, 6), roll(L, 24), roll(L, 6, "max")
    for c in ["PM10", "SO2", "NO2", "CO", "O3"]:
        F[c.lower()] = np.log1p(D[c])
    for c in ["TEMP", "PRES", "DEWP", "RAIN", "WSPM"]:
        F[c.lower()] = D[c]
    F["pres_d3"] = D["PRES"] - lag(D["PRES"], 3)
    F["wspm_m6"] = roll(D["WSPM"], 6)
    ph = np.radians(D["WD"]); F["wind_e"] = -D["WSPM"] * np.sin(ph); F["wind_n"] = -D["WSPM"] * np.cos(ph)   # direction the air moves toward
    return F


def neighbour_frame(D, tag, mode, radius=25.0, perm=None, power=2):
    L = np.log1p(D["PM2.5"]); w = weights(D, mode, radius, perm, power)
    m, den = wmean(w, L); m3, _ = wmean(w, L - lag(L, 3))
    return {f"{tag}_mean": m, f"{tag}_trend3": m3, f"{tag}_gap": m - L, f"{tag}_w": den}


def arrival_frame(D, h, tag="arr", mode="up", perm=None, sigma=8.0):
    """Horizon-aware upwind feature: air that is `speed x h` km upwind now will be over the target in h hours, so neighbours near that distance get the weight.
    Beyond about 65 km the network has no station, so for long horizons the weight shrinks and the feature goes unknown."""
    ue, un, dist = geometry(perm)
    phi = np.radians(D["WD"]) + (np.pi if mode == "down" else 0.0)
    cos = ue[None] * np.sin(phi)[:, :, None] + un[None] * np.cos(phi)[:, :, None]
    reach = (D["WSPM"] * 3.6 * h)[:, :, None]                       # km the air travels in h hours
    w = np.clip(cos, 0, None) ** 2 * np.exp(-((dist[None] - reach) ** 2) / (2 * sigma ** 2))
    w = np.nan_to_num(w.astype(np.float32), nan=0.0); w[:, np.arange(12), np.arange(12)] = 0
    L = np.log1p(D["PM2.5"]); m, den = wmean(w, L)
    return {f"{tag}_mean": m, f"{tag}_gap": m - L, f"{tag}_w": den}


def add_arrival(df, D, h):
    """Adds the horizon-specific arrival columns to df in place (call again with another h to replace them)."""
    for tag, mode, perm in (("arr", "up", None), ("arrdn", "down", None), ("arrsh", "up", PERM)):
        for k, v in arrival_frame(D, h, tag, mode, perm).items():
            df[k] = v.reshape(-1)
    return df


def city_frame(D):
    L = np.log1p(D["PM2.5"]); out = np.empty_like(L); sd = np.empty_like(L)
    for i in range(12):
        o = np.delete(L, i, axis=1); out[:, i] = np.nanmean(o, axis=1); sd[:, i] = np.nanstd(o, axis=1)
    return {"city_mean": out, "city_sd": sd, "city_gap": out - L}


def calendar(D):
    t = D["t"]; hr = np.asarray(t.hour); doy = np.asarray(t.dayofyear)
    f = {"hour_s": np.sin(2 * np.pi * hr / 24), "hour_c": np.cos(2 * np.pi * hr / 24), "doy_s": np.sin(2 * np.pi * doy / 365.25), "doy_c": np.cos(2 * np.pi * doy / 365.25), "dow": np.asarray(t.dayofweek)}
    return {k: np.repeat(v[:, None], 12, 1).astype(np.float32) for k, v in f.items()}


def long(F, extra=None):
    """Stack a dict of (hours, 12) arrays into a table with one row per (hour, station)."""
    T = len(next(iter(F.values())))
    df = pd.DataFrame({k: v.reshape(-1) for k, v in F.items()})
    df["ti"] = np.repeat(np.arange(T), 12); df["si"] = np.tile(np.arange(12), T)
    return df


RADIUS, POWER = 25.0, 2          # upwind weight reach (km) and sharpness; notebook 02 section 3 tunes them on the development folds


def build_all(D, radius=None, power=None):
    """One big table with every feature of every variant, so notebooks pick columns by group."""
    radius = RADIUS if radius is None else radius; power = POWER if power is None else power
    F = {}
    F.update(base_frame(D)); F.update(calendar(D)); F.update(city_frame(D))
    F.update(neighbour_frame(D, "up", "up", radius, power=power)); F.update(neighbour_frame(D, "down", "down", radius, power=power))
    F.update(neighbour_frame(D, "shuf", "up", radius, perm=PERM, power=power)); F.update(neighbour_frame(D, "any", "any", radius))
    L = F["pm"]; anchor = np.where(np.isfinite(L), L, np.where(np.isfinite(F["pm_m24"]), F["pm_m24"], np.log1p(55.0)))
    F["anchor"] = anchor.astype(np.float32)       # what "now" is when the reading is missing: the 24-hour average, then log(1 + 55), a typical PM2.5 (the development median)
    df = long(F)
    lat = np.array([COORD[s][0] for s in STATIONS], np.float32); lon = np.array([COORD[s][1] for s in STATIONS], np.float32)
    df["lat"], df["lon"] = lat[df.si], lon[df.si]
    return df


OWN = ["pm", "pm_l1", "pm_l2", "pm_l3", "pm_l6", "pm_l12", "pm_l24", "pm_m6", "pm_m24", "pm_max6", "pm10", "so2", "no2", "co", "o3", "temp", "pres", "dewp",
       "rain", "wspm", "pres_d3", "wspm_m6", "wind_e", "wind_n", "hour_s", "hour_c", "doy_s", "doy_c", "dow", "si", "lat", "lon"]
GROUPS = {"own": OWN, "city": OWN + ["city_mean", "city_sd", "city_gap"],
          "up": OWN + ["up_mean", "up_trend3", "up_gap", "up_w"], "down": OWN + ["down_mean", "down_trend3", "down_gap", "down_w"],
          "shuf": OWN + ["shuf_mean", "shuf_trend3", "shuf_gap", "shuf_w"], "any": OWN + ["any_mean", "any_trend3", "any_gap", "any_w"],
          "city+up": OWN + ["city_mean", "city_sd", "city_gap", "up_mean", "up_trend3", "up_gap", "up_w"]}


for _t in ("arr", "arrdn", "arrsh"):
    GROUPS[_t] = OWN + [f"{_t}_mean", f"{_t}_gap", f"{_t}_w"]
GROUPS["city+arr"] = GROUPS["city"] + ["arr_mean", "arr_gap", "arr_w"]


def target(D, df, h):
    """log1p of PM2.5 at hour t+h for each row, NaN where unknown or past the end."""
    L = np.log1p(D["PM2.5"]); y = np.full_like(L, np.nan); y[:-h] = L[h:]
    return y.reshape(-1)


def masks(D, df, h, val, stride=1, train_to=None):
    """Row masks. Train: hours up to val_start - 7 days (so target hours stay clear of the validation block), every `stride`-th hour, hour 24 onward."""
    t = D["t"].values[df.ti.values]
    v0, v1 = np.datetime64(pd.Timestamp(val[0])), np.datetime64(pd.Timestamp(val[1]))
    tr_end = v0 - np.timedelta64(7, "D") if train_to is None else np.datetime64(pd.Timestamp(train_to))
    tr = (t <= tr_end) & (df.ti.values >= 24) & (df.ti.values % stride == 0)
    va = (t >= v0) & (t <= v1 - np.timedelta64(h, "h"))
    return tr, va


def lgbm(n=150, leaves=15, lr=0.08, seed=SEED, **kw):
    import lightgbm as lgb
    return lgb.LGBMRegressor(n_estimators=n, num_leaves=leaves, learning_rate=lr, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                             max_bin=63, n_jobs=1, random_state=seed, verbose=-1, **kw)


def score(y_log, p_log):
    """MAE and RMSE in ug/m3 (undo the log) and the mean of absolute errors on the log scale."""
    y, p = np.expm1(y_log), np.expm1(np.clip(p_log, 0, None))
    return {"mae": float(np.mean(np.abs(y - p))), "rmse": float(np.sqrt(np.mean((y - p) ** 2))), "mae_log": float(np.mean(np.abs(y_log - p_log)))}


def fit_predict(df, D, h, cols, val, stride=3, train_to=None, model=None):
    y = target(D, df, h); tr, va = masks(D, df, h, val, stride, train_to)
    trk = tr & np.isfinite(y); vak = va & np.isfinite(y)
    m = model or lgbm()
    a = df.anchor.values                      # the model learns the CHANGE from the current level; this is what makes 1-hour forecasts competitive
    m.fit(df.loc[trk, cols].to_numpy(np.float32), y[trk] - a[trk])
    p = a[vak] + m.predict(df.loc[vak, cols].to_numpy(np.float32))
    return m, vak, y[vak], p


def day_bootstrap(day_ids, err_a, err_b=None, n=300, seed=SEED):
    """Resample whole days with replacement (hours of one day stay together) and return the mean error (or the mean of a minus b) of each resample."""
    rng = np.random.default_rng(seed)
    u, inv = np.unique(day_ids, return_inverse=True)
    sa = np.bincount(inv, err_a, len(u)); cnt = np.bincount(inv, minlength=len(u))
    sb = np.bincount(inv, err_b, len(u)) if err_b is not None else None
    out = []
    for _ in range(n):
        k = rng.integers(0, len(u), len(u))
        a = sa[k].sum() / cnt[k].sum()
        out.append(a - (sb[k].sum() / cnt[k].sum()) if sb is not None else a)
    return np.array(out)


def surge_label(D, ahead=6):
    """1 when PM2.5 is under 75 now (clean) and reaches 150 or more within the next `ahead` hours, 0 when it stays under 150, NaN when not clean now or unknown."""
    P = D["PM2.5"]; T = len(P)
    fut = np.full_like(P, np.nan)
    for k in range(1, ahead + 1):
        sh = np.full_like(P, np.nan); sh[:-k] = P[k:]
        fut = np.fmax(fut, sh)                                     # nanmax across shifts: unknown hours are skipped
    y = np.where(fut >= HAZE, 1.0, 0.0).astype(np.float32)
    y[~np.isfinite(fut)] = np.nan
    y[~(P < CLEAN)] = np.nan
    return y


def station_groups(D):
    """Stations whose wind-speed series are identical share one weather station (the file matched each site to its nearest weather station)."""
    g, seen = {}, []
    for i, s in enumerate(STATIONS):
        for j in seen:
            if np.array_equal(D["WSPM"][:, i], D["WSPM"][:, j], equal_nan=True):
                g[s] = g[STATIONS[j]]; break
        else:
            g[s] = len(set(g.values())); seen.append(i)
    return g
