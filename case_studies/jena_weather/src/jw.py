"""Helpers for the Jena weather study: loading and cleaning, hourly table, climatology, simple rules, models, scores.
Everything that touches time order lives here so tests can check it."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_DIR = ROOT
SMOKE = bool(int(__import__("os").environ.get("JW_SMOKE", "0")))

NAMES = ["p", "T", "Tpot", "Tdew", "rh", "VPmax", "VPact", "VPdef", "sh", "H2OC", "rho", "wv", "maxwv", "wd",
         "rain", "raining", "SWDR", "PAR", "maxPAR", "Tlog", "CO2"]
LONG = {"p": "air pressure (mbar)", "T": "air temperature (C)", "Tpot": "potential temperature (K)", "Tdew": "dew point (C)",
        "rh": "relative humidity (%)", "VPmax": "saturation vapour pressure (mbar)", "VPact": "actual vapour pressure (mbar)",
        "VPdef": "vapour pressure deficit (mbar)", "sh": "specific humidity (g/kg)", "H2OC": "water vapour concentration (mmol/mol)",
        "rho": "air density (g/m3)", "wv": "wind speed (m/s)", "maxwv": "strongest gust (m/s)", "wd": "wind direction (degrees)",
        "rain": "rain (mm per 10 min)", "raining": "seconds of rain (per 10 min)", "SWDR": "sunlight, shortwave radiation (W/m2)",
        "PAR": "photosynthetic light (umol/m2/s)", "maxPAR": "strongest PAR (umol/m2/s)", "Tlog": "logger temperature (C)", "CO2": "carbon dioxide (ppm)"}
VARS = ["T", "p", "rh", "sh", "wv", "SWDR"]               # the six variables that get a forecast
HORIZONS = [1, 3, 6, 12, 24, 48, 72, 120, 168]            # hours ahead
GAP = 168                                                 # training rows end this many hours before a test period starts
SEALED_START = pd.Timestamp("2023-05-25")                 # the last 12 months are opened once, in notebook 04
FOLDS = {"A": ("2020-05-25", "2021-05-25"), "B": ("2021-05-25", "2022-05-25"), "C": ("2022-05-25", "2023-05-25")}
SEASONS = ["DJF", "MAM", "JJA", "SON"]
SEASON_OF = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}
LGB = dict(n_estimators=120, learning_rate=0.07, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
           colsample_bytree=0.8, reg_lambda=1.0, n_jobs=1, verbose=-1, max_bin=63, random_state=0)


# ---------------------------------------------------------------- loading and cleaning
def load_raw():
    d = pd.read_parquet(DATA / "raw.parquet")
    d.columns = ["id_series", "date"] + NAMES + ["time_step"]
    d["date"] = pd.to_datetime(d["date"])
    return d


def audit_counts(raw):
    """Counts used in notebook 00: repeated timestamps, leftover -9999 codes, all-missing rows."""
    v = raw[NAMES]
    return {"rows": int(len(raw)), "repeated timestamps": int(raw.date.duplicated().sum()),
            "leftover -9999 codes": {c: int((v[c] <= -9990).sum()) for c in NAMES if (v[c] <= -9990).any()},
            "all-missing rows": int(v.mask(v <= -9990).isna().all(axis=1).sum())}


def clean(raw):
    """Drop repeated timestamps (keep the first), turn leftover -9999 codes into NaN, index by time."""
    d = raw.drop_duplicates("date", keep="first").set_index("date")[NAMES].astype(float)
    return d.mask(d <= -9990)


def hourly(c, min_count=4):
    """Hourly table from the 10-minute table. Means for most columns, sums for rain, max for gusts, wind as east/north parts
    (a plain mean of degrees breaks at 359 versus 1). An hour with fewer than min_count of 6 readings becomes NaN."""
    rad = np.deg2rad(c["wd"])
    x = c[[n for n in NAMES if n not in ("wd", "maxwv", "rain", "raining")]].copy()
    x["u"] = -c["wv"] * np.sin(rad); x["v"] = -c["wv"] * np.cos(rad)       # east and north wind parts (wind blowing towards)
    g = x.resample("1h")
    H = g.mean()
    H["maxwv"] = c["maxwv"].resample("1h").max()
    H["rain"] = c["rain"].resample("1h").sum(min_count=1); H["raining"] = c["raining"].resample("1h").sum(min_count=1)
    cnt = c["T"].resample("1h").count()
    H = H.mask(cnt < min_count)
    return H


def load(rebuild=False):
    f = DATA / "hourly.parquet"
    if f.exists() and not rebuild:
        return pd.read_parquet(f)
    H = hourly(clean(load_raw()))
    H.to_parquet(f); return H


# ---------------------------------------------------------------- climatology (the calendar-only rule)
def _design(idx):
    hod = np.asarray(idx.hour) + 0.5
    y = (np.asarray(idx.dayofyear) - 1 + hod / 24) / 365.2425
    D = [np.ones(len(idx))] + [f(2 * np.pi * k * hod / 24) for k in (1, 2, 3) for f in (np.sin, np.cos)]
    A = [np.ones(len(idx))] + [f(2 * np.pi * k * y) for k in (1, 2) for f in (np.sin, np.cos)]
    return np.column_stack([d * a for d in D for a in A])      # 7 x 5 = 35 columns


class Clim:
    """Mean for each hour of day and day of year, as smooth waves (3 daily x 2 yearly harmonics, with their products),
    fitted by least squares on the training rows only. SWDR is clipped at zero because sunlight cannot be negative."""
    def __init__(self, H, train_mask, vars=VARS):
        X = _design(H.index); self.beta = {}
        for v in vars:
            m = train_mask & H[v].notna().values
            self.beta[v] = np.linalg.lstsq(X[m], H[v].values[m], rcond=None)[0]

    def at(self, idx):
        X = _design(idx)
        out = {v: X @ b for v, b in self.beta.items()}
        if "SWDR" in out: out["SWDR"] = np.clip(out["SWDR"], 0, None)
        return pd.DataFrame(out, index=idx)


# ---------------------------------------------------------------- features
def base_features(H):
    """Everything known at the end of hour t, built from hours t and earlier only (differences look backwards)."""
    B = pd.DataFrame(index=H.index)
    for v in VARS:
        B[v] = H[v]
        for k in (1, 3, 6, 24):
            B[f"{v}_d{k}"] = H[v] - H[v].shift(k)
    B["u"], B["v"], B["rain1h"], B["gust"] = H["u"], H["v"], H["rain"], H["maxwv"]
    hod = np.asarray(H.index.hour) + 0.5; y = (np.asarray(H.index.dayofyear) - 1) / 365.2425
    B["hod_s"], B["hod_c"] = np.sin(2 * np.pi * hod / 24), np.cos(2 * np.pi * hod / 24)
    B["doy_s"], B["doy_c"] = np.sin(2 * np.pi * y), np.cos(2 * np.pi * y)
    return B


class Setup:
    """One test period: a climatology fitted only on rows older than the period minus the gap, plus helpers to build cells."""
    def __init__(self, H, B, start, end, refresh=True):
        self.H, self.B = H, B
        self.start, self.end = pd.Timestamp(start), pd.Timestamp(end)
        self.fit_end = self.start - pd.Timedelta(hours=GAP)
        self.train_ok = H.index < self.fit_end                              # origins allowed in training
        self.test_ok = (H.index >= self.start) & (H.index < self.end)
        self.clim = Clim(H, self.train_ok)
        self.CL = self.clim.at(H.index)
        # "refresh": the calendar average is fitted on all training years, so it runs cold when the climate has warmed.
        # Shift it by the average anomaly of the last 365 days of training (sunlight is exactly 0 at night, so it is left alone).
        self.offset = {}
        if refresh:
            m = self.train_ok & (H.index >= self.fit_end - pd.Timedelta(days=365))
            for v in VARS:
                if v == "SWDR": continue
                ok = m & H[v].notna().values
                self.offset[v] = float(np.mean(H[v].values[ok] - self.CL[v].values[ok])); self.CL[v] = self.CL[v] + self.offset[v]
        self.valid = B.notna().all(axis=1).values

    def cell(self, var, h):
        """Arrays for one variable and horizon: target, the three rules, the feature frame, and masks."""
        H, CL = self.H, self.CL
        x, y = H[var].values, H[var].shift(-h).values
        c_t, c_h = CL[var].values, CL[var].shift(-h).values
        ok = self.valid & np.isfinite(y) & np.isfinite(c_h)
        tr = ok & self.train_ok
        a_tr, a_fut = (x - c_t)[tr], (y - c_h)[tr]
        rho = float((a_tr * a_fut).sum() / (a_tr ** 2).sum())
        X = self.B.copy()
        for v in VARS: X["a_" + v] = H[v].values - CL[v].values
        X["clim_target"] = c_h
        rules = {"persistence": x, "climatology": c_h, "damped": c_h + rho * (x - c_t)}
        return dict(var=var, h=h, y=y, rules=rules, X=X, train=tr, test=ok & self.test_ok, rho=rho)


def fit_predict(kind, X_tr, r_tr, X_te, params=None, seed=0):
    """Learn the gap between the damped rule and the truth, return the predicted gap for the test rows."""
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        m = make_pipeline(StandardScaler(), Ridge(alpha=30.0)).fit(X_tr, r_tr)
        return m.predict(X_te), m
    import lightgbm as lgb
    p = dict(LGB, random_state=seed); p.update(params or {})
    m = lgb.LGBMRegressor(**p).fit(X_tr, r_tr)
    return m.predict(X_te), m


def run_cell(S, var, h, kinds=("ridge", "lgbm"), n_train=20000, seed=0, params=None, keep_models=False, cols=None, train_years=None):
    """All rules and models for one variable, horizon and test period. Returns a frame indexed by origin time."""
    c = S.cell(var, h)
    rng = np.random.default_rng(seed)
    trm = c["train"] if train_years is None else c["train"] & (S.H.index >= S.fit_end - pd.Timedelta(days=365.25 * train_years))
    tr_idx = np.flatnonzero(trm)
    if len(tr_idx) > n_train: tr_idx = np.sort(rng.choice(tr_idx, n_train, replace=False))
    te_idx = np.flatnonzero(c["test"])
    cols = list(c["X"].columns) if cols is None else list(cols)
    resid = c["y"] - c["rules"]["damped"]
    out = pd.DataFrame({"y": c["y"][te_idx], **{k: v[te_idx] for k, v in c["rules"].items()}}, index=S.H.index[te_idx])
    models = {}
    for k in kinds:
        pr, m = fit_predict(k, c["X"].iloc[tr_idx][cols], resid[tr_idx], c["X"].iloc[te_idx][cols], params, seed)
        out[k] = c["rules"]["damped"][te_idx] + pr
        if var == "SWDR": out[k] = out[k].clip(lower=0)
        models[k] = m
    out["season"] = [SEASON_OF[m] for m in out.index.month]
    out.attrs.update(rho=c["rho"], n_train=len(tr_idx))
    return (out, models, c, tr_idx, te_idx) if keep_models else out


# ---------------------------------------------------------------- scores
def mae(e): return float(np.mean(np.abs(e)))


def score_rows(df, fold, var, h, cols):
    """One row per season (and one for the whole year) with the average miss of each forecast column."""
    rows = []
    for s in ["all"] + SEASONS:
        d = df if s == "all" else df[df.season == s]
        rows.append(dict(fold=fold, var=var, h=h, season=s, n=len(d), **{"mae_" + c: float(np.mean(np.abs(d["y"] - d[c]))) for c in cols}))
    return rows


def skill_table(T, model, ref, by=("var", "h", "season")):
    """Skill from a table of average misses, averaging the misses over folds first."""
    g = T.groupby(list(by))[["mae_" + model, "mae_" + ref]].mean()
    return (1 - g["mae_" + model] / g["mae_" + ref]).rename("skill")


def skill(df, model, ref):
    """1 minus the ratio of average misses; 0 means no better than the reference, 1 means perfect."""
    return 1 - np.mean(np.abs(df["y"] - df[model])) / np.mean(np.abs(df["y"] - df[ref]))


def day_bootstrap(df, model, ref, B=1000, seed=0):
    """95% range for the skill by resampling whole days (hours of one day are not independent)."""
    day = pd.factorize(df.index.normalize())[0]; nd = day.max() + 1
    a = np.bincount(day, np.abs(df["y"] - df[model]).values, nd); b = np.bincount(day, np.abs(df["y"] - df[ref]).values, nd)
    rng = np.random.default_rng(seed); ix = rng.integers(0, nd, (B, nd))
    s = 1 - a[ix].sum(1) / b[ix].sum(1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def predictability_horizon(gain_by_h, threshold=0.05):
    """Longest horizon (hours) at which the model still beats the best simple rule by at least `threshold`; 0 if it never does."""
    ok = [h for h, g in gain_by_h.items() if g >= threshold]
    return max(ok) if ok else 0


def save_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1, default=float))
