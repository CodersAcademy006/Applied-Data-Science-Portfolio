"""Data, split, feature and scoring helpers for the HCAHPS study. Notebooks import this; tests check it."""
import os
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent.parent
PARQUET = HERE / "data" / "hospital_year.parquet"
SMOKE = bool(os.environ.get("HC_SAMPLE"))  # smoke run: keep every 4th hospital (still the real file)
SEALED_SHARE, SEED = 0.20, 42
EXAM_YEAR = 2020
CLEAN_TRAIN_YEARS = [2016, 2017, 2018]  # survey windows that do not overlap the 2020 window (see notebook 1)
CMS_COLS = {"mortality": "Mortality national comparison", "safety": "Safety of care national comparison",
            "readmit": "Readmission national comparison", "effective": "Effectiveness of care national comparison",
            "timely": "Timeliness of care national comparison", "imaging": "Efficient use of medical imaging national comparison"}
ITEMS = {"nurses": "H_COMP_1_A_P", "doctors": "H_COMP_2_A_P", "responsiveness": "H_COMP_3_A_P", "pain": "H_COMP_4_A_P",
         "medicines": "H_COMP_5_A_P", "discharge": "H_COMP_6_Y_P", "care_transition": "H_COMP_7_SA",
         "clean": "H_CLEAN_HSP_A_P", "quiet": "H_QUIET_HSP_A_P"}
CAT = ["htype", "own", "state"]
NUM = ["er", "ehr", "log_n", "resp"] + list(CMS_COLS)
PLACE = ["state_mean", "zip3_mean"]
STRUCT = ["htype", "own", "er", "ehr"]
SIZE = ["log_n", "resp"]
CLIN = list(CMS_COLS)


def load():
    d = pd.read_parquet(PARQUET)
    r = {"Facility ID": "fid", "Facility Name": "name", "State": "state", "ZIP Code": "zip", "County Name": "county", "Year": "year",
         "Start Date": "start", "End Date": "end", "Hospital Type": "htype", "Hospital Ownership": "own",
         "Number of Completed Surveys": "n", "Survey Response Rate Percent": "resp", "H_HSP_RATING_9_10": "top",
         "H_HSP_RATING_0_6": "low", "H_HSP_RATING_7_8": "mid", "H_HSP_RATING_LINEAR_SCORE": "lin", "H_STAR_RATING": "star",
         "H_RECMND_DY": "recommend"}
    d = d.rename(columns=r)
    for k, v in ITEMS.items():
        d[k] = d[v]
    for k, v in CMS_COLS.items():
        d[k] = d[v].str.lower().map({"above the national average": 1, "same as the national average": 0, "below the national average": -1})
    d["er"] = (d["Emergency Services"] == "Yes").astype(float)
    d["ehr"] = (d["Meets criteria for promoting interoperability of EHRs"] == "Y").astype(float)
    d["htype"] = d["htype"].replace({"Acute Care - Department of Defense": "Acute Care Hospitals"})
    d["own_group"] = d["own"].map(lambda s: "Government" if s.startswith("Government") or s == "Tribal" else
                                  "Non-profit" if s.startswith("Voluntary") else "For-profit")
    # A few rows have a score but a masked survey count. Fill the count from the same hospital's other years (its own size, never its scores).
    d["n_was_missing"] = d["n"].isna() & d["top"].notna()
    d["n"] = d["n"].fillna(d.groupby("fid")["n"].transform("median"))
    d["log_n"] = np.log(d["n"])
    d["zip3"] = d["zip"].str[:3]
    d["start"] = pd.to_datetime(d["start"], format="%m/%d/%Y"); d["end"] = pd.to_datetime(d["end"], format="%m/%d/%Y")
    d["has_target"] = d["top"].notna()
    keep = ["fid", "name", "state", "zip", "zip3", "county", "year", "start", "end", "htype", "own", "own_group", "n", "log_n", "resp",
            "top", "mid", "low", "lin", "star", "recommend", "has_target", "n_was_missing", "er", "ehr"] + list(ITEMS) + list(CMS_COLS)
    d = d[keep].copy()
    for c in ["htype", "own", "own_group", "state"]:
        d[c] = d[c].astype("category")
    if SMOKE:
        ids = np.sort(d.fid.unique())[::4]; d = d[d.fid.isin(ids)].copy()
    return d.reset_index(drop=True)


def sealed_ids(d):
    ids = np.sort(d.fid.unique()); rs = np.random.RandomState(SEED)
    return set(ids[rs.permutation(len(ids))[: int(len(ids) * SEALED_SHARE)]])


def split(d):
    """dev = development hospitals, years up to 2019. sealed = the 20% sealed hospitals, years up to 2019 (opened only for history in notebook 3).
    exam = every hospital in 2020 (opened only in notebook 3)."""
    s = sealed_ids(d); sealed_h = d.fid.isin(s)
    return d[~sealed_h & (d.year < EXAM_YEAR)].copy(), d[sealed_h & (d.year < EXAM_YEAR)].copy(), d[d.year == EXAM_YEAR].copy()


# ---------- place encoding without peeking ----------
class PlaceEnc:
    """Average top-box score of the OTHER hospitals in the same state and the same 3-digit ZIP area, shrunk to the parent group.
    Fitted on training hospitals only. A training hospital's own score is left out of its own value, so the feature cannot leak the answer."""
    def __init__(self, k=5):
        self.k = k

    def fit(self, tr):
        h = tr.dropna(subset=["top"]).groupby("fid").agg(y=("top", "mean"), state=("state", "first"), zip3=("zip3", "first"))
        self.h = h; self.g_sum, self.g_cnt = h.y.sum(), len(h)
        self.s_sum, self.s_cnt = h.groupby("state", observed=True).y.sum(), h.groupby("state", observed=True).y.size()
        self.z_sum, self.z_cnt = h.groupby("zip3").y.sum(), h.groupby("zip3").y.size()
        return self

    def transform(self, d):
        own = self.h.y.reindex(d.fid.values).values; has = ~np.isnan(own); o = np.where(has, own, 0.0); oc = has.astype(float)
        ss = self.s_sum.reindex(d.state.values).fillna(0).values - o; sc = self.s_cnt.reindex(d.state.values).fillna(0).values - oc
        zs = self.z_sum.reindex(d.zip3.values).fillna(0).values - o; zc = self.z_cnt.reindex(d.zip3.values).fillna(0).values - oc
        g = (self.g_sum - o) / (self.g_cnt - oc)  # global average without the hospital itself
        sm = (ss + self.k * g) / (sc + self.k)
        zm = (zs + self.k * sm) / (zc + self.k)
        return pd.DataFrame({"state_mean": sm, "zip3_mean": zm}, index=d.index)


def place_train(tr, k=5, inner=5, seed=0):
    """Place features for the TRAINING rows, built out-of-fold: each hospital's value comes from hospitals in the other inner folds only.
    (Leaving out just one hospital is a known trap: the leave-one-out average moves opposite to the hospital's own score and a tree model can read the answer from it.)"""
    f = fold_of(tr.fid.unique(), inner, seed); fo = tr.fid.map(f).values; out = pd.DataFrame(index=tr.index, columns=PLACE, dtype=float)
    for i in range(inner):
        m = fo == i; out.loc[m] = PlaceEnc(k).fit(tr[~m]).transform(tr[m]).values
    return out


def history(d, years=CLEAN_TRAIN_YEARS):
    """Per hospital: mean, last value, number of earlier readings and total surveys behind them, from the listed years only."""
    h = d[d.year.isin(years)].dropna(subset=["top"])
    g = h.sort_values("year").groupby("fid")
    out = pd.DataFrame({"hist_mean": g.top.mean(), "hist_last": g.top.last(), "hist_cnt": g.top.size(), "hist_n": g.n.sum()})
    w = h.assign(w=h.n * h.top).groupby("fid").w.sum() / h.groupby("fid").n.sum()
    out["hist_wmean"] = w
    return out


def attach(d, tr_for_place, k=5):
    pe = PlaceEnc(k).fit(tr_for_place)
    return pd.concat([d, pe.transform(d)], axis=1)


# ---------- scoring ----------
def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def spearman(a, b):
    return float(pd.Series(a).rank().corr(pd.Series(b).rank()))


def boot(df, fn, B=400, seed=0):
    """Cluster bootstrap: whole hospitals are drawn with replacement. fn(df) -> number. Returns (estimate, low, high) with a 95% range."""
    rs = np.random.RandomState(seed)
    idx = df.groupby("fid", observed=True).indices; keys = np.array(list(idx.keys())); vals = [idx[k] for k in keys]
    est = fn(df); out = []
    for _ in range(B):
        pick = rs.randint(0, len(keys), len(keys))
        out.append(fn(df.iloc[np.concatenate([vals[i] for i in pick])]))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def funnel(p, n, z=1.96, deff=1.0):
    """Half-width of the pure sampling range for a percent p out of n surveys, with a design multiplier."""
    p = np.asarray(p, float) / 100
    return 100 * z * np.sqrt(deff * p * (1 - p) / n)


def variance_parts(wide):
    """wide: hospitals x readings (no gaps), readings from non-overlapping windows. Returns total, between-hospital (tau2), within-hospital variance."""
    k = wide.shape[1]
    within = wide.var(axis=1, ddof=1).mean()
    tau2 = wide.mean(axis=1).var(ddof=1) - within / k
    total = tau2 + within
    return {"total": total, "tau2": tau2, "within": within, "icc": tau2 / total}


# ---------- models ----------
def lgb(**kw):
    import lightgbm as lgbm
    p = dict(n_estimators=150, learning_rate=0.06, num_leaves=15, min_child_samples=40, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=5.0, n_jobs=1, verbose=-1, random_state=0); p.update(kw)
    return lgbm.LGBMRegressor(**p)


def ridge():
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    num = [c for c in NUM + PLACE]
    ct = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), CAT),
                            ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num)])
    return make_pipeline(ct, Ridge(alpha=30.0))


def fold_of(ids, k=5, seed=0):
    """Random fold number for every hospital id (whole hospitals stay together)."""
    ids = np.sort(np.asarray(list(ids)))
    return pd.Series(np.random.RandomState(seed).randint(0, k, len(ids)), index=ids)


def hist_examples(d, years):
    """Training rows for 'known hospital' models: each row of year y gets history built only from years before y."""
    out = []
    for y in years:
        past = [p for p in range(2016, y)]
        if not past:
            continue
        h = history(d, past)
        r = d[(d.year == y) & d.top.notna()].join(h, on="fid")
        out.append(r.dropna(subset=["hist_mean"]))
    return pd.concat(out)


def eb(hist_mean, hist_n, prior, k):
    """Shrink a hospital's own history toward a prior. Weight on own data = n / (n + k): few surveys means the prior counts for more."""
    w = hist_n / (hist_n + k)
    return prior + w * (hist_mean - prior)
