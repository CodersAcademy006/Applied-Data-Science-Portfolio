"""Baselines, models, validation folds, bootstrap ranges and by-hand interpretation helpers (no sklearn display helpers)."""
import numpy as np
import pandas as pd
from data import JOBS


# ---------- scores (plain words in the notebooks) ----------
def dur_scores(y_log, p_log):
    """y_log, p_log are log minutes. Returns minutes-scale scores."""
    y, p = np.exp(y_log), np.exp(p_log)
    ape = np.abs(p - y) / y
    return {"MAE min": float(np.mean(np.abs(p - y))), "median % error": float(100 * np.median(ape)),
            "within 20% share": float(np.mean(ape <= .2)), "bias min": float(np.mean(p - y))}


def pinball(y, q, a):
    e = y - q
    return float(np.mean(np.maximum(a * e, (a - 1) * e)))


def bootstrap(fn, n, B=200, seed=0, **arrs):
    """Redraw rows B times with replacement, evaluate fn(**resampled arrays). Returns (point, low, high) of the 95% range."""
    rng = np.random.default_rng(seed)
    pt = fn(**arrs); vals = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        vals.append(fn(**{k: v[i] for k, v in arrs.items()}))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


# ---------- baselines ----------
class Lookup:
    """Median of the target by group, with a fallback chain when a group is unseen or has fewer than min_n rows."""
    def __init__(self, cols, min_n=10, fallback=None):
        self.cols, self.min_n, self.fallback = cols, min_n, fallback
    def fit(self, df, y):
        g = pd.DataFrame({"y": np.asarray(y)}, index=df.index).join(df[self.cols]).groupby(self.cols).y.agg(["median", "size"])
        self.t = g[g["size"] >= self.min_n]["median"]
        self.glob = float(np.median(y))
        if self.fallback is not None: self.fallback.fit(df, y)
        return self
    def predict(self, df):
        key = pd.MultiIndex.from_frame(df[self.cols]) if len(self.cols) > 1 else pd.Index(df[self.cols[0]])
        p = pd.Series(self.t.reindex(key).values, index=df.index)
        if self.fallback is not None:
            p = p.fillna(pd.Series(self.fallback.predict(df), index=df.index))
        return p.fillna(self.glob).values


def baselines():
    return {
        "same guess for everyone (median)": Lookup(["one"], min_n=1),
        "median by hour": Lookup(["hour"]),
        "median by pickup zone": Lookup(["pu"], fallback=Lookup(["pu_b"])),
        "median by dropoff zone": Lookup(["do"], fallback=Lookup(["do_b"])),
        "median by pickup zone and hour": Lookup(["pu", "hour"], fallback=Lookup(["pu"], fallback=Lookup(["pu_b"]))),
        "median by zone pair": Lookup(["pu", "do"], min_n=5, fallback=Lookup(["pu_b", "do_b"], fallback=Lookup(["pu"]))),
    }


class LogLine:
    """log(minutes) = a + b * log(distance): a straight line on the log scale. dist_col picks meter miles or centroid miles."""
    def __init__(self, col): self.col = col
    def fit(self, df, y):
        x = np.log(np.clip(df[self.col].values, .05, None)); self.b, self.a = np.polyfit(x, y, 1); return self
    def predict(self, df): return self.a + self.b * np.log(np.clip(df[self.col].values, .05, None))


# ---------- boosted trees ----------
def lgbm(objective="regression", **kw):
    import lightgbm as lgb
    p = dict(objective=objective, n_estimators=300, learning_rate=.08, num_leaves=63, min_child_samples=40, subsample=.8,
             subsample_freq=1, colsample_bytree=.8, n_jobs=JOBS, verbose=-1, random_state=42)
    p.update(kw)
    return lgb.LGBMRegressor(**p)


def time_folds(df, blocks=4):
    """Rolling-origin folds: cut the training weeks into time-ordered blocks, train on blocks 0..i, check on block i+1.
    Returns (train positions, check positions) pairs. Later weeks are never used to predict earlier ones."""
    q = pd.qcut(df.tpep_pickup_datetime.rank(method="first"), blocks, labels=False).values
    return [(np.where(q <= i)[0], np.where(q == i + 1)[0]) for i in range(blocks - 1)]


def cv_scores(make, X, y, folds, scorer):
    rows = []
    for tr, va in folds:
        m = make().fit(X.iloc[tr], y[tr]); rows.append(scorer(y[va], m.predict(X.iloc[va])))
    return pd.DataFrame(rows)


# ---------- interpretation by hand ----------
def partial_dependence(model, X, feat, grid):
    """Average prediction when every row is set to each grid value of one feature."""
    out = []
    for g in grid:
        Z = X.copy(); Z[feat] = pd.Series(g, index=Z.index).astype(Z[feat].dtype) if str(Z[feat].dtype) != "category" else g
        out.append(float(np.mean(model.predict(Z))))
    return np.array(out)


def permutation_importance(model, X, y, groups, score, n_rep=3, seed=0):
    """groups: {name: [columns shuffled together]}. Returns DataFrame of mean and std score loss (higher = model leans on it more).
    score(y, pred) must be 'lower is better' (for example MAE)."""
    rng = np.random.default_rng(seed)
    base = score(y, model.predict(X)); rows = []
    for name, cols in groups.items():
        d = []
        for _ in range(n_rep):
            Z = X.copy(); idx = rng.permutation(len(Z))
            for c in cols: Z[c] = X[c].values[idx]
            d.append(score(y, model.predict(Z)) - base)
        rows.append({"feature": name, "loss": np.mean(d), "std": np.std(d)})
    return pd.DataFrame(rows).sort_values("loss", ascending=False).reset_index(drop=True)


# ---------- the published meter rule ----------
def meter_formula(df):
    """Yellow cab meter (rates in force since 2022): 3.00 base, then 0.70 for every 1/5 mile when moving above 12 mph
    or every 60 seconds when slower. Per stretch the meter charges the larger of the two, so for a whole trip
    0.70 * max(minutes, 5 * miles) is a lower bound on the metered part. Extras, tolls and tips are separate columns."""
    return 3.0 + 0.70 * np.maximum(df.dur_min.values, 5 * df.trip_distance.values)
