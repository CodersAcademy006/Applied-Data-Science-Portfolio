"""Models, scorers, baselines, bootstrap and hand-made partial dependence."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def XY(d, cols, target="log_price"):
    X = d[list(dict.fromkeys(cols))].copy()
    for c in X.columns:
        dt = str(X[c].dtype)
        if dt in ("object", "string"):
            X[c] = X[c].astype("category")
        elif dt in ("Int64", "boolean", "Float64"):
            X[c] = X[c].astype(float)
    return X, d[target].to_numpy(dtype=float)


def gbm(**kw):
    """LightGBM, one thread (the shared machine is busy); reads pandas 'category' columns natively."""
    from lightgbm import LGBMRegressor
    p = dict(n_estimators=150, learning_rate=0.08, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
             reg_lambda=1.0, random_state=42, n_jobs=1, verbose=-1)
    return LGBMRegressor(**{**p, **kw})


def gbm_clf(**kw):
    from lightgbm import LGBMClassifier
    p = dict(n_estimators=150, learning_rate=0.08, num_leaves=31, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, n_jobs=1, verbose=-1)
    return LGBMClassifier(**{**p, **kw})


def ridge(alpha=3.0):
    def factory(X):
        cat = [c for c in X.columns if str(X[c].dtype) == "category"]
        num = [c for c in X.columns if c not in cat]
        pre = ColumnTransformer([("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), num),
                                 ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cat)])
        return make_pipeline(pre, Ridge(alpha=alpha))
    return factory


class GroupMedian(BaseEstimator, RegressorMixin):
    """The dumb rule: predict the median of the training rows that share the same value of `cols`. Falls back to the first column, then to everything."""
    def __init__(self, cols=("room_type",)):
        self.cols = cols

    def fit(self, X, y):
        cols = list(self.cols); s = pd.Series(np.asarray(y), index=X.index)
        self.glob_ = float(s.median()); self.first_ = s.groupby(X[cols[0]].astype(str)).median().to_dict()
        self.tab_ = s.groupby([X[c].astype(str) for c in cols]).median().to_dict() if len(cols) > 1 else self.first_
        return self

    def predict(self, X):
        cols = list(self.cols)
        key = X[cols[0]].astype(str) if len(cols) == 1 else pd.Series(list(zip(*[X[c].astype(str) for c in cols])), index=X.index)
        first = X[cols[0]].astype(str).map(self.first_).fillna(self.glob_)
        return key.map(self.tab_).fillna(first).to_numpy(dtype=float)


class GeoKNN(BaseEstimator, RegressorMixin):
    """Average log price of the k nearest listings on the map, only counting listings of the same room type."""
    def __init__(self, k=15):
        self.k = k

    def _m(self, X):
        room = X["room_type"].astype(str).map({"Entire home/apt": 0, "Private room": 1, "Hotel room": 2, "Shared room": 3}).fillna(4)
        return np.c_[X["latitude"] * 111, X["longitude"] * 69, room * 500]

    def fit(self, X, y):
        self.m_ = KNeighborsRegressor(self.k, weights="distance").fit(self._m(X), y); return self

    def predict(self, X):
        return self.m_.predict(self._m(X))


def fit_predict(model, Xtr, ytr, Xva):
    from sklearn.base import clone
    m = clone(model) if hasattr(model, "get_params") else model(Xtr)
    m.fit(Xtr, ytr)
    return m, m.predict(Xva)


def scores(y_log, p_log):
    """r2 on the log scale, then pounds-scale errors. mdape = median absolute % error, bias = median signed % error (positive = over-priced)."""
    y_log, p_log = np.asarray(y_log), np.asarray(p_log)
    y, p = np.exp(y_log), np.exp(p_log)
    ss = ((y_log - y_log.mean()) ** 2).sum()
    return {"r2": 1 - ((y_log - p_log) ** 2).sum() / ss if ss > 0 else np.nan, "mae_gbp": np.abs(y - p).mean(),
            "mdape": np.median(np.abs(p - y) / y), "bias": np.median((p - y) / y)}


def cv_table(model, X, y, folds, return_oof=False):
    """One row per fold. `model` is an sklearn estimator or a factory taking X (for the ridge pipeline)."""
    rows, oof = [], np.full(len(y), np.nan)
    for i, (tr, va) in enumerate(folds):
        _, p = fit_predict(model, X.iloc[tr], y[tr], X.iloc[va])
        oof[va] = p; rows.append({"fold": i, **scores(y[va], p), "n_val": len(va)})
    t = pd.DataFrame(rows)
    return (t, oof) if return_oof else t


def cluster_bootstrap(y_log, p_log, groups, fns, n=200, seed=42):
    """Redraw whole hosts with replacement, n times. fns = {name: f(y_log, p_log)}. Returns {name: (low, high)} (2.5th and 97.5th percentile)."""
    rng = np.random.default_rng(seed)
    g = pd.Series(np.asarray(groups)).fillna(-1).to_numpy()
    uniq, inv = np.unique(g, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    out = {k: [] for k in fns}
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        ix = np.concatenate([members[i] for i in pick])
        for k, f in fns.items():
            out[k].append(f(y_log[ix], p_log[ix]))
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in out.items()}, out


def pdp(model, X, col, grid):
    """Partial dependence by hand: set one column to each grid value for every row and average the prediction."""
    out = []
    for v in grid:
        Z = X.copy(); Z[col] = v
        out.append(float(np.mean(model.predict(Z))))
    return np.array(out)


def ice(model, X, col, grid):
    rows = []
    for v in grid:
        Z = X.copy(); Z[col] = v; rows.append(model.predict(Z))
    return np.array(rows).T
