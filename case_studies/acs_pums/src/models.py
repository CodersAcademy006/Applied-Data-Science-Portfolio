"""Weighted metrics, fold helpers and the models compared in notebook 02."""
import numpy as np, pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import lightgbm as lgb
from data import bucket


def wmetrics(y, p, w):
    """Weighted MAE and RMSE on the log-wage scale, plus the share of weighted spread explained (R-squared in plain words)."""
    e = y - p
    mae = np.average(np.abs(e), weights=w); rmse = np.sqrt(np.average(e ** 2, weights=w))
    sst = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    return {"mae": mae, "rmse": rmse, "explained": 1 - rmse ** 2 / sst}


class CellMean:
    """Dumb baseline: weighted mean of y inside each cell of the chosen columns; unseen cells get the overall mean."""
    def __init__(self, cols): self.cols = cols
    def fit(self, X, y, sample_weight=None):
        w = np.ones(len(y)) if sample_weight is None else sample_weight
        self.all_ = float((w * y).sum() / w.sum()); self.cell_ = None
        if self.cols:
            d = X[self.cols].astype(str).copy(); d["_wy"], d["_w"] = w * y, w
            g = d.groupby(self.cols, observed=True)[["_wy", "_w"]].sum(); self.cell_ = g._wy / g._w
        return self
    def predict(self, X):
        if not self.cols: return np.full(len(X), self.all_)
        key = pd.MultiIndex.from_frame(X[self.cols].astype(str)) if len(self.cols) > 1 else pd.Index(X[self.cols[0]].astype(str))
        return self.cell_.reindex(key).fillna(self.all_).to_numpy()


class WRidge:
    """One-hot + scaled numbers, then weighted ridge regression."""
    def __init__(self, num, cat, alpha=3.0): self.num, self.cat, self.alpha = num, cat, alpha
    def fit(self, X, y, sample_weight=None):
        self.ct_ = ColumnTransformer([("n", StandardScaler(), self.num), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), self.cat)])
        self.m_ = Ridge(alpha=self.alpha).fit(self.ct_.fit_transform(X), y, sample_weight=sample_weight); return self
    def predict(self, X): return self.m_.predict(self.ct_.transform(X))


class GBM:
    """LightGBM on the raw columns (category columns stay as categories), one thread."""
    def __init__(self, cols, **kw):
        self.cols = cols
        self.kw = dict(n_estimators=250, learning_rate=0.06, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
                       colsample_bytree=0.8, reg_lambda=1.0, cat_smooth=20, min_data_per_group=40, n_jobs=1, verbose=-1, random_state=42); self.kw.update(kw)
    def fit(self, X, y, sample_weight=None):
        self.m_ = lgb.LGBMRegressor(**self.kw).fit(X[self.cols], y, sample_weight=sample_weight); return self
    def predict(self, X): return self.m_.predict(X[self.cols])


def fold_ids(serialno, k=3):
    return bucket(serialno, k) if k > 1 else np.zeros(len(serialno), int)


def cv(make, X, y, w, folds, k=3, weight_train=True):
    """k-fold by household. Training uses the survey weight when weight_train, scoring always uses it (the population view).
    Returns (per-fold table, out-of-fold predictions)."""
    oof, rows = np.zeros(len(y)), []
    for f in range(k):
        te = folds == f; tr = ~te
        if te.sum() < 20 or tr.sum() < 20:
            print(f"  fold {f} skipped: too few rows"); continue
        m = make().fit(X[tr], y[tr], sample_weight=w[tr] if weight_train else None)
        oof[te] = m.predict(X[te]); rows.append({"fold": f, **wmetrics(y[te], oof[te], w[te])})
    return pd.DataFrame(rows), oof
