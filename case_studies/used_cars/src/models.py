"""Models, baselines and scoring. Everything predicts log(price); scores are in dollars and percent."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
import os
from features import CATS, NUMS

SEED = 42
NJOBS = int(os.environ.get("NJOBS", "2"))


class FillEmpty(BaseEstimator, TransformerMixin):
    """A column with no value at all in the training rows breaks gradient boosting in newer scikit-learn (the size column is empty in this scrape). Such columns become a constant zero, which carries no information and trains fine."""
    def fit(self, X, y=None):
        self.empty_ = np.isnan(np.asarray(X, dtype=float)).all(axis=0)
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[:, self.empty_] = 0.0
        return X


def _ord():
    return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan, encoded_missing_value=np.nan)


def hgb(cats=CATS, nums=NUMS, native_cats=True, **kw):
    """Gradient boosting that reads categories natively. loss: squared_error (plain), absolute_error (robust), quantile."""
    p = dict(max_iter=300, learning_rate=0.1, max_leaf_nodes=63, min_samples_leaf=40, early_stopping=False, random_state=SEED)
    p.update(kw)
    pre = ColumnTransformer([("c", _ord(), list(cats)), ("n", "passthrough", list(nums))], verbose_feature_names_out=False)
    return make_pipeline(pre, FillEmpty(), HistGradientBoostingRegressor(categorical_features=list(range(len(cats))) if native_cats and cats else None, **p))


def ridge(cats=CATS, nums=NUMS, alpha=3.0):
    pre = ColumnTransformer([
        ("c", make_pipeline(SimpleImputer(strategy="constant", fill_value="missing"), OneHotEncoder(handle_unknown="ignore", min_frequency=20)), list(cats)),
        ("n", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), list(nums))])
    return make_pipeline(pre, Ridge(alpha=alpha))


def forest(cats=CATS, nums=NUMS, n=100):
    pre = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1), list(cats)),
                             ("n", "passthrough", list(nums))], verbose_feature_names_out=False)
    return make_pipeline(pre, RandomForestRegressor(n, min_samples_leaf=3, max_features=0.5, n_jobs=NJOBS, random_state=SEED))


class MedianRule(BaseEstimator, RegressorMixin):
    """A dumb rule: predict the median log price of the listing's group (for example make + model + age band).
    Groups with fewer than `min_n` training rows fall back to the next, shorter list of columns."""
    def __init__(self, levels=(("manufacturer",),), min_n=5):
        self.levels, self.min_n = levels, min_n

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        self.glob_ = float(y.median()); self.tabs_ = []
        for cols in self.levels:
            g = y.groupby([X[c].astype(str) for c in cols]).agg(["median", "size"])
            self.tabs_.append((list(cols), g[g["size"] >= self.min_n]["median"]))
        return self

    def predict(self, X):
        out = pd.Series(np.nan, index=X.index)
        for cols, tab in self.tabs_:
            key = pd.MultiIndex.from_frame(X[cols].astype(str)) if len(cols) > 1 else pd.Index(X[cols[0]].astype(str))
            out = out.fillna(pd.Series(tab.reindex(key).values, index=X.index))
        return out.fillna(self.glob_).values


def band(X):
    """Age bands used by the baseline rules."""
    return X.assign(age_band=pd.cut(X.age, [-1, 1, 3, 5, 8, 12, 20, 100], labels=False).astype(float))


class BandRule(MedianRule):
    def fit(self, X, y): return super().fit(band(X), y)
    def predict(self, X): return super().predict(band(X))


def score(y_log, p_log):
    """Dollar and percent scores on the original price scale."""
    y, p = np.exp(np.asarray(y_log)), np.exp(np.asarray(p_log))
    pct = np.abs(p - y) / y
    return {"mae": float(np.mean(np.abs(p - y))), "mdape": float(np.median(pct)), "within20": float(np.mean(pct <= .2)),
            "r2log": float(1 - np.sum((np.asarray(y_log) - np.asarray(p_log)) ** 2) / np.sum((np.asarray(y_log) - np.mean(y_log)) ** 2))}


def cv(model, X, y, groups, k=3, extra=None, return_oof=False):
    """k-fold where every car (group) stays on one side. `extra` = (X_junk, y_junk) rows added to every training fold only."""
    rows, oof = [], np.full(len(y), np.nan)
    for i, (a, b) in enumerate(GroupKFold(k).split(X, y, groups)):
        Xa, ya = X.iloc[a], y.iloc[a]
        if extra is not None:
            Xa, ya = pd.concat([Xa, extra[0]]), pd.concat([ya, extra[1]])
        m = clone(model).fit(Xa, ya)
        p = m.predict(X.iloc[b]); oof[b] = p
        rows.append({"fold": i, **score(y.iloc[b], p)})
    t = pd.DataFrame(rows)
    return (t, oof) if return_oof else t
