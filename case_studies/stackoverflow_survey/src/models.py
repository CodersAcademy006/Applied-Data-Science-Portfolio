"""Models, country shrinkage, honest-range tools and scoring for the salary and satisfaction studies."""
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


class Shrunk:
    """Country effect with partial pooling. k = 'eb' (estimate how much to shrink from the data), 0 (no shrinkage, plain country mean) or a number.
    A country with n rows keeps the fraction n / (n + k) of its own difference from the grand mean."""
    def __init__(self, k="eb", min_n=1):
        self.k, self.min_n = k, min_n

    def fit(self, c, y):
        c = pd.Series(np.asarray(c)); y = pd.Series(np.asarray(y, float))
        self.mu = y.mean()
        g = y.groupby(c.values).agg(["mean", "size", "var"])
        n = g["size"]; within = (g["var"].fillna(0) * (n - 1)).sum() / max((n - 1).sum(), 1)
        between = max(np.var(g["mean"], ddof=1) - (within / n).mean(), 1e-6) if len(g) > 1 else 1e-6
        self.s2, self.tau2 = within, between
        self.k_ = within / between if self.k == "eb" else float(self.k)
        w = n / (n + self.k_) if self.k_ > 0 else n * 0 + 1.0
        self.table = self.mu + w * (g["mean"] - self.mu)
        self.n = n
        return self

    def transform(self, c):
        return pd.Series(np.asarray(c)).map(self.table).fillna(self.mu).values

    def fit_oof(self, c, y, folds=5, seed=SEED):
        """Encode each training row with a table built WITHOUT that row's own fold, so a country mean never contains the row's own answer."""
        c = np.asarray(c); y = np.asarray(y, float); out = np.zeros(len(y))
        for tr, va in KFold(folds, shuffle=True, random_state=seed).split(c):
            out[va] = Shrunk(self.k).fit(c[tr], y[tr]).transform(c[va])
        self.fit(c, y)
        return out


def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))


def lgbm(**kw):
    p = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=5.0, random_state=SEED, n_jobs=1, verbose=-1)
    p.update(kw)
    return LGBMRegressor(**p)


class WithCountry:
    """Wraps an estimator and adds the country effect INSIDE fit, so cross-validation never sees the held-out rows' labels.
    mode: 'none' | 'raw' (plain country mean) | 'eb' (shrunk country mean) | 'onehot' (top countries one-hot)."""
    def __init__(self, est, mode="eb", top=25):
        self.est, self.mode, self.top = est, mode, top

    def _x(self, X, c, train):
        X = X.copy()
        if self.mode in ("raw", "eb"):
            X["country_enc"] = self.enc.fit_oof(c, self.y_) if train else self.enc.transform(c)
        elif self.mode == "onehot":
            if train: self.cs_ = pd.Series(np.asarray(c)).value_counts().head(self.top).index.tolist()
            cc = pd.Series(np.asarray(c), index=X.index)
            for k in self.cs_: X["c_" + str(k)[:14]] = (cc == k).astype(float)
        return X

    def fit(self, X, y, c, sample_weight=None):
        self.y_ = np.asarray(y, float)
        if self.mode in ("raw", "eb"): self.enc = Shrunk("eb" if self.mode == "eb" else 0)
        Xf = self._x(X, c, True)
        self.cols_ = list(Xf.columns)
        if sample_weight is None: self.est.fit(Xf, y)
        else:
            try: self.est.fit(Xf, y, sample_weight=sample_weight)
            except TypeError: self.est.fit(Xf, y, ridge__sample_weight=sample_weight)
        return self

    def predict(self, X, c):
        return self.est.predict(self._x(X, c, False)[self.cols_])


def scores(y, p):
    """Errors on the log-pay scale plus a plain 'typical percent off' (a log error of 0.2 means about 22% off)."""
    y, p = np.asarray(y, float), np.asarray(p, float); e = y - p
    return {"mae_log": float(np.mean(np.abs(e))), "rmse_log": float(np.sqrt(np.mean(e ** 2))),
            "r2": float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)),
            "typical_pct_off": float(np.exp(np.median(np.abs(e))) - 1) * 100,
            "within_25pct": float(np.mean(np.abs(e) < np.log(1.25)))}


def folds_of(n, k=3, seed=SEED):
    return list(KFold(k, shuffle=True, random_state=seed).split(np.arange(n)))


def cv_run(make, X, y, c, folds, w=None):
    """Cross-validated scores per fold and the out-of-fold predictions."""
    y = np.asarray(y, float); oof = np.full(len(y), np.nan); rows = []
    for tr, va in folds:
        m = make().fit(X.iloc[tr], y[tr], np.asarray(c)[tr], None if w is None else w[tr])
        oof[va] = m.predict(X.iloc[va], np.asarray(c)[va]); rows.append(scores(y[va], oof[va]))
    return pd.DataFrame(rows), oof


def rule_predict(tr, va, keys, ycol="ly"):
    """Dumb rule: the median pay of the training rows that share the keys; fall back to the overall median for unseen groups."""
    g = tr.groupby(keys)[ycol].median().rename("p").reset_index()
    return va[keys].merge(g, on=keys, how="left")["p"].fillna(tr[ycol].median()).values


def cqr(Xtr, ytr, ctr, Xcal, ycal, ccal, Xte, cte, alpha=0.2, mode="eb"):
    """Conformalised quantile regression: fit the 10% and 90% lines, then widen both by the amount the calibration rows needed
    so that about 1 - alpha of NEW rows land inside. Returns raw (lo, hi), widened (lo, hi) and the widening."""
    lo = WithCountry(lgbm(objective="quantile", alpha=alpha / 2), mode).fit(Xtr, ytr, ctr)
    hi = WithCountry(lgbm(objective="quantile", alpha=1 - alpha / 2), mode).fit(Xtr, ytr, ctr)
    s = np.maximum(lo.predict(Xcal, ccal) - np.asarray(ycal), np.asarray(ycal) - hi.predict(Xcal, ccal))
    q = np.quantile(s, min(1.0, (1 - alpha) * (1 + 1 / len(s))))
    l, h = lo.predict(Xte, cte), hi.predict(Xte, cte)
    return (l, h), (l - q, h + q), float(q)


def boot_ci(stat, n, reps=200, seed=SEED, alpha=0.05):
    """Bootstrap range of stat(index_array) over `reps` redraws of n rows."""
    rng = np.random.RandomState(seed); v = np.array([stat(rng.randint(0, n, n)) for _ in range(reps)])
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def pdp(model_predict, X, col, grid):
    """Partial dependence by hand: set one column to each grid value for every row, average the prediction."""
    out = []
    for g in grid:
        Z = X.copy(); Z[col] = g; out.append(float(np.mean(model_predict(Z))))
    return np.array(out)


def perm_importance(predict, X, y, cols, reps=3, seed=SEED, metric=lambda y, p: np.mean((y - p) ** 2)):
    """Rise in error when one column is shuffled (higher = the model relied on it more)."""
    rng = np.random.RandomState(seed); base = metric(y, predict(X)); out = {}
    for c in cols:
        d = []
        for _ in range(reps):
            Z = X.copy(); Z[c] = rng.permutation(Z[c].values); d.append(metric(y, predict(Z)) - base)
        out[c] = (np.mean(d), np.std(d))
    return pd.DataFrame(out, index=["mean", "std"]).T.sort_values("mean", ascending=False)
