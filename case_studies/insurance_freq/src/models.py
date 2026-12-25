"""Models and yardsticks for claim frequency. Rates are claims per policy-year; expected claims for a policy = rate x Exposure."""
import numpy as np, pandas as pd
from sklearn.linear_model import PoissonRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import OneHotEncoder
from data import NUM, CAT, FEATS

EDGES = {
    "DrivAge": [17, 20, 25, 30, 35, 40, 45, 50, 55, 60, 70, 101],
    "VehAge": [-1, 0, 1, 2, 4, 7, 10, 15, 101],
    "BonusMalus": [49, 50, 55, 60, 70, 80, 100, 130, 231],
    "VehPower": [3, 4, 5, 6, 7, 8, 9, 10, 12, 16],
    "Density": [0, 10, 30, 100, 300, 1000, 3000, 10000, 30001],
}


def binned(d, cols=None):
    """Turns every feature into a category so the plain model can draw a free-shaped curve through each."""
    out = pd.DataFrame(index=d.index)
    for c in (cols or FEATS):
        out[c] = pd.cut(d[c], EDGES[c]).astype(str) if c in EDGES else d[c].astype(str)
    return out


class GLM:
    """Poisson regression with one-hot bins. Fitting rate with weight = Exposure is the same as a Poisson model with a log-exposure offset."""
    def __init__(self, cols=None, alpha=1e-4, pairs=()):
        self.cols, self.alpha, self.pairs = cols or FEATS, alpha, pairs

    def _x(self, d):
        b = binned(d, self.cols)
        for a, c in self.pairs:
            b[a + "*" + c] = b[a] + "|" + b[c]
        return b

    def fit(self, d):
        x = self._x(d)
        self.enc = OneHotEncoder(handle_unknown="ignore", min_frequency=20).fit(x)
        self.m = PoissonRegressor(alpha=self.alpha, max_iter=400).fit(self.enc.transform(x), d.ClaimNb / d.Exposure, sample_weight=d.Exposure)
        return self

    def rate(self, d):
        return self.m.predict(self.enc.transform(self._x(d)))


def gbm_matrix(d, cols=None):
    x = d[cols or FEATS].copy()
    for c in CAT:
        if c in x:
            x[c] = pd.Categorical(x[c], categories=CAT_LEVELS[c]).codes
    return x


CAT_LEVELS = {"Area": list("ABCDEF"), "VehBrand": [f"B{i}" for i in (1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14)],
              "VehGas": ["Diesel", "Regular"], "Region": ["R11", "R21", "R22", "R23", "R24", "R25", "R26", "R31", "R41", "R42", "R43", "R52", "R53", "R54", "R72", "R73", "R74", "R82", "R83", "R91", "R93", "R94"]}


class GBM:
    """Gradient boosted trees with a Poisson loss. Same exposure trick as the GLM."""
    def __init__(self, cols=None, lr=0.1, depth=None, leaves=31, min_leaf=200, iters=150, l2=1.0, mono=None, loss="poisson", seed=0):
        self.cols, self.kw, self.mono = cols or FEATS, dict(learning_rate=lr, max_depth=depth, max_leaf_nodes=leaves, min_samples_leaf=min_leaf, max_iter=iters, l2_regularization=l2, random_state=seed), mono
        self.loss = loss

    def fit(self, d):
        x = gbm_matrix(d, self.cols)
        cat = [c in CAT for c in self.cols]
        cst = None if not self.mono else [self.mono.get(c, 0) for c in self.cols]
        self.m = HistGradientBoostingRegressor(loss=self.loss, categorical_features=cat, monotonic_cst=cst, early_stopping=False, **self.kw)
        self.m.fit(x, d.ClaimNb / d.Exposure, sample_weight=d.Exposure)
        return self

    def rate(self, d):
        return self.m.predict(gbm_matrix(d, self.cols))


def dev_rows(y, mu):
    """Poisson deviance of each row (smaller is better); y = claim count, mu = expected claim count."""
    y, mu = np.asarray(y, float), np.maximum(np.asarray(mu, float), 1e-12)
    t = np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0.0)
    return 2 * (t - (y - mu))


def mean_dev(y, mu):
    return float(dev_rows(y, mu).mean())


def lorenz(y, rate, expo):
    """Policies sorted from lowest to highest predicted rate: share of insured years against share of claims.
    Policies with exactly the same predicted rate are one block, so a flat prediction gives a straight diagonal (Gini 0)."""
    y, rate, expo = np.asarray(y, float), np.asarray(rate, float), np.asarray(expo, float)
    u, inv = np.unique(rate, return_inverse=True)
    ge = np.bincount(inv, weights=expo, minlength=len(u)); gy = np.bincount(inv, weights=y, minlength=len(u))
    cx = np.r_[0, np.cumsum(ge) / expo.sum()]
    cy = np.r_[0, np.cumsum(gy) / y.sum()]
    return cx, cy


def gini(y, rate, expo):
    cx, cy = lorenz(np.asarray(y, float), np.asarray(rate, float), np.asarray(expo, float))
    return float(1 - 2 * np.trapezoid(cy, cx))


def calib(y, rate, expo, q=10):
    """Ten groups of equal insured years by predicted rate: predicted and actual claims per year in each."""
    o = np.argsort(rate, kind="stable")
    ce = np.cumsum(expo[o]) / expo.sum()
    g = np.minimum((ce * q).astype(int), q - 1)
    t = pd.DataFrame({"g": g, "y": np.asarray(y)[o], "e": np.asarray(expo)[o], "p": (rate * expo)[o]})
    s = t.groupby("g").agg(y=("y", "sum"), e=("e", "sum"), p=("p", "sum"))
    s["actual"], s["pred"] = s.y / s.e, s.p / s.e
    s["lo"] = (s.y - 1.96 * np.sqrt(np.maximum(s.y, 1))) / s.e
    s["hi"] = (s.y + 1.96 * np.sqrt(np.maximum(s.y, 1))) / s.e
    return s
