"""Survey-specific helpers: who answers the pay question, inverse-probability weights, weighted statistics."""
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def answered_pay(d):
    return ((d.comp > 0) & (d.usd > 0)).astype(int)


def response_matrix(d, top_countries):
    X = d[["age_mid", "exp", "yrs", "org_log", "edu", "freelance", "n_lang"]].copy()
    for col in ("workset", "icpm", "gender"):
        for lv in sorted(d[col].dropna().unique()): X[f"{col}_{lv}"] = (d[col] == lv).astype(float)
    for c in top_countries: X["c_" + str(c)[:14]] = (d.country == c).astype(float)
    return X


def response_model(emp, n_countries=30, clip_q=0.99):
    """Chance that an employed respondent gives a usable pay figure, from things we know for everyone (out-of-fold, 3 folds).
    Returns p, the fitted-coefficient table, the AUC and weights = 1/p (capped at the clip_q quantile, scaled to mean 1 among those who answered)."""
    y = answered_pay(emp).values; top = emp.country.value_counts().head(n_countries).index.tolist()
    X = response_matrix(emp, top)
    pipe = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), LogisticRegression(C=0.3, max_iter=300))
    p = cross_val_predict(pipe, X, y, cv=3, method="predict_proba")[:, 1]
    auc = roc_auc_score(y, p)
    pipe.fit(X, y)
    names = list(X.columns) + [f"{c}_missing" for c in np.array(X.columns)[X.isna().any().values]]
    coef = pd.Series(pipe[-1].coef_[0][: len(names)], index=names[: pipe[-1].coef_.shape[1]])
    p = pd.Series(np.clip(p, 0.02, 1), index=emp.index)
    w = 1 / p; got = y == 1
    w = w.clip(upper=w[got].quantile(clip_q)); w = w / w[got].mean()
    return p, coef, float(auc), w


def wmedian(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float); o = np.argsort(x); x, w = x[o], w[o]
    c = np.cumsum(w) / w.sum(); return float(x[np.searchsorted(c, 0.5)])


def kish_n(w):
    w = np.asarray(w, float); return float(w.sum() ** 2 / (w ** 2).sum())


def wmedian_ci(x, w, reps=200, seed=SEED):
    rng = np.random.RandomState(seed); x, w = np.asarray(x, float), np.asarray(w, float); n = len(x)
    v = [wmedian(x[i], w[i]) for i in (rng.randint(0, n, n) for _ in range(reps))]
    return float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975))


def wilson(k, n, z=1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / d, (c + r) / d
