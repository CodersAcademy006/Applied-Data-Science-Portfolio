"""Models and scores for the three questions: delayed 15+ minutes (classification), minutes late (quantiles), cancelled (rare event)."""
import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss

SEED = 42
NJ = int(os.environ.get("FLIGHTS_JOBS", "2"))
SMOKE = os.environ.get("FLIGHTS_SAMPLE") == "1"
CV_CAP = 3000 if SMOKE else int(os.environ.get("FLIGHTS_CV_CAP", "90000"))          # rows per training fold during experiments
FINAL_CAP = 6000 if SMOKE else int(os.environ.get("FLIGHTS_FINAL_CAP", "400000"))    # rows for the final fits
TREES = 30 if SMOKE else 200
BASE = dict(n_estimators=TREES, learning_rate=0.08, num_leaves=31, min_child_samples=80, subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            reg_lambda=5.0, min_data_per_group=100, cat_smooth=50, cat_l2=10, n_jobs=NJ, verbose=-1, random_state=SEED)


def clf(**kw): return lgb.LGBMClassifier(**{**BASE, **kw})
def quant(alpha, **kw): return lgb.LGBMRegressor(objective="quantile", alpha=alpha, **{**BASE, **kw})


def take(df, cap, seed=SEED):
    """Random subset of at most `cap` rows (fixed seed)."""
    return df if len(df) <= cap else df.sample(cap, random_state=seed)


def wauc(y, p, w=None):
    return roc_auc_score(y, p, sample_weight=w) if len(np.unique(y)) > 1 else np.nan


def score(y, p, w=None):
    y = np.asarray(y); p = np.asarray(p, float)
    if len(np.unique(y)) < 2: return {"auc": np.nan, "ap": np.nan, "brier": np.nan, "base": float(np.average(y, weights=w))}
    return {"auc": roc_auc_score(y, p, sample_weight=w), "ap": average_precision_score(y, p, sample_weight=w),
            "brier": brier_score_loss(y, np.clip(p, 0, 1), sample_weight=w), "base": float(np.average(y, weights=w))}


def pinball(y, q, alpha, w=None):
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.average(np.maximum(alpha * d, (alpha - 1) * d), weights=w))


def interval_stats(y, lo, hi, w=None):
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))
    return {"coverage": float(np.average((y >= lo) & (y <= hi), weights=w)), "width": float(np.average(hi - lo, weights=w))}


def recall_at_top(y, p, share, w=None):
    """Of all positives, the share found among the `share` highest-scored rows. For rare events this is the number an operations team feels."""
    y, p = np.asarray(y), np.asarray(p); k = max(1, int(round(share * len(y)))); idx = np.argsort(-p)[:k]
    return float(y[idx].sum() / max(y.sum(), 1))


def month_folds(df, cuts=((4, 5), (6, 7), (8, 9))):
    """Time-ordered folds: train on months up to a, validate on month b. Later months never train earlier ones."""
    return [(df.MONTH <= a, df.MONTH == b) for a, b in cuts]


def fit_clf(tr, feats, w=None, cap=CV_CAP, **kw):
    t = take(tr, cap)
    m = clf(**kw); m.fit(t[feats], t.y15, sample_weight=None if w is None else t[w])
    return m


def cv_clf(df, feats, w_fit=None, w_eval="w", cap=CV_CAP, folds=None, **kw):
    """3 time-ordered folds. Returns one row per fold with the weighted scores (weights make the sample stand for all US flights)."""
    rows = []
    for tr_m, va_m in (folds or month_folds(df)):
        tr, va = df[tr_m & df.valid], df[va_m & df.valid]
        m = fit_clf(tr, feats, w_fit, cap, **kw)
        rows.append({"val_month": int(va.MONTH.iloc[0]), "n_train": min(len(tr), cap), "n_val": len(va),
                     **score(va.y15, m.predict_proba(va[feats])[:, 1], va[w_eval] if w_eval else None)})
    return pd.DataFrame(rows)


def pdp(model, X, feat, grid, proba=True):
    """Average prediction when `feat` is forced to each grid value for every row (partial dependence, by hand)."""
    out = []
    for g in grid:
        Z = X.copy(); Z[feat] = g
        out.append(model.predict_proba(Z)[:, 1].mean() if proba else model.predict(Z).mean())
    return np.array(out)


def day_bootstrap(df, fn, B=200, seed=SEED, day_col="doy"):
    """Resample whole DAYS with replacement (flights on one day share weather and congestion, so single-flight resampling is too confident)."""
    rng = np.random.default_rng(seed); days = df[day_col].to_numpy(); ud = np.unique(days)
    groups = {d: np.flatnonzero(days == d) for d in ud}
    out = []
    for _ in range(B):
        pick = rng.choice(ud, len(ud), replace=True)
        out.append(fn(np.concatenate([groups[d] for d in pick])))
    return np.array(out)
