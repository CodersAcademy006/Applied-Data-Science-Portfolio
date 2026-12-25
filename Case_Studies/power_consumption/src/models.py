"""Models, scores, rolling-origin backtest folds and prediction intervals for the daily load forecast."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from data import GAP, VAL_DAYS, N_FOLDS

SEED = 42


def zoo(jobs=1):
    """Candidate models. HistGradientBoosting accepts NaN inputs; the other two get a median fill that is fitted on the training part of each fold only."""
    return {
        "Ridge (straight-line blend of the features)": make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=10)),
        "Random forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestRegressor(150, max_depth=8, min_samples_leaf=5, n_jobs=jobs, random_state=SEED)),
        "Gradient boosting": HistGradientBoostingRegressor(max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20, random_state=SEED),
    }


def score(y, p):
    """mae = average miss in kWh. rmse = like mae but big misses count extra. mape = average miss as a % of the true value. bias = average signed miss (positive means we guess too high)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    e = p - y
    return {"mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))), "mape": float(np.mean(np.abs(e) / y) * 100), "bias": float(np.mean(e))}


def folds(dev_end):
    """Three rolling-origin folds. Each scores a 90-day block; training stops GAP days before the block starts. Later folds train on more history."""
    out = []
    for k in range(N_FOLDS):
        v_end = dev_end - pd.Timedelta(days=VAL_DAYS * (N_FOLDS - 1 - k))
        v_start = v_end - pd.Timedelta(days=VAL_DAYS - 1)
        out.append((v_start - pd.Timedelta(days=GAP + 1), v_start, v_end))   # (last training target day, first scored day, last scored day)
    return out


def fit_predict(model, X, y, tr_end, v_start, v_end, feats):
    tr = (X.index <= tr_end) & y.notna()
    va = (X.index >= v_start) & (X.index <= v_end) & y.notna()
    m = clone(model).fit(X.loc[tr, feats], y[tr])
    return pd.Series(m.predict(X.loc[va, feats]), index=X.index[va]), m


def backtest(model, X, y, fl, feats):
    """One row per scored day: date, fold, truth, prediction."""
    rows = []
    for i, (te, vs, ve) in enumerate(fl):
        p, _ = fit_predict(model, X, y, te, vs, ve, feats)
        rows.append(pd.DataFrame({"fold": i + 1, "y": y[p.index], "pred": p}))
    return pd.concat(rows)


def per_fold(bt):
    return pd.DataFrame([{"fold": f, **score(g.y, g.pred)} for f, g in bt.groupby("fold")]).set_index("fold")


def rule_backtest(R, y, fl):
    """Same table for the rule forecasts R (DataFrame, one column per rule)."""
    out = {}
    for c in R.columns:
        rows = []
        for i, (te, vs, ve) in enumerate(fl):
            idx = y.index[(y.index >= vs) & (y.index <= ve) & y.notna() & R[c].notna()]
            rows.append(pd.DataFrame({"fold": i + 1, "y": y[idx], "pred": R[c][idx]}))
        out[c] = pd.concat(rows)
    return out


def conformal_halfwidth(abs_resid, level):
    """Half-width of an interval that covered `level` of past misses (with the usual small-sample bump)."""
    r = np.sort(np.asarray(abs_resid, float))
    k = min(len(r) - 1, int(np.ceil((len(r) + 1) * level)) - 1)
    return float(r[k])


def coverage(y, lo, hi):
    y = np.asarray(y)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def hgb(depth=3, lr=0.05, loss="squared_error", leaf=20, iters=200, quantile=None):
    """Gradient boosting with the knobs I tune. Passing quantile gives a model that predicts that share of the distribution (for intervals)."""
    kw = dict(max_depth=depth, learning_rate=lr, max_iter=iters, min_samples_leaf=leaf, random_state=SEED)
    return HistGradientBoostingRegressor(loss="quantile", quantile=quantile, **kw) if quantile is not None else HistGradientBoostingRegressor(loss=loss, **kw)
