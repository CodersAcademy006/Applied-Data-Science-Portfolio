"""Rules, models, the time-ordered folds, scoring and the paired tests. Predictions are always log returns for the next h days."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import lightgbm as lgb
from data import EXAM_DAYS, FOLD_DAYS, N_FOLDS, SEED, knob
from lstm import TinyLSTM, windows
from features import log_return

# ---------- the test schedule ----------

def split_positions(n, h=1):
    """Positions are row numbers of the feature table. Returns (list of folds, exam).
    A fold is (train_last, test_start, test_end): train rows are 0..train_last, test rows are test_start..test_end-1.
    A training row p has its label known at the close of day p+h, so train_last = test_start - h keeps every training label
    inside the past of the first forecast."""
    exam_start = n - EXAM_DAYS
    folds = []
    for k in range(N_FOLDS):
        a = exam_start - FOLD_DAYS * (N_FOLDS - k)
        folds.append((a - h, a, a + FOLD_DAYS))
    return folds, (exam_start - h, exam_start, n)


# ---------- rules that need no fitting ----------

def rules(d, h=1):
    """Predicted h-day log return from rules. Each row t uses only data up to the close of day t. Naive is exactly zero."""
    c = d.close; r = log_return(c); out = {}
    out["naive: tomorrow equals today"] = pd.Series(0.0, index=d.index)
    out["seasonal naive: same weekday last week"] = np.log(c.shift(7 - h) / c)         # the price one week before the target day
    out["drift: average daily return so far"] = r.expanding().mean() * h
    out["average of the last 30 daily returns"] = r.rolling(30).mean() * h
    out["repeat today's move"] = r.copy()
    out["reverse half of today's move"] = -0.5 * r
    out["5-day moving average price"] = np.log(c.rolling(5).mean() / c)
    out["smoothed price (half-life 3 days)"] = np.log(c.ewm(halflife=3).mean() / c)
    return pd.DataFrame(out)


NAIVE = "naive: tomorrow equals today"

# ---------- fitted models ----------

def make_model(kind, **kw):
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=kw.get("alpha", 100.0)))
    if kind == "lgbm":
        return lgb.LGBMRegressor(n_estimators=kw.get("n", 150), learning_rate=kw.get("lr", .03), num_leaves=kw.get("leaves", 5),
                                 min_child_samples=kw.get("min_child", 40), subsample=.8, subsample_freq=1, colsample_bytree=.8,
                                 reg_lambda=5.0, n_jobs=1, verbose=-1, random_state=SEED, force_col_wise=True)
    if kind == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=kw.get("C", .05), max_iter=500))
    if kind == "lgbm_clf":
        return lgb.LGBMClassifier(n_estimators=kw.get("n", 150), learning_rate=.03, num_leaves=5, min_child_samples=40, subsample=.8,
                                  subsample_freq=1, colsample_bytree=.8, reg_lambda=5.0, n_jobs=1, verbose=-1, random_state=SEED, force_col_wise=True)
    raise ValueError(kind)


def fit_predict(kind, X, y, fold, cols=None, **kw):
    """Fit on rows 0..train_last, predict rows test_start..test_end-1. Returns a Series indexed by feature day."""
    tl, a, b = fold
    cols = list(X.columns) if cols is None else cols
    m = make_model(kind, **kw)
    ytr = y.iloc[:tl + 1]
    if kind in ("logit", "lgbm_clf"):
        m.fit(X.iloc[:tl + 1][cols], (ytr > 0).astype(int)); p = m.predict_proba(X.iloc[a:b][cols])[:, 1]
    else:
        m.fit(X.iloc[:tl + 1][cols], ytr); p = m.predict(X.iloc[a:b][cols])
    return pd.Series(p, index=X.index[a:b])


def fit_predict_window(kind, X, y, fold, window, cols=None, **kw):
    """Same as fit_predict but only the most recent `window` training rows are used (rolling window)."""
    tl, a, b = fold
    return fit_predict(kind, X.iloc[max(0, tl + 1 - window):], y.iloc[max(0, tl + 1 - window):], (min(tl, window - 1) if tl + 1 > window else tl, a - max(0, tl + 1 - window), b - max(0, tl + 1 - window)), cols, **kw)


def fit_predict_shuffled(kind, X, y, fold, seed, cols=None, **kw):
    """Null test: train on targets whose order in time was shuffled, so no real link between features and target is left."""
    tl, a, b = fold
    ys = y.copy(); ys.iloc[:tl + 1] = np.random.default_rng(seed).permutation(y.iloc[:tl + 1].values)
    return fit_predict(kind, X, ys, fold, cols, **kw)


LSTM_COLS = ["r_lag1", "dvol1", "range1"]


def fit_predict_lstm(X, y, fold, T=10, hidden=8, epochs=None, seed=0, lr=.01, return_hist=False):
    epochs = knob(40, 3) if epochs is None else epochs
    tl, a, b = fold
    Z = X[LSTM_COLS].values; mu, sd = Z[:tl + 1].mean(0), Z[:tl + 1].std(0)
    Z = np.clip((Z - mu) / sd, -6, 6)
    ysd = y.iloc[:tl + 1].std(); Y = (y.values / ysd)
    tr_pos = np.arange(T - 1, tl + 1); nval = max(60, int(.15 * len(tr_pos)))
    fit_pos, val_pos = tr_pos[:-nval], tr_pos[-nval:]
    net = TinyLSTM(len(LSTM_COLS), hidden, seed)
    hist = net.fit(windows(Z, fit_pos, T), Y[fit_pos], windows(Z, val_pos, T), Y[val_pos], epochs=epochs, lr=lr, seed=seed)
    te = np.arange(a, b)
    p = pd.Series(net.predict(windows(Z, te, T)) * ysd, index=X.index[a:b])
    return (p, hist) if return_hist else p


# ---------- scoring ----------

def score(pred, y, close):
    """Errors on the log-return scale (about the same as percent error) and in dollars. direction = share of days with the sign right."""
    pred, y, close = pred.reindex(y.index).dropna(), y.reindex(pred.dropna().index), close.reindex(pred.dropna().index)
    e = (pred - y).abs()
    usd = (close * np.exp(pred) - close * np.exp(y)).abs()
    nz = pred != 0
    return {"mae_log": e.mean(), "rmse_log": float(np.sqrt(((pred - y) ** 2).mean())), "mae_usd": usd.mean(), "n": int(len(pred)),
            "direction": float((np.sign(pred[nz]) == np.sign(y[nz])).mean()) if nz.any() else np.nan}


def abs_err(pred, y):
    return (pred.reindex(y.index) - y).abs().dropna()


def skill(model_err, naive_err):
    return 1 - model_err.mean() / naive_err.reindex(model_err.index).mean()


# ---------- paired tests ----------

def dm_test(e1, e2, lag=5):
    """Diebold-Mariano test on the paired absolute errors (positive stat: model 2 is better). Newey-West variance with `lag` lags."""
    dd = (e1 - e2).values; n = len(dd); m = dd.mean(); dc = dd - m
    var = (dc @ dc) / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = m / np.sqrt(var / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def block_bootstrap_mean(x, block=10, draws=None, seed=SEED):
    """Moving-block bootstrap of the mean of x (keeps short-run dependence). Returns the array of resampled means."""
    draws = knob(2000, 100) if draws is None else draws
    x = np.asarray(x); n = len(x); g = np.random.default_rng(seed)
    nb = int(np.ceil(n / block)); starts = g.integers(0, n - block + 1, (draws, nb))
    idx = (starts[:, :, None] + np.arange(block)).reshape(draws, -1)[:, :n]
    return x[idx].mean(1)


def run_folds(fn, X, y, folds):
    """fn(fold) -> prediction Series. Returns the concatenation over folds and the list of per-fold Series."""
    parts = [fn(f) for f in folds]
    return pd.concat(parts), parts
