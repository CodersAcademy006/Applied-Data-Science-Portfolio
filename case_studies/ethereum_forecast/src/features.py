"""Features and targets. Every feature on row t uses only the closes, volumes and ranges up to the close of day t.
The target on row t is the log return from the close of day t to the close of day t+h (h = 1 means tomorrow)."""
import numpy as np
import pandas as pd
from data import WARMUP

GROUPS = {
    "lagged returns": [f"r_lag{k}" for k in range(1, 11)],
    "trend": ["ret5", "ret20", "ret60", "gap_ma20", "gap_ma50"],
    "volatility": ["std5", "std20", "std60", "range1", "range5"],
    "volume": ["dvol1", "vol_z20", "dvol_x_ret"],
    "calendar (tomorrow's weekday)": [f"dow{k}" for k in range(7)],
}


def log_return(close):
    return np.log(close).diff()


def make_xy(d, h=1):
    """Return X (features), y (target), close (close on the feature day). Rows with unknown features or target are dropped."""
    c = d.close
    r = log_return(c)
    X = pd.DataFrame(index=d.index)
    for k in range(1, 11):
        X[f"r_lag{k}"] = r.shift(k - 1)                 # lag1 is today's return (known at today's close)
    for w in (5, 20, 60):
        X[f"ret{w}"] = np.log(c / c.shift(w))
        X[f"std{w}"] = r.rolling(w).std()
    X["gap_ma20"] = np.log(c / c.rolling(20).mean())
    X["gap_ma50"] = np.log(c / c.rolling(50).mean())
    rng = np.log(d.high / d.low)
    X["range1"] = rng
    X["range5"] = rng.rolling(5).mean()
    lv = np.log(d.volume)
    X["dvol1"] = lv.diff()
    X["vol_z20"] = (lv - lv.rolling(20).mean()) / lv.rolling(20).std()
    X["dvol_x_ret"] = X.dvol1 * r
    nxt = d.index + pd.Timedelta(days=1)               # weekday of the day being forecast
    for k in range(7):
        X[f"dow{k}"] = (nxt.dayofweek == k).astype(float)
    y = np.log(c.shift(-h) / c)
    ok = X.notna().all(axis=1) & y.notna()
    ok.iloc[:WARMUP] = False
    return X[ok], y[ok], c[ok]


def raw_columns(X, cols=None):
    return list(X.columns) if cols is None else cols
