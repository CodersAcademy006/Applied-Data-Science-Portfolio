"""Features and simple forecasting rules for the daily and hourly series.
Every feature for a target day d is built from days up to d-h only, where h is how many days ahead we forecast, so nothing from the future leaks in."""
import numpy as np
import pandas as pd
from data import french_holidays, period_label


def weekly_lag(h):
    """Smallest multiple of 7 that is at least h: the same weekday as the target, as recent as is legal."""
    return 7 * int(np.ceil(h / 7))


def calendar(idx):
    """Calendar columns that are known in advance for any future day."""
    c = pd.DataFrame(index=idx)
    for k in range(7):
        c[f"dow{k}"] = (idx.dayofweek == k).astype(int)
    c["weekend"] = (idx.dayofweek >= 5).astype(int)
    ang = 2 * np.pi * (idx.dayofyear - 1) / 365.25
    c["sin_year"], c["cos_year"] = np.sin(ang), np.cos(ang)
    c["sin_year2"], c["cos_year2"] = np.sin(2 * ang), np.cos(2 * ang)
    hol = french_holidays(range(idx.year.min(), idx.year.max() + 1))
    p = period_label(idx)
    c["holiday"] = idx.isin(list(hol)).astype(int)
    c["xmas_break"] = p.str.startswith("Christmas").astype(int).values
    c["summer_break"] = p.str.startswith("summer").astype(int).values
    return c


def daily_features(daily, h=1):
    """Returns X (features) and y (kwh of the target day). Missing inputs stay NaN on purpose; models either handle NaN or impute inside the fold."""
    s, w = daily.kwh, weekly_lag(h)
    X = pd.DataFrame(index=daily.index)
    for k in (h, h + 1, h + 2):
        X[f"lag{k}"] = s.shift(k)
    X[f"lag{w}"], X[f"lag{w+7}"] = s.shift(w), s.shift(w + 7)
    X["weekday_mean4"] = pd.concat([s.shift(w + 7 * i) for i in range(4)], axis=1).mean(axis=1)
    X["roll7"] = s.shift(h).rolling(7, min_periods=4).mean()
    X["roll28"] = s.shift(h).rolling(28, min_periods=14).mean()
    X["roll7_std"] = s.shift(h).rolling(7, min_periods=4).std()
    X["lag364"] = s.shift(364)
    X = X.join(calendar(daily.index))
    for c in ("sm1_kwh", "sm2_kwh", "sm3_kwh", "other_kwh", "volt"):
        X[f"{c}_prev"] = daily[c].shift(h)
    X["prev_missing"] = s.shift(h).isna().astype(int)
    X["missing_last7"] = s.isna().astype(int).shift(h).rolling(7, min_periods=1).sum()
    return X, s


def groups(h=1):
    w = weekly_lag(h)
    cal = [f"dow{k}" for k in range(7)] + ["weekend", "sin_year", "cos_year", "sin_year2", "cos_year2"]
    recent = [f"lag{h}", f"lag{h+1}", f"lag{h+2}"]
    return {
        "recent days": recent,
        "same weekday": [c for c in (f"lag{w}", f"lag{w+7}") if c not in recent] + ["weekday_mean4"],
        "rolling averages": ["roll7", "roll28", "roll7_std"],
        "same day last year": ["lag364"],
        "calendar": cal,
        "holidays and breaks": ["holiday", "xmas_break", "summer_break"],
        "other meters (yesterday)": ["sm1_kwh_prev", "sm2_kwh_prev", "sm3_kwh_prev", "other_kwh_prev", "volt_prev"],
        "missing-data flags": ["prev_missing", "missing_last7"],
    }


def rules(daily, h=1):
    """The dumb forecasts every model has to beat. All use only days up to d-h.
    A missing input is replaced by the last value that was actually known at forecast time (never by a future one)."""
    s, w = daily.kwh, weekly_lag(h)
    wd = s.groupby(s.index.dayofweek).ffill()            # last known value of the same weekday
    out = pd.DataFrame(index=daily.index)
    out["last value (carry latest day forward)"] = s.ffill().shift(h)
    out["seasonal naive (same weekday)"] = wd.shift(w)
    out["average of last 4 same weekdays"] = pd.concat([wd.shift(w + 7 * i) for i in range(4)], axis=1).mean(axis=1)
    out["moving average of last 7 days"] = s.ffill().shift(h).rolling(7).mean()
    out["same day last year"] = s.ffill().shift(364)
    return out


def hw_forecasts(s, alpha, gamma, hmax=14):
    """Holt-Winters with a level and a weekly pattern (ETS A,N,A), run day by day over the whole series.
    A day with no reading skips the update (the state carries on). Returns, for h = 1..hmax, the forecast made h days earlier for each date."""
    y = s.values
    first = y[~np.isnan(y)][:7]
    level, seas = float(np.nanmean(first)), np.zeros(7)
    ok = ~np.isnan(y[:7])
    for i in range(7):
        seas[i % 7] = (y[i] - level) if ok[i] else 0.0
    n = len(y)
    lv = np.zeros(n); se = np.zeros((n, 7))
    for t in range(n):
        k = t % 7
        if not np.isnan(y[t]):
            new_level = alpha * (y[t] - seas[k]) + (1 - alpha) * level
            seas[k] = gamma * (y[t] - new_level) + (1 - gamma) * seas[k]
            level = new_level
        lv[t], se[t] = level, seas
    out = {}
    for h in range(1, hmax + 1):
        f = np.full(n, np.nan)
        for t in range(n - h):
            f[t + h] = lv[t] + se[t, (t + h) % 7]
        out[h] = f
    return pd.DataFrame(out, index=s.index)


def fit_hw(s, train_end, grid=((.05, .1, .2, .3, .5), (.02, .05, .1, .2, .4))):
    """Pick the smoothing numbers with the lowest one-day-ahead average miss on training days only."""
    best = None
    for a in grid[0]:
        for g in grid[1]:
            f = hw_forecasts(s[:train_end], a, g, hmax=1)[1]
            e = (s[:train_end] - f).abs().iloc[14:].mean()
            if best is None or e < best[0]:
                best = (e, a, g)
    return best[1], best[2]


def hourly_features(hs, daily_kwh):
    """Day-ahead hourly forecast made at midnight: only values from before the target day start are used."""
    X = pd.DataFrame(index=hs.index)
    for k in (24, 48, 168):
        X[f"lag{k}"] = hs.shift(k)
    X["same_hour_mean7"] = pd.concat([hs.shift(24 * i) for i in range(1, 8)], axis=1).mean(axis=1)
    X["prev_day_mean"] = daily_kwh.shift(1).reindex(hs.index.normalize()).values / 24
    X["hour"] = hs.index.hour
    X = X.join(calendar(hs.index.normalize()).set_axis(hs.index))
    return X
