"""Population model, personal baselines, scoring. The target is steps on the forecast day, modelled as log(1 + steps).
The population model uses absolute-error loss, so it predicts the middle value (median); taking exp afterwards keeps it the median in steps too."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, KFold

HP = dict(max_iter=150, learning_rate=0.05, max_depth=3, min_samples_leaf=20, l2_regularization=1.0)


def log(y): return np.log1p(np.asarray(y, float))
def unlog(z): return np.expm1(np.asarray(z, float))


def fit_pop(train, feats, hp=None, kind="hgb", seed=42):
    hp = {**HP, **(hp or {})}
    if kind == "hgb":
        m = HistGradientBoostingRegressor(loss="absolute_error", random_state=seed, **hp)
    else:
        m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True), Ridge(alpha=hp.get("alpha", 10.0)))
    return m.fit(train[feats], log(train.y))


def window_table(rows, start, end, ks, feats, hp=None, kind="hgb", only=None):
    """For each person with enough history: fit the population model on OTHER people's forecast days before `start`,
    predict the person's own history and the window, and record what each personal baseline would say.
    Returns one row per person and window day with the population forecast (log scale) and, for every k:
      mu_k  = mean of log(1+steps) over the person's last k history days (personal level)
      off_k = mean of (actual - population forecast) over those k days (how far the population model was off for this person)"""
    out = []
    people = sorted(rows.person.unique())
    for p in people:
        mine = rows[rows.person == p]
        hist = mine[mine.date < start].sort_values("date")
        win = mine[(mine.date >= start) & (mine.date <= end)]
        if len(hist) < max(ks) or len(win) < 7 or (only is not None and p not in only):
            continue
        train = rows[(rows.person != p) & (rows.date < start)]
        m = fit_pop(train, feats, hp, kind)
        hz, hres = log(hist.y.values), None
        hres = hz - m.predict(hist[feats])
        t = win.copy()
        t["popf"] = m.predict(win[feats])
        for k in ks:
            t[f"mu_{k}"] = hz[-k:].mean() if k else np.nan
            t[f"off_{k}"] = hres[-k:].mean() if k else 0.0
        t["n_hist"] = len(hist)
        out.append(t)
    return pd.concat(out).reset_index(drop=True)


def shrink_pred(tab, k, tau):
    """Population forecast moved by the person's average miss over their last k days, trusted k/(k+tau) of the way."""
    w = k / (k + tau) if k else 0.0
    return unlog(tab["popf"] + w * tab[f"off_{k}"])


def personal_mean_pred(tab, k):
    return unlog(tab[f"mu_{k}"]) if k else np.full(len(tab), np.nan)


def mae(y, p): return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def person_bootstrap(tab, fn, n=1000, seed=42):
    """95% range of fn(table) when whole people are resampled with replacement (days of one person are not independent)."""
    rng = np.random.default_rng(seed)
    groups = {p: g for p, g in tab.groupby("person")}
    names = list(groups)
    vals = []
    for _ in range(n):
        pick = rng.choice(len(names), len(names))
        vals.append(fn(pd.concat([groups[names[i]] for i in pick])))
    return np.percentile(vals, [2.5, 97.5])
