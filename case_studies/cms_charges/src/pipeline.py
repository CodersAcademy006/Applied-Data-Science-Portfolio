"""Shared set-up so every notebook starts from the same development and exam hospitals."""
import numpy as np, pandas as pd
from data import load_raw, prepare, split, SEED
from models import to_matrix, drg_means, als, geo_prior, hospital_table


def setup(target="log_chg"):
    d = prepare(load_raw()); dev, ex = split(d)
    drgs = sorted(d.drg_code.unique())
    return d, dev, ex, drgs


def fit_habit(dev, drgs, target="log_chg", rank=1, lam=2.0):
    """DRG means, hospital table, habit scores U and DRG loadings V, all learned from the given hospitals only."""
    pids = np.sort(dev.pid.unique())
    mu = drg_means(dev, target).reindex(drgs).values
    R = to_matrix(dev, target, drgs, pids) - mu
    U, V = als(R, rank, lam)
    return dict(pids=pids, mu=mu, R=R, U=U, V=V, H=hospital_table(dev).loc[pids])


def area_keys(H, levels=("state", "hrr", "zip3")):
    return [tuple(str(r[c]) for c in levels) for _, r in H.iterrows()]


def hospital_features(d, pids, mu_pay, mu_mc, drgs):
    """Facts we can read without the charges: how much Medicare pays this hospital relative to the DRG average, size, mix."""
    x = d[d.pid.isin(pids)].copy()
    x["dp"] = x.log_pay - x.drg_code.map(dict(zip(drgs, mu_pay))); x["dm"] = x.log_mcare - x.drg_code.map(dict(zip(drgs, mu_mc)))
    g = x.groupby("pid")
    f = pd.DataFrame({"pay_index": g.dp.mean(), "mcare_index": g.dm.mean(), "log_discharges": np.log(g.n.sum()), "n_drgs": g.size(),
                      "surgical_share": g.surgical.mean(), "heart_share": g.family.apply(lambda s: (s == "heart").mean())})
    return f.reindex(pids)


LGB = dict(n_estimators=150, learning_rate=0.08, num_leaves=31, min_child_samples=50, subsample=0.8, subsample_freq=1, colsample_bytree=0.9, n_jobs=1, verbose=-1, random_state=0)


def lgb_matrix(train, hold, drgs, hold_pids, feats, params=None, target="log_chg", mu=None):
    """Row-level boosted trees fitted on training hospitals. Returns a (hold hospitals x DRGs) table of predicted log bill minus the DRG mean."""
    import lightgbm as lgb
    cats = [c for c in feats if c in ("drg_code", "state")]
    def prep(x):
        z = x[feats].copy()
        for c in cats: z[c] = pd.Categorical(z[c], categories=sorted(train[c].unique()))
        return z
    m = lgb.LGBMRegressor(**{**LGB, **(params or {})}).fit(prep(train), train[target])
    p = m.predict(prep(hold))
    pi = pd.Series(np.arange(len(hold_pids)), index=hold_pids); di = pd.Series(np.arange(len(drgs)), index=drgs)
    P = np.full((len(hold_pids), len(drgs)), np.nan); P[pi[hold.pid].values, di[hold.drg_code].values] = p
    return P - mu, m


def folds_of(pids, K=3, seed=3):
    return np.array_split(np.random.RandomState(seed).permutation(pids), K)
