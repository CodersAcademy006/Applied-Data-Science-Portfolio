"""Model helpers: grouped folds, the two-part (hurdle) popularity model, the flat and hierarchical genre models, metrics."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import f1_score
from data import JOBS

_BASE = dict(n_estimators=150, learning_rate=.06, num_leaves=31, min_child_samples=40, subsample=.8, subsample_freq=1,
             colsample_bytree=.8, reg_lambda=1., n_jobs=JOBS, random_state=42, verbose=-1)


def lgbr(**kw):
    return lgb.LGBMRegressor(**{**_BASE, **kw})


def lgbc(**kw):
    return lgb.LGBMClassifier(**{**_BASE, **kw})


def group_folds(groups, k=3):
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def random_folds(n, k=3, seed=0):
    return list(KFold(n_splits=k, shuffle=True, random_state=seed).split(np.zeros(n)))


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def cv_reg(make, X, y, folds):
    """Out-of-fold predictions and a per-fold table. mae = typical miss in popularity points, r2 = share of the spread explained."""
    oof, rows = np.full(len(y), np.nan), []
    for i, (tr, va) in enumerate(folds):
        m = make().fit(X.iloc[tr], y.iloc[tr])
        oof[va] = m.predict(X.iloc[va])
        rows.append({"fold": i, "mae": mae(y.iloc[va], oof[va]), "r2": r2(y.iloc[va], oof[va])})
    return oof, pd.DataFrame(rows)


def cv_oof(fit_predict, y, folds):
    """Same as cv_reg for anything: fit_predict(train_idx, valid_idx) -> predictions for valid_idx."""
    oof, rows = np.full(len(y), np.nan), []
    for i, (tr, va) in enumerate(folds):
        oof[va] = fit_predict(tr, va)
        rows.append({"fold": i, "mae": mae(y.iloc[va], oof[va]), "r2": r2(y.iloc[va], oof[va])})
    return oof, pd.DataFrame(rows)


class Hurdle:
    """Two parts: (1) is popularity above zero? (2) if so, how high? Prediction = P(above zero) x expected height."""
    def __init__(self, clf_kw=None, reg_kw=None):
        self.c, self.r = lgbc(**(clf_kw or {})), lgbr(**(reg_kw or {}))

    def fit(self, X, y):
        pos = np.asarray(y) > 0
        self.c.fit(X, pos)
        self.r.fit(X[pos], np.asarray(y)[pos])
        return self

    def parts(self, X):
        return self.c.predict_proba(X)[:, 1], self.r.predict(X)

    def predict(self, X):
        p, mu = self.parts(X)
        return p * mu

    def predict_cut(self, X, cut=.5):
        p, mu = self.parts(X)
        return np.where(p >= cut, mu, 0.)


# ---------------------------------------------------------------- genre models
def full_proba(model, X, labels):
    """predict_proba as an n x len(labels) matrix with columns in `labels` order (classes missing from training get 0)."""
    P = np.zeros((len(X), len(labels)))
    idx = {g: i for i, g in enumerate(labels)}
    pr = model.predict_proba(X)
    for j, c in enumerate(model.classes_):
        P[:, idx[c]] = pr[:, j]
    return P


def gclf(**kw):
    # learning rate .12 made the 114-class model diverge (accuracy below blind guessing); small leaves, strong shrinkage and 63 bins keep it stable
    p = dict(n_estimators=60, learning_rate=.1, num_leaves=7, min_child_samples=8, reg_lambda=10, max_bin=63, colsample_bytree=.8,
             subsample=.8, subsample_freq=1, n_jobs=JOBS, random_state=42, verbose=-1)
    return lgb.LGBMClassifier(**{**p, **kw})


class FlatGenre:
    """One model that picks among all genres at once."""
    def __init__(self, genres, **kw):
        self.genres, self.m = genres, gclf(**kw)

    def fit(self, X, y, fam=None):
        self.m.fit(X, y)
        return self

    def proba(self, X):
        return full_proba(self.m, X, self.genres)


class HierGenre:
    """Step 1 picks the family, step 2 picks the genre inside that family. P(genre) = P(family) x P(genre | family)."""
    def __init__(self, genres, family_of, **kw):
        self.genres, self.kw = genres, kw
        self.fams = sorted(set(family_of[g] for g in genres))
        self.fam_idx = {f: [i for i, g in enumerate(genres) if family_of[g] == f] for f in self.fams}

    def fit(self, X, y, fam):
        self.f = gclf(**self.kw).fit(X, fam)
        self.sub = {}
        y, fam = np.asarray(y), np.asarray(fam)
        self.single = {}
        for f in self.fams:
            m = fam == f
            if m.sum() and len(set(y[m])) == 1:
                self.single[f] = self.genres.index(y[m][0])        # only one genre of this family was seen: it gets the family's whole probability
            if m.sum() and len(set(y[m])) > 1:
                n = max(20, self.kw.get("n_estimators", 60) // 2)
                self.sub[f] = gclf(**{**self.kw, "n_estimators": n}).fit(X[m], y[m])
        return self

    def family_proba(self, X):
        return full_proba(self.f, X, self.fams)

    def proba(self, X):
        PF = self.family_proba(X)
        P = np.zeros((len(X), len(self.genres)))
        for k, f in enumerate(self.fams):
            if f in self.sub:
                P += PF[:, [k]] * full_proba(self.sub[f], X, self.genres)
            elif f in self.single:
                P[:, self.single[f]] += PF[:, k]
        return P


def topk(P, y_idx, k):
    top = np.argsort(-P, axis=1)[:, :k]
    return float((top == np.asarray(y_idx)[:, None]).any(axis=1).mean())


def any_label_top1(pred_idx, genre_sets, genres):
    """A track is listed under several genres, so a prediction is also fine if it names any genre the track was listed under."""
    return float(np.mean([genres[p] in s for p, s in zip(pred_idx, genre_sets)]))


def macro_f1(y_idx, pred_idx, n):
    return float(f1_score(y_idx, pred_idx, average="macro", labels=list(range(n)), zero_division=0))


def cluster_boot(groups, fn, n_boot, seed=0):
    """Resample whole artists with replacement. fn(row_index_array) -> number. Returns (low, median, high, all draws) of the 95% range."""
    rng = np.random.default_rng(seed)
    arrs = list(pd.Series(np.arange(len(groups))).groupby(np.asarray(groups)).apply(lambda s: s.values).values)
    out = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(arrs), len(arrs))
        out.append(fn(np.concatenate([arrs[i] for i in pick])))
    out = np.array(out)
    return float(np.percentile(out, 2.5)), float(np.median(out)), float(np.percentile(out, 97.5)), out
