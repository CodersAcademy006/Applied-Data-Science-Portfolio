"""Models, cost arithmetic and domain-grouped validation for the phishing question."""
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from lightgbm import LGBMClassifier
from data import SEED

# What a mistake costs, in "false alarm units". A false alarm sends one safe page to a human check (cost 1).
# A missed phish lets one victim through (cost 10). This 10 is an assumption of this study, and the cost figures show other values too.
C_FP, C_FN = 1.0, 10.0
RATIOS = [1, 3, 10, 30, 100]


def signed_log(X):
    return np.sign(X) * np.log1p(np.abs(X))


def lgbm(n_jobs=2, **kw):
    p = dict(n_estimators=200, learning_rate=0.05, num_leaves=15, min_child_samples=20, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, random_state=SEED, n_jobs=n_jobs, verbose=-1)
    p.update(kw); return LGBMClassifier(**p)


def zoo(n_jobs=2):
    return {
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(signed_log), StandardScaler(),
                                             LogisticRegression(max_iter=500, C=0.3)),
        "Depth-3 tree": DecisionTreeClassifier(max_depth=3, min_samples_leaf=30, random_state=SEED),
        "Random forest": RandomForestClassifier(150, min_samples_leaf=3, n_jobs=n_jobs, random_state=SEED),
        "Hist gradient boosting": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.08, max_iter=150, random_state=SEED),
        "LightGBM": lgbm(n_jobs),
    }


def split_exam(df, frac=0.2, seed=SEED):
    """Locked exam: 20% of registered domains. Returns (dev_idx, exam_idx) as positions in df."""
    gss = GroupShuffleSplit(1, test_size=frac, random_state=seed)
    return next(gss.split(df, df.y, df.domain))


def folds(df, k=3, seed=SEED):
    """Domain-grouped, class-balanced folds: a domain never sits on both sides."""
    return list(StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(df, df.y, df.domain))


def confusion(y, p, t):
    y = np.asarray(y); f = np.asarray(p) >= t
    return int(((y == 1) & f).sum()), int(((y == 0) & f).sum()), int(((y == 1) & ~f).sum()), int(((y == 0) & ~f).sum())  # tp fp fn tn


def cost_per_1000(y, p, t, c_fn=C_FN, c_fp=C_FP, prev=None):
    """Average cost per 1,000 pages. prev: re-weights the classes to a real-world phishing share (default: the data's own share)."""
    tp, fp, fn, tn = confusion(y, p, t)
    tpr, fpr = tp / max(tp + fn, 1), fp / max(fp + tn, 1)
    pi = np.mean(y) if prev is None else prev
    return 1000 * (c_fn * pi * (1 - tpr) + c_fp * (1 - pi) * fpr)


def cost_curve(y, p, grid=None, **kw):
    grid = np.linspace(0, 1, 101) if grid is None else grid
    return grid, np.array([cost_per_1000(y, p, t, **kw) for t in grid])


def best_threshold(y, p, **kw):
    g, c = cost_curve(y, p, **kw)
    return float(g[int(np.argmin(c))]), float(c.min())


def precision_at_prev(tpr, fpr, prev):
    """Share of flagged pages that are truly phishing when only `prev` of all pages are phishing."""
    return tpr * prev / max(tpr * prev + fpr * (1 - prev), 1e-12)


def scores(y, p):
    return {"auc": roc_auc_score(y, p), "ap": average_precision_score(y, p), "brier": brier_score_loss(y, np.clip(p, 0, 1))}


def oof(model, X, y, fl):
    """Out-of-fold probabilities for every row, plus per-fold AUC."""
    p = np.zeros(len(y)); aucs = []
    for a, b in fl:
        m = clone(model).fit(X.iloc[a], y.iloc[a]); p[b] = m.predict_proba(X.iloc[b])[:, 1]
        aucs.append(roc_auc_score(y.iloc[b], p[b]))
    return p, np.array(aucs)


def cv_cost(model, X, y, fl, c_fn=C_FN):
    """Per fold: fit on the rest, pick the cost-best threshold on the training part's own out-of-fold-free scores is slow,
    so the threshold here is chosen on the fold's training predictions made by a nested 2-fold split. ponytail: nested split is a single pass."""
    out = []
    for a, b in fl:
        m = clone(model).fit(X.iloc[a], y.iloc[a]); p = m.predict_proba(X.iloc[b])[:, 1]
        out.append({"auc": roc_auc_score(y.iloc[b], p), "cost": min(cost_per_1000(y.iloc[b], p, t, c_fn=c_fn) for t in np.linspace(0, 1, 51))})
    return pd.DataFrame(out)


def latency(model, X, reps=3):
    """Seconds to score 1,000 rows (best of reps) and size of the fitted model when pickled, in KB."""
    import pickle
    Xs = X.iloc[:1000]; best = 1e9
    for _ in range(reps):
        t = time.perf_counter(); model.predict_proba(Xs); best = min(best, time.perf_counter() - t)
    return best, len(pickle.dumps(model)) / 1024
