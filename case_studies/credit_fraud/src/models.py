"""Models, metrics, cost view, bootstrap and forward-chaining CV for the fraud case study."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
REVIEW_COST = 5.0


def zoo(seed=SEED, weight=True):
    import lightgbm as lgb
    cw = "balanced" if weight else None
    spw = 1.0
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight=cw, max_iter=500)),
        "Random forest": RandomForestClassifier(150, max_depth=14, min_samples_leaf=3, max_samples=.3, class_weight=("balanced_subsample" if weight else None), n_jobs=2, random_state=seed),
        "Gradient boosting (LightGBM)": lgb.LGBMClassifier(n_estimators=300, learning_rate=.05, num_leaves=31, subsample=.8, subsample_freq=1,
                                                         colsample_bytree=.8, min_child_samples=20, scale_pos_weight=(100 if weight else 1),
                                                         random_state=seed, n_jobs=2, verbose=-1),
    }


def iso(seed=SEED):
    """Anomaly detector: never sees labels. Higher score = more unusual."""
    return make_pipeline(StandardScaler(), IsolationForest(n_estimators=200, max_samples=4096, random_state=seed, n_jobs=2))


def score(model, X):
    """Ranking score. Isolation forest: oddness. LightGBM: raw margin, because with a class weight of 100 predict_proba hits exactly 1.0 for many rows and the ties wreck the ranking."""
    last = model[-1] if hasattr(model, "steps") else model
    if isinstance(last, IsolationForest):
        return -model.score_samples(X)
    if last.__class__.__name__ == "LGBMClassifier":
        return model.predict(X, raw_score=True)
    return model.predict_proba(X)[:, 1]


def recall_at_precision(y, s, p=.9):
    pr, rc, _ = precision_recall_curve(y, s)
    ok = pr[:-1] >= p
    return float(rc[:-1][ok].max()) if ok.any() else 0.0


def metrics(y, s):
    return {"pr_auc": float(average_precision_score(y, s)), "roc_auc": float(roc_auc_score(y, s)),
            "recall_at_p90": recall_at_precision(y, s, .9), "recall_at_p50": recall_at_precision(y, s, .5)}


def cost(y, amount, flag, review=REVIEW_COST):
    """Total cost: missed fraud costs its Amount; every alert (true or false) costs a review."""
    y, amount, flag = np.asarray(y), np.asarray(amount), np.asarray(flag).astype(bool)
    return float(amount[(y == 1) & ~flag].sum() + review * flag.sum())


def best_threshold(y, amount, s, review=REVIEW_COST, grid=None):
    grid = np.unique(np.quantile(s, np.linspace(.9, .99999, 400))) if grid is None else grid
    cs = [cost(y, amount, s >= t, review) for t in grid]
    i = int(np.argmin(cs)); return float(grid[i]), float(cs[i])


def bootstrap(y, s, fn, n=500, seed=SEED):
    """Resample test rows with replacement n times; return (point, low, high) of a 95% interval."""
    rng = np.random.default_rng(seed); y, s = np.asarray(y), np.asarray(s)
    vals = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0: continue
        vals.append(fn(y[i], s[i]))
    return float(fn(y, s)), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def cv_for_test_models(cv_pr_auc, champion, champion_cv):
    """Training-fold PR-AUC matching each model scored on the test. The champion needs the score of its own imbalance fix;
    cv_pr_auc["Gradient boosting (LightGBM)"] is the class-weighted run and belongs to a different model."""
    return {"Logistic regression": cv_pr_auc["Logistic regression"], "Random forest": cv_pr_auc["Random forest"], champion: champion_cv}


def fchain(n, k=5, first=.4):
    """Forward-chaining folds: train on everything before a block, validate on the block. Yields index arrays."""
    start = int(n * first); edges = np.linspace(start, n, k + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        yield np.arange(0, a), np.arange(a, b)


def cv(model_fn, X, y, k=5, fit=None, extra=None):
    """Forward-chaining CV. model_fn() returns a fresh model; fit(model, Xtr, ytr) optionally overrides fitting (for resampling)."""
    rows, oof = [], np.full(len(y), np.nan)
    for tr, va in fchain(len(y), k):
        m = model_fn()
        (fit or (lambda m, a, b: m.fit(a, b)))(m, X.iloc[tr], y.iloc[tr])
        s = score(m, X.iloc[va]); oof[va] = s
        rows.append({**metrics(y.iloc[va], s), "n_fraud": int(y.iloc[va].sum())})
    return pd.DataFrame(rows), oof


def paired_bootstrap(y, scores, fn, n=500, seed=SEED):
    """Same resampled rows for every model, so differences between models are fair. scores: dict name -> score array.
    Returns DataFrame (n_resamples x models) of fn(y, score)."""
    rng = np.random.default_rng(seed); y = np.asarray(y); sc = {k: np.asarray(v) for k, v in scores.items()}
    out = []
    while len(out) < n:
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0: continue
        out.append({k: fn(y[i], v[i]) for k, v in sc.items()})
    return pd.DataFrame(out)


def oversampler(kind, seed=SEED, ratio=.1):
    """Returns a fit(model, X, y) function that resamples ONLY the data it is given (call it on a training fold)."""
    def fit(m, X, y):
        from imblearn.over_sampling import SMOTE, RandomOverSampler
        if kind == "none":
            return m.fit(X, y)
        s = RandomOverSampler(sampling_strategy=ratio, random_state=seed) if kind == "random" else SMOTE(sampling_strategy=ratio, k_neighbors=5, random_state=seed)
        Xr, yr = s.fit_resample(X, y)
        return m.fit(Xr, yr)
    return fit
