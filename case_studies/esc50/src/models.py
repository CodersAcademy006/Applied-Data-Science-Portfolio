"""Models, scoring helpers, bootstrap, partial dependence. Everything plain sklearn and numpy."""
import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42


def pick_cols(idx): return FunctionTransformer(lambda X, i=tuple(idx): X[:, list(i)])


def zoo(names=None, seed=SEED):
    """name -> unfitted model. The two-feature tree needs the feature names to find its columns."""
    z = {"Majority class": DummyClassifier(strategy="most_frequent"),
         "Nearest class centroid": make_pipeline(StandardScaler(), NearestCentroid()),
         "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=400)),
         "k nearest neighbours (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
         "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")),
         "Random forest": RandomForestClassifier(200, random_state=seed, n_jobs=1),
         "Extra trees": ExtraTreesClassifier(300, random_state=seed, n_jobs=1)}
    if names is not None:
        nm = list(names); idx = [nm.index("t_loudness_mean_db"), nm.index("centroid_mean")]
        z["Two-feature tree (loudness, brightness)"] = make_pipeline(pick_cols(idx), DecisionTreeClassifier(max_depth=3, random_state=seed))
    return z


def scores(model, X):
    """Class scores, columns in model.classes_ order. Probabilities when the model has them, else decision values."""
    if hasattr(model, "predict_proba"): return model.predict_proba(X)
    return model.decision_function(X)


def classes_of(model): return model.classes_ if hasattr(model, "classes_") else model[-1].classes_


def fit_eval(make, X, y, tr, te):
    m = clone(make).fit(X[tr], y[tr])
    s = scores(m, X[te]); cl = classes_of(m)
    return m, cl[np.argmax(s, 1)], s, cl


def cv_oof(make, X, y, folds):
    """Leave-one-fold-out. Returns (accuracy per fold, out-of-fold predictions (nan where unused))."""
    pred = np.full(len(y), -1); acc = []
    for tr, va in folds:
        _, p, _, _ = fit_eval(make, X, y, tr, va); pred[va] = p; acc.append(float((p == y[va]).mean()))
    return np.array(acc), pred


def topk_acc(s, cl, y, k):
    top = np.argsort(-s, 1)[:, :k]
    return float((cl[top] == y[:, None]).any(1).mean())


def cluster_bootstrap(vals, groups, n=200, seed=SEED):
    """Mean of vals with a 95 percent range, redrawing whole groups (clips cut from one recording stay together)."""
    rng = np.random.default_rng(seed); vals = np.asarray(vals, float)
    ug, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, vals); c = np.bincount(inv)
    out = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug)); out.append(s[pick].sum() / c[pick].sum())
    lo, hi = np.percentile(out, [2.5, 97.5])
    return float(vals.mean()), float(lo), float(hi)


def partial_dependence(model, X, col, target_class, grid=None, n_grid=20):
    """Set one column to each grid value for every row and average the model score for one class."""
    cl = classes_of(model); k = int(np.where(cl == target_class)[0][0])
    grid = np.linspace(np.percentile(X[:, col], 2), np.percentile(X[:, col], 98), n_grid) if grid is None else grid
    out = []
    for g in grid:
        Z = X.copy(); Z[:, col] = g; out.append(scores(model, Z)[:, k].mean())
    return grid, np.array(out)


def grouped_permutation(model, X, y, group_cols, n_rep=5, seed=SEED):
    """Accuracy drop when a whole feature group is shuffled across clips (columns of a group move together)."""
    rng = np.random.default_rng(seed); cl = classes_of(model)
    base = float((cl[np.argmax(scores(model, X), 1)] == y).mean()); res = {}
    for g, cols in group_cols.items():
        d = []
        for _ in range(n_rep):
            Z = X.copy(); Z[:, cols] = X[rng.permutation(len(X))][:, cols]
            d.append(base - float((cl[np.argmax(scores(model, Z), 1)] == y).mean()))
        res[g] = (float(np.mean(d)), float(np.std(d)))
    return base, res
