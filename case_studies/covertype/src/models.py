"""Models, scores and grouped cross-validation for the 7-way forest-type question."""
import time
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from lightgbm import LGBMClassifier
from data import SEED, NJOBS


def zoo():
    """Candidates with plain settings. Tuning happens in notebook 02."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, C=1.0)),
        "k nearest neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(5, n_jobs=NJOBS)),
        "Random forest": RandomForestClassifier(150, min_samples_leaf=2, n_jobs=NJOBS, random_state=SEED),
        "Extra trees": ExtraTreesClassifier(150, n_jobs=NJOBS, random_state=SEED),
        "sklearn gradient boosting": HistGradientBoostingClassifier(max_iter=150, learning_rate=.1, random_state=SEED),
        "LightGBM": LGBMClassifier(n_estimators=200, learning_rate=.1, num_leaves=63, n_jobs=NJOBS, random_state=SEED, verbose=-1),
    }


def score(y, proba):
    """accuracy = share right. balanced accuracy and macro F1 give every forest type the same weight, so the rare ones count."""
    pred = np.argmax(proba, 1)
    p = np.clip(proba, 1e-7, 1); p = p / p.sum(1, keepdims=True)
    return {"accuracy": accuracy_score(y, pred), "balanced_acc": balanced_accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro"), "weighted_f1": f1_score(y, pred, average="weighted"), "log_loss": log_loss(y, p, labels=list(range(proba.shape[1])))}


def proba_full(model, X, k=7):
    """predict_proba as a k-column array, even if a training part lacked a class."""
    cl = model.classes_ if hasattr(model, "classes_") else model[-1].classes_
    out = np.zeros((len(X), k)); out[:, cl] = model.predict_proba(X)
    return out


def folds(groups, n=3):
    """Grouped folds: a block of cells is either all in training or all in the test part."""
    return list(GroupKFold(n).split(np.zeros(len(groups)), groups=groups))


def cells_ratio(fit_cells, tuning_cells, n_folds=3):
    """How many times more cells the final model trains on than one tuning fold, which only sees (n_folds-1)/n_folds of the sample."""
    return fit_cells / (tuning_cells * (n_folds - 1) / n_folds)


def cv_table(model, X, y, groups=None, n=3, cv=None):
    """One row per fold. cv=None uses block folds; pass a list of (train, test) index pairs to use other folds."""
    rows = []
    for i, (a, b) in enumerate(cv if cv is not None else folds(groups, n)):
        m = clone(model).fit(X.iloc[a], y[a])
        rows.append({"fold": i, "n_train": len(a), "n_test": len(b), **score(y[b], proba_full(m, X.iloc[b]))})
    return pd.DataFrame(rows)


def oof_run(model, X, y, cv, cols=None):
    """Fit on each training part, predict its test part. Returns (out-of-fold probabilities, score table per fold, seconds)."""
    cols = list(X.columns) if cols is None else list(cols)
    k = int(y.max()) + 1
    P = np.zeros((len(y), k)); rows = []; t = time.time()
    for a, b in cv:
        m = clone(model).fit(X.iloc[a][cols], y[a])
        P[b] = proba_full(m, X.iloc[b][cols], k); rows.append(score(y[b], P[b]))
    return P, pd.DataFrame(rows), time.time() - t
