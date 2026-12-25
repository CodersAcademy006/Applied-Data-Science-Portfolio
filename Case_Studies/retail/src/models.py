"""Models and scoring for the 'will buy again in 90 days' question, with time-ordered validation."""
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss
from features import HORIZON

SEED = 42
SKEWED = ["frequency", "monetary", "aov", "lines", "products", "orders_30", "orders_90", "orders_180", "rev_90", "return_lines"]


def zoo():
    """Candidate models. n_jobs stays at 1 to keep the machine free."""
    return {
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(lambda X: np.sign(X) * np.log1p(np.abs(X))),
                                             StandardScaler(), LogisticRegression(max_iter=500, C=1.0)),
        "Random forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(200, min_samples_leaf=20, n_jobs=1, random_state=SEED)),
        "Gradient boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200, random_state=SEED),
    }


def score(y, p):
    return {"auc": roc_auc_score(y, p), "avg_precision": average_precision_score(y, p),
            "brier": brier_score_loss(y, np.clip(p, 0, 1)), "base_rate": float(np.mean(y))}


def baselines(df):
    """Scores for the simple rules, no training. Higher score = more likely to buy."""
    return {"Bought recently (shorter gap = likelier)": -df.recency.values,
            "Most orders so far": df.frequency.values,
            "Biggest spender so far": df.monetary.values,
            "Everyone gets the base rate": np.full(len(df), 0.5)}


def time_folds(cutoffs, val_cutoffs, horizon=HORIZON):
    """For each validation cutoff v: train on cutoffs whose label window ended before v, i.e. c + horizon <= v."""
    out = []
    for v in val_cutoffs:
        tr = [c for c in cutoffs if c + pd.Timedelta(days=horizon) <= v]
        if tr:
            out.append((tr, v))
    return out


def cv_table(model, data, feats, folds):
    """Expanding-window time validation. Returns one row per fold."""
    from sklearn.base import clone
    rows = []
    for tr, v in folds:
        a, b = data[data.cutoff.isin(tr)], data[data.cutoff == v]
        if a.y.nunique() < 2 or b.y.nunique() < 2:
            continue
        m = clone(model).fit(a[feats], a.y)
        rows.append({"val_cutoff": v, "n_train": len(a), "n_val": len(b), **score(b.y, m.predict_proba(b[feats])[:, 1])})
    return pd.DataFrame(rows)
