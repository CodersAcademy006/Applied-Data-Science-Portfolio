"""Models and weighted scoring. The sample keeps every fraud but only a share of normals, so every score takes the weight column w."""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
BUDGET = 0.005       # an analyst team can look at the top 0.5% of in-scope transactions (real traffic, not sample rows)
FOLDS = [(300, 400), (400, 500), (500, 600)]   # (train up to step a, validate on steps a+1..b): forward in time, never backward


def slog(X):
    return np.sign(X) * np.log1p(np.abs(X))


def zoo(n_jobs=1):
    return {
        "Logistic regression": make_pipeline(SimpleImputer(strategy="median"), FunctionTransformer(slog), StandardScaler(), LogisticRegression(max_iter=300, C=1.0)),
        "Random forest": RandomForestClassifier(60, max_depth=12, min_samples_leaf=5, max_samples=0.3, n_jobs=n_jobs, random_state=SEED),
        "Boosted trees": HistGradientBoostingClassifier(max_depth=4, learning_rate=0.1, max_iter=150, random_state=SEED),
        "Small tree (4 leaves)": DecisionTreeClassifier(max_leaf_nodes=4, random_state=SEED),
    }


def topk(y, p, w, share=BUDGET):
    """Review the highest-scored transactions until `share` of REAL traffic is used up. Returns (recall, precision) in real-traffic terms."""
    y, p, w = np.asarray(y), np.asarray(p), np.asarray(w, float)
    o = np.argsort(-p, kind="stable"); cw = np.cumsum(w[o]); cf = np.cumsum((w * y)[o])
    i = min(np.searchsorted(cw, share * w.sum()), len(o) - 1)
    return float(cf[i] / (w * y).sum()), float(cf[i] / cw[i])


def score(y, p, w):
    """auc = chance a fraud outranks a normal. pr = average precision (area under precision-recall, honest when fraud is rare)."""
    r, pr = topk(y, p, w)
    return {"pr": average_precision_score(y, p, sample_weight=w), "auc": roc_auc_score(y, p, sample_weight=w), "recall_at_budget": r, "precision_at_budget": pr}


def fit(model, d, cols):
    """Trained on sample rows as they are (every fraud, a share of normals). Weights are used for scoring, not training."""
    return clone(model).fit(d[cols], d.is_fraud)


def cv(model, dev, cols, folds=FOLDS, train_from=0):
    """Forward-chaining folds on the hour counter. Returns one scored row per fold (weighted metrics)."""
    rows = []
    for a, b in folds:
        tr, va = dev[(dev.step <= a) & (dev.step > train_from)], dev[(dev.step > a) & (dev.step <= b)]
        if tr.is_fraud.nunique() < 2 or va.is_fraud.sum() < 2:
            continue
        m = fit(model, tr, cols)
        rows.append({"fold": f"{a + 1}-{b}", "n_train": len(tr), **score(va.is_fraud, m.predict_proba(va[cols])[:, 1], va.w)})
    return pd.DataFrame(rows)


def to_real_prob(p, share):
    """A model trained on a sample with `share` of the normals over-states the fraud odds by 1/share. This puts them back."""
    return p * share / (p * share + (1 - p))


def boot(y, p, w, fn, n=200, seed=SEED):
    """Resample rows with replacement n times and recompute fn(y, p, w). Returns the array of results."""
    r = np.random.default_rng(seed); y, p, w = map(np.asarray, (y, p, w)); out = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if y[i].sum() > 0:
            out.append(fn(y[i], p[i], w[i]))
    return np.array(out)


def rule_table(tree, d, cols):
    """One line per leaf of a small tree: the if-then rule in words, real-scale precision and how much fraud it holds."""
    t = tree.tree_; leaf = tree.apply(d[cols]); tot = (d.w * d.is_fraud).sum(); rows = []
    def walk(n, conds):
        if t.children_left[n] == -1:
            m = leaf == n; wm = d.w[m].sum(); wf = (d.w * d.is_fraud)[m].sum()
            rows.append({"rule": " and ".join(conds) or "everything", "real_rows": wm, "precision": wf / wm if wm else np.nan, "share_of_all_fraud": wf / tot})
            return
        f, th = cols[t.feature[n]], t.threshold[n]
        walk(t.children_left[n], conds + [f"{f} <= {th:.4g}"]); walk(t.children_right[n], conds + [f"{f} > {th:.4g}"])
    walk(0, [])
    return pd.DataFrame(rows).sort_values("precision", ascending=False).reset_index(drop=True)
