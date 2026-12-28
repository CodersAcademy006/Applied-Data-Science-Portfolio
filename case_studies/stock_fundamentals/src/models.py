"""Models, scores and the company-level bootstrap used by every notebook."""
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss

SEED = 7


def hgb(max_iter=120, lr=0.08, depth=4, leaf=60, l2=1.0):
    """Boosted trees. Missing values are handled inside the model, which matters here because most columns are often empty."""
    return HistGradientBoostingClassifier(max_iter=max_iter, learning_rate=lr, max_depth=depth, min_samples_leaf=leaf,
                                          l2_regularization=l2, random_state=SEED, early_stopping=False)


def logit(C=0.3):
    """Straight-line model: fills gaps with the training median, rescales, then fits."""
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=300))


def p_clip(p):
    return np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)


def scores(y, p):
    """AUC (ranking quality: 0.5 coin flip, 1 perfect), log loss and Brier score (both lower is better), accuracy at 0.5."""
    y, p = np.asarray(y, float), p_clip(p)
    return dict(auc=roc_auc_score(y, p), logloss=log_loss(y, p), brier=brier_score_loss(y, p), acc=float(((p > .5) == (y > .5)).mean()))


def persistence(train, test):
    """The simple rule: next filing is profitable if this one was. Probabilities come from the training period's own switch rates."""
    t = train[train.ni_pos.notna()]
    r = t.groupby("ni_pos").y.mean()
    return test.ni_pos.map(r).fillna(t.y.mean()).values


def cluster_boot(y, p, groups, fn, n=300, seed=SEED):
    """95% range for a score by resampling whole companies (a company's filings are related, so single rows would give a range that is too narrow)."""
    rs = np.random.RandomState(seed)
    y, p = np.asarray(y), np.asarray(p)
    codes, uniq = pd.factorize(groups)
    idx = [np.where(codes == i)[0] for i in range(len(uniq))]
    out = []
    for _ in range(n):
        pick = rs.randint(0, len(idx), len(idx))
        ii = np.concatenate([idx[i] for i in pick])
        out.append(fn(y[ii], p[ii]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def auc_fn(y, p):
    return roc_auc_score(y, p)


def ll_fn(y, p):
    return log_loss(y, p_clip(p))


def paired_boot(y, pa, pb, groups, fn, n=300, seed=SEED):
    """Range for score(a) - score(b) on the same rows and same resampled companies."""
    rs = np.random.RandomState(seed)
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    codes, uniq = pd.factorize(groups)
    idx = [np.where(codes == i)[0] for i in range(len(uniq))]
    out = []
    for _ in range(n):
        pick = rs.randint(0, len(idx), len(idx))
        ii = np.concatenate([idx[i] for i in pick])
        out.append(fn(y[ii], pa[ii]) - fn(y[ii], pb[ii]))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def calib_table(y, p, bins=10):
    q = pd.qcut(pd.Series(p), bins, duplicates="drop")
    g = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)}).groupby(q.values, observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return g.reset_index(drop=True)


def rolling_windows(dev, years=(2015, 2016, 2017, 2018)):
    """Expanding-window folds. For validation year Y the training rows are filings whose next filing is before Jan 1 of Y."""
    out = []
    for Y in years:
        s, e = pd.Timestamp(f"{Y}-01-01"), pd.Timestamp(f"{Y+1}-01-01")
        tr = dev[dev.next_fd < s]
        va = dev[(dev.fd >= s) & (dev.fd < e)]
        out.append((Y, tr.index.values, va.index.values))
    return out
