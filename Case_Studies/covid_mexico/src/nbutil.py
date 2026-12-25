"""Small helpers for the notebooks: paths, text computed from the data, weighted scores and bootstrap ranges."""
import pathlib
import numpy as np
from IPython.display import Markdown, display
from sklearn.metrics import roc_auc_score, average_precision_score
from data import SMOKE


def paths(here):
    proj = here.parent if here.name == "notebooks" else here
    return proj, (pathlib.Path("/tmp/covid_smoke") if SMOKE else proj)


def say(md):
    display(Markdown(md))


def verdict(guess, ok, why):
    say(f"**Guess:** {guess}  \n**Verdict: {'RIGHT' if ok else 'WRONG'}.** {why}")


def rate_ci(k, n):
    """Share with a 95% range (Wilson interval, which stays inside 0 to 1 for rare events)."""
    k, n = np.asarray(k, float), np.maximum(np.asarray(n, float), 1)
    p = k / n; z = 1.96; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, np.maximum(c - h, 0), np.minimum(c + h, 1)


class Results:
    def __init__(self, rep): self.rep = rep
    def __getitem__(self, k): return self.rep.res[k]
    def __setitem__(self, k, v): self.rep.result(k, v)
    def get(self, k, default=None): return self.rep.res.get(k, default)


def auc(y, p, w=None):
    return roc_auc_score(y, p, sample_weight=w)


def brier(y, p, w=None):
    w = np.ones(len(y)) if w is None else w
    return float(np.sum(w * (y - p) ** 2) / np.sum(w))


def brier_skill(y, p, w=None):
    """1 - Brier(model) / Brier(constant rate). 0 = no better than the average risk; 1 = perfect."""
    w = np.ones(len(y)) if w is None else w
    base = np.sum(w * y) / np.sum(w)
    return 1 - brier(y, p, w) / brier(y, np.full(len(y), base), w)


def calib_line(y, p, w=None, bins=10):
    """Observed (weighted) rate against mean prediction in equal-count bins of the prediction."""
    w = np.ones(len(y)) if w is None else w
    o = np.argsort(p, kind="stable"); parts = np.array_split(o, bins)
    return (np.array([np.average(p[i], weights=w[i]) for i in parts]), np.array([np.average(y[i], weights=w[i]) for i in parts]))


def calib_slope(y, p, w=None):
    """Logistic recalibration slope: 1 = the spread of the predicted risks is right, below 1 = predictions are too extreme."""
    from sklearn.linear_model import LogisticRegression
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    m = LogisticRegression(C=1e6, max_iter=200).fit(z, y, sample_weight=w)
    return float(m.coef_[0, 0]), float(m.intercept_[0])


def boot(fn, n, B=300, seed=0):
    """Bootstrap (resample rows with replacement) of any score fn(idx). Returns point, low, high of the 95% range."""
    rs = np.random.RandomState(seed); pt = fn(np.arange(n)); v = []
    for _ in range(B):
        v.append(fn(rs.randint(0, n, n)))
    return float(pt), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def wrate(y, w):
    """Weighted share with a 95% range. The range uses the effective sample size (sum of weights squared over sum of squared weights),
    so heavy weights widen the range."""
    y, w = np.asarray(y, float), np.asarray(w, float); m = w > 0
    if m.sum() == 0: return np.nan, np.nan, np.nan
    y, w = y[m], w[m]; p = float(np.sum(w * y) / np.sum(w)); ne = float(w.sum() ** 2 / np.sum(w ** 2)); h = 1.96 * np.sqrt(max(p * (1 - p), 1e-9) / ne)
    return p, max(p - h, 0.0), min(p + h, 1.0)


def score(y, p, w=None):
    """All yardsticks in one dict. mean_pred and observed are the weighted average predicted risk and the weighted observed share (they should match)."""
    w = np.ones(len(y)) if w is None else w
    return {"auc": auc(y, p, w), "brier_skill": brier_skill(y, p, w), "mean_pred": float(np.average(p, weights=w)), "observed": float(np.average(y, weights=w))}


def top_capture(y, p, w, frac=0.1):
    """Share of all (weighted) deaths found among the riskiest `frac` of people (weighted)."""
    o = np.argsort(-p, kind="stable"); cw = np.cumsum(w[o]) / w.sum(); k = np.searchsorted(cw, frac)
    return float((w[o][:k + 1] * y[o][:k + 1]).sum() / (w * y).sum())


def boot_paired(stat, n, B=300, seed=0):
    """Bootstrap where one resample is shared by every number in the vector stat(idx), so differences between models are paired.
    Returns (point estimate vector, array of shape B x k)."""
    rs = np.random.RandomState(seed); pt = np.asarray(stat(np.arange(n)), float)
    return pt, np.array([stat(rs.randint(0, n, n)) for _ in range(B)])


def rng95(v):
    return np.percentile(v, [2.5, 97.5], axis=0)
