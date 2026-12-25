"""Pipelines, repeated grouped cross-validation, metrics and bootstrap ranges for the review models."""
import time
import numpy as np
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

SEEDS = (0, 1, 2)                       # three different 5-fold shuffles of the dev data
VEC = dict(sublinear_tf=True, min_df=2)   # default word vectorizer: damp repeated words, drop words seen in only one review
STYLE_COLS = ["n_words", "n_exclaim", "n_question", "n_ellipsis", "caps_ratio", "n_allcaps", "n_emoji", "n_stretch", "n_digits",
              "n_negation", "n_contrast", "n_lower_i", "starts_lower", "avg_word_len", "type_token"]
APOS = r"(?u)[A-Za-z]+(?:'[A-Za-z]+)?|[!?]"       # keeps don't as one word and keeps ! and ? as words


def vec(**kw):
    return TfidfVectorizer(**{**VEC, **kw})


def lr(C=1.0, vec_kw=None, cw=None):
    return Pipeline([("v", vec(**(vec_kw or {}))), ("m", LogisticRegression(C=C, max_iter=3000, class_weight=cw))])


def prob(m, X):
    """Probability of 'positive'. Models without predict_proba give a logistic squash of the decision value (fine for ranking and accuracy)."""
    if hasattr(m, "predict_proba"):
        return m.predict_proba(X)[:, 1]
    return 1 / (1 + np.exp(-m.decision_function(X)))


def cv_oof(make, X, y, groups, seeds=SEEDS, k=5, transform_train=None):
    """Out-of-fold probabilities, one row per shuffle seed. Each review is predicted by a model that never saw it or its near-copies."""
    y = np.asarray(y); P = np.zeros((len(seeds), len(y))); t0 = time.time(); nfit = 0
    for si, s in enumerate(seeds):
        for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=s).split(np.zeros(len(y)), y, groups):
            Xtr, ytr = X.iloc[tr], y[tr]
            if transform_train: Xtr, ytr = transform_train(Xtr, ytr, s)
            m = make(); m.fit(Xtr, ytr); P[si, te] = prob(m, X.iloc[te]); nfit += 1
    return P, (time.time() - t0) / max(nfit, 1)


def metrics(y, p):
    y = np.asarray(y); p = np.asarray(p); pred = (p >= .5).astype(int)
    return dict(acc=accuracy_score(y, pred), f1=f1_score(y, pred, average="macro"), auc=roc_auc_score(y, p),
                logloss=log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), brier=brier_score_loss(y, p))


def correct(P, y):
    """Per-review share of repeats in which the model was right (0, 1/3, 2/3 or 1 for three seeds)."""
    return ((P >= .5).astype(int) == np.asarray(y)).mean(0)


def boot(c, B=1000, seed=0):
    """95% range of the mean of c by resampling reviews."""
    rng = np.random.default_rng(seed); idx = rng.integers(0, len(c), (B, len(c))); m = c[idx].mean(1)
    return c.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def boot_diff(ca, cb, B=1000, seed=0):
    return boot(ca - cb, B, seed)


def mean_metrics(P, y):
    ms = [metrics(y, p) for p in P]
    return {k: float(np.mean([m[k] for m in ms])) for k in ms[0]}


def ece(y, p, bins=10):
    """Expected calibration error: weighted gap between stated confidence and actual hit rate over equal-width bins."""
    y = np.asarray(y); p = np.asarray(p); conf = np.maximum(p, 1 - p); hit = ((p >= .5).astype(int) == y)
    b = np.minimum((conf * bins).astype(int), bins - 1); out = 0.0
    for i in range(bins):
        m = b == i
        if m.any(): out += m.mean() * abs(hit[m].mean() - conf[m].mean())
    return float(out)


class SVDEmbed(BaseEstimator, TransformerMixin):
    """A small embedding learned from the reviews themselves: TF-IDF followed by a truncated SVD (also called LSA), then length-normalised."""
    def __init__(self, k=100, seed=0): self.k, self.seed = k, seed
    def fit(self, X, y=None):
        self.svd_ = TruncatedSVD(self.k, random_state=self.seed).fit(X); return self
    def transform(self, X):
        Z = self.svd_.transform(X); n = np.linalg.norm(Z, axis=1, keepdims=True); return Z / np.maximum(n, 1e-9)


def lsa_lr(k=100, C=10.0):
    return Pipeline([("v", vec()), ("e", SVDEmbed(k)), ("m", LogisticRegression(C=C, max_iter=3000))])


def with_style(C=1.0, vec_kw=None):
    ct = ColumnTransformer([("t", vec(**(vec_kw or {})), "text"), ("s", StandardScaler(), STYLE_COLS)])
    return Pipeline([("f", ct), ("m", LogisticRegression(C=C, max_iter=3000))])


def style_only(C=1.0):
    ct = ColumnTransformer([("s", StandardScaler(), STYLE_COLS)])
    return Pipeline([("f", ct), ("m", LogisticRegression(C=C, max_iter=3000))])


def build(pick, C, k):
    """Rebuild the model named in reports/final_config.json (written by notebook 02)."""
    if pick.startswith("LSA"): return lsa_lr(k)
    if "style" in pick: return with_style(C)
    if "char" in pick:
        return Pipeline([("v", FeatureUnion([("w", vec()), ("c", vec(analyzer="char_wb", ngram_range=(3, 5), max_features=40000))])), ("m", LogisticRegression(C=C, max_iter=3000))])
    if "2-word" in pick: return lr(C, vec_kw=dict(ngram_range=(1, 2)))
    return lr(C)
