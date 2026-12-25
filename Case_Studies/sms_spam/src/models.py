"""Models, cost arithmetic and cluster-grouped validation for the SMS spam question."""
import re, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline, make_union
from lightgbm import LGBMClassifier
from data import prep, SEED

# What a mistake costs, in "missed spam units". A spam that reaches the inbox costs 1 (a few seconds and some annoyance).
# A real message that is blocked costs 10 (a lost bank code, a missed lift, a friend who thinks they are ignored).
# The 10 is an assumption of this study; the cost figures also show other values.
C_MISS, C_BLOCK = 1.0, 10.0
RATIOS = [1, 3, 10, 30, 100]   # cost of blocking a real message, in units of one missed spam


class Handmade(BaseEstimator, TransformerMixin):
    """Ten counts a person could write down: length, digits, capitals, marks, long numbers, links, money signs."""
    names = ["chars", "words", "digits", "longest digit run", "capital share", "exclamation marks", "question marks",
             "has link", "has money sign", "long numbers"]
    def fit(self, X, y=None): return self
    def transform(self, X):
        rows = []
        for t in X:
            letters = [c for c in t if c.isalpha()]
            rows.append([len(t), len(t.split()), sum(c.isdigit() for c in t),
                         max([len(m) for m in re.findall(r"\d+", t)] or [0]),
                         sum(c.isupper() for c in letters) / max(len(letters), 1), t.count("!"), t.count("?"),
                         int(bool(re.search(r"https?://|www\.|\.com|\.co\.uk", t.lower()))),
                         int(bool(re.search(r"[£$€]", t))), len(re.findall(r"\d{5,}", t))])
        return sp.csr_matrix(np.array(rows, float))


SLANG = ["u", "ur", "lor", "gonna", "wat", "da", "ok", "lol", "hor", "leh", "dun", "wif", "n", "k", "wanna", "dat", "den", "abt", "cos", "juz"]


def prep_shout(t):
    """prep() plus one extra word for every capitalised shout of 3+ letters, so case information is kept."""
    return prep(t) + " " + " ".join("shoutedword" for w in re.findall(r"\b[A-Z]{3,}\b", t))


def prep_raw(t):
    """Only lower case: every number stays as its own word (no number shapes)."""
    return t.lower()


def words(ngram=(1, 2), min_df=2, max_features=None, **kw):
    return TfidfVectorizer(preprocessor=prep, ngram_range=ngram, min_df=min_df, max_features=max_features, sublinear_tf=True, **kw)


def chars(rng=(2, 5), min_df=3):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=rng, min_df=min_df, sublinear_tf=True, lowercase=True)


def nb(alpha=0.1, **kw):
    return make_pipeline(words(**kw), MultinomialNB(alpha=alpha))


def lr_words(C=10.0, **kw):
    return make_pipeline(words(**kw), LogisticRegression(C=C, max_iter=1000, solver="liblinear"))


def lr_chars(C=10.0):
    return make_pipeline(chars(), LogisticRegression(C=C, max_iter=1000, solver="liblinear"))


def boosted(n_estimators=150, num_leaves=15, learning_rate=0.08, n_jobs=1, handmade=True, **kw):
    feats = make_union(words((1, 1), 3, 1500), Handmade()) if handmade else words((1, 1), 3, 1500)
    return make_pipeline(feats, LGBMClassifier(n_estimators=n_estimators, num_leaves=num_leaves, learning_rate=learning_rate,
                                               min_child_samples=5, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                                               random_state=SEED, n_jobs=n_jobs, verbose=-1, **kw))


def zoo(n_jobs=1):
    return {"Naive Bayes": nb(), "Logistic regression": lr_words(), "Logistic regression (letters)": lr_chars(), "Boosted trees": boosted(n_jobs=n_jobs)}


def score(model, X):
    return model.predict_proba(X)[:, 1]


def oof(model, X, y, fold_list):
    """Out-of-fold spam scores and per-fold AUC. X is a Series of texts."""
    X = pd.Series(np.asarray(X, dtype=object)); y = np.asarray(y); p = np.zeros(len(y)); aucs = []
    for a, b in fold_list:
        m = clone(model).fit(X.iloc[a], y[a]); p[b] = score(m, X.iloc[b]); aucs.append(roc_auc_score(y[b], p[b]))
    return p, np.array(aucs)


def confusion(y, p, t):
    y = np.asarray(y); f = np.asarray(p) >= t
    return int(((y == 1) & f).sum()), int(((y == 0) & f).sum()), int(((y == 1) & ~f).sum()), int(((y == 0) & ~f).sum())  # caught, blocked real, missed, passed real


def cost_per_1000(y, p, t, c_block=C_BLOCK, c_miss=C_MISS):
    tp, fp, fn, tn = confusion(y, p, t)
    return 1000 * (c_block * fp + c_miss * fn) / len(y)


def best_threshold(y, p, c_block=C_BLOCK, c_miss=C_MISS):
    """Threshold with the lowest cost over all distinct scores. Returns (threshold, cost per 1,000)."""
    y = np.asarray(y); p = np.asarray(p); order = np.argsort(-p); ps = p[order]; ys = y[order]
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys); fn = ys.sum() - tp
    cost = 1000 * (c_block * fp + c_miss * fn) / len(y)
    cost = np.r_[1000 * c_miss * ys.sum() / len(y), cost]          # flag nothing
    th = np.r_[ps[0] + 1e-9, ps]
    i = int(np.argmin(cost)); t = th[i]
    # sit halfway between this score and the next lower one so a tie does not decide the answer
    nxt = ps[i] if i < len(ps) else 0.0
    return float((t + nxt) / 2) if i > 0 else float(t), float(cost[i])


def threshold_for_block_rate(y, p, budget):
    """Lowest threshold whose false-block rate on real messages stays at or under the budget."""
    ham = np.sort(np.asarray(p)[np.asarray(y) == 0])[::-1]
    k = int(np.floor(budget * len(ham)))              # this many real messages may be blocked
    return float(ham[k] + 1e-12) if k < len(ham) else 0.0


def catch_at_budget(y, p, budget):
    t = threshold_for_block_rate(y, p, budget); tp, fp, fn, tn = confusion(y, p, t)
    return tp / max(tp + fn, 1), fp / max(fp + tn, 1), t


def precision_at_share(recall, block_rate, share):
    """Precision if spam were `share` of all traffic, with the same catch and false-block rates."""
    tp = recall * share; fp = block_rate * (1 - share)
    return tp / max(tp + fp, 1e-12)


def timing(model, X, y, Xt):
    t = time.time(); m = clone(model).fit(X, y); fit = time.time() - t
    t = time.time(); score(m, Xt); pred = (time.time() - t) / len(Xt) * 1000
    return m, fit, pred
