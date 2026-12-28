"""Model ladder, scores, bootstrap, calibration and a hand-written partial dependence. Plain scikit-learn + LightGBM."""
import hashlib, os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, brier_score_loss
from sklearn.model_selection import GroupKFold
from sklearn.naive_bayes import MultinomialNB
import lightgbm as lgb
from features import POS, NEG, hand_features, FEATS

CACHE = Path(__file__).resolve().parents[1] / "data" / "cache"
SEED = 42
CHAR_ROWS, CHAR_CHARS = 30000, 500       # ponytail: char model trains on at most 30k rows of the first 500 chars (memory + time on 1 CPU)


def cached(name, fn):
    CACHE.mkdir(parents=True, exist_ok=True); f = CACHE / f"{name}.joblib"
    if f.exists(): return joblib.load(f)
    v = fn(); joblib.dump(v, f); return v


def scores(y, p, thr=.5):
    """Plain scores for the positive class (1 = positive review). 'neg' = the minority class."""
    y = np.asarray(y); p = np.asarray(p); h = (p >= thr).astype(int)
    return {"accuracy": accuracy_score(y, h), "balanced_acc": balanced_accuracy_score(y, h),
            "f1_neg": f1_score(1 - y, 1 - h, zero_division=0), "auc": roc_auc_score(y, p) if len(set(y)) > 1 else np.nan,
            "brier": brier_score_loss(y, np.clip(p, 0, 1))}


# ---- rung 1: word-count rules ----
def rule_p(text, pos=POS, neg=NEG):
    """Count strong positive words minus strong negative words. Ties go to positive (the common class)."""
    low = text.str.lower()
    d = low.str.count(r"\b(?:" + "|".join(pos) + r")\b") - low.str.count(r"\b(?:" + "|".join(neg) + r")\b")
    return 1 / (1 + np.exp(-d.to_numpy(dtype=float))), d.to_numpy()


def pick_words(texts, y, k, min_count=30, max_features=20000):
    """Pick the k words with the biggest gap in use between positive and negative reviews, on TRAIN only."""
    from sklearn.feature_extraction.text import CountVectorizer
    cv = CountVectorizer(binary=True, max_features=max_features, min_df=min_count); X = cv.fit_transform(texts); y = np.asarray(y)
    pos = np.asarray(X[y == 1].mean(0)).ravel() + 1e-4; neg = np.asarray(X[y == 0].mean(0)).ravel() + 1e-4
    lo = np.log(pos / neg); w = np.array(cv.get_feature_names_out())
    o = np.argsort(lo); return list(w[o[-k:]]), list(w[o[:k]])


# ---- rung 2-4: text models ----
def tfidf(max_features=20000, ngram=(1, 2), min_df=3, **kw):
    return TfidfVectorizer(max_features=max_features, ngram_range=ngram, min_df=min_df, sublinear_tf=True, dtype=np.float32, **kw)


class OneClass:
    """Stand-in when a training slice holds a single class (small slices of the real file can): predicts that class's share."""
    def __init__(self, y): self.share = float(np.mean(y))
    def predict_proba(self, X):
        n = X.shape[0]; return np.column_stack([np.full(n, 1 - self.share), np.full(n, self.share)])


def fit_lr(tr_text, y, C=2.0, class_weight=None, **vkw):
    v = tfidf(**vkw); X = v.fit_transform(tr_text)
    if len(set(np.asarray(y))) < 2: return v, OneClass(y)
    m = LogisticRegression(C=C, solver="liblinear", class_weight=class_weight).fit(X, y); return v, m


def p_lr(vm, text): return vm[1].predict_proba(vm[0].transform(text))[:, 1]


def fit_nb(tr_text, y, alpha=.3, **vkw):
    v = tfidf(**vkw); X = v.fit_transform(tr_text)
    return v, (OneClass(y) if len(set(np.asarray(y))) < 2 else MultinomialNB(alpha=alpha).fit(X, y))


def fit_char(tr_text, y, C=2.0, seed=SEED):
    r = np.random.default_rng(seed); i = r.choice(len(tr_text), min(CHAR_ROWS, len(tr_text)), replace=False)
    v = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), max_features=50000, min_df=5, sublinear_tf=True, dtype=np.float32)
    X = v.fit_transform(tr_text.iloc[i].str.slice(0, CHAR_CHARS)); yy = np.asarray(y)[i]
    return v, (OneClass(yy) if len(set(yy)) < 2 else LogisticRegression(C=C, solver="liblinear").fit(X, yy))


def p_char(vm, text): return vm[1].predict_proba(vm[0].transform(text.str.slice(0, CHAR_CHARS)))[:, 1]


# ---- rung 5: boosted trees on hand-made features ----
def fit_gbm(F, y, n=200, leaves=15, seed=SEED, cols=None):
    cols = cols or list(F.columns)
    return lgb.LGBMClassifier(n_estimators=n, num_leaves=leaves, learning_rate=.08, min_child_samples=30, subsample=.8, subsample_freq=1,
                              colsample_bytree=.8, random_state=seed, n_jobs=2, verbose=-1).fit(F[cols], y), cols


def p_gbm(mc, F): return mc[0].predict_proba(F[mc[1]])[:, 1]


# ---- the whole ladder on one train/test pair ----
LADDER = ["Always positive", "Word rule (hand list)", "Word rule (picked from train)", "Naive Bayes (tf-idf)", "Logistic regression (tf-idf)",
          "Logistic regression (characters)", "Boosted trees (hand features)"]


def run_ladder(tr, te, feats_tr=None, feats_te=None, rungs=None):
    """tr/te are tables with text and y. Returns {rung: probability of positive on te}."""
    rungs = rungs or LADDER; out = {}
    ft = feats_tr if feats_tr is not None else None; fe = feats_te if feats_te is not None else None
    for r in rungs:
        if r == "Always positive": out[r] = np.full(len(te), .99)
        elif r == "Word rule (hand list)": out[r] = rule_p(te.text)[0]
        elif r == "Word rule (picked from train)":
            pos, neg = pick_words(tr.text, tr.y, 10); out[r] = rule_p(te.text, pos, neg)[0]
        elif r == "Naive Bayes (tf-idf)": out[r] = _nb(tr, te)
        elif r == "Logistic regression (tf-idf)": out[r] = p_lr(fit_lr(tr.text, tr.y), te.text)
        elif r == "Logistic regression (characters)": out[r] = p_char(fit_char(tr.text, tr.y), te.text)
        elif r == "Boosted trees (hand features)":
            ft = hand_features(tr.text) if ft is None else ft; fe = hand_features(te.text) if fe is None else fe
            out[r] = p_gbm(fit_gbm(ft, tr.y), fe)
    return out


def _nb(tr, te):
    v, m = fit_nb(tr.text, tr.y); return m.predict_proba(v.transform(te.text))[:, 1]


def group_folds(groups, k=3, seed=SEED):
    """GroupKFold with a shuffle of group labels so folds are not ordered by user id."""
    g = pd.Series(groups); u = g.unique(); r = np.random.default_rng(seed); m = dict(zip(u, r.permutation(len(u))))
    return list(GroupKFold(k).split(np.zeros(len(g)), groups=g.map(m).to_numpy()))


# ---- uncertainty, calibration, partial dependence ----
def bootstrap(y, p, fn, n=200, seed=SEED):
    """Redraw the exam rows with replacement n times; return (point, low, high) of the 95% range. Single-class redraws are skipped."""
    y = np.asarray(y); p = np.asarray(p); r = np.random.default_rng(seed); v = []
    for _ in range(n):
        i = r.integers(0, len(y), len(y))
        if len(set(y[i])) < 2: continue
        v.append(fn(y[i], p[i]))
    return fn(y, p), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def reliability(y, p, bins=10):
    """Equal-size bins by predicted probability: (mean predicted, share actually positive, count). Expected calibration error is the
    count-weighted average gap between the two."""
    y = np.asarray(y); p = np.asarray(p); q = pd.qcut(p, bins, duplicates="drop"); d = pd.DataFrame({"y": y, "p": p, "q": q})
    g = d.groupby("q", observed=True).agg(p=("p", "mean"), y=("y", "mean"), n=("y", "size"))
    return g.p.to_numpy(), g.y.to_numpy(), g.n.to_numpy(), float((g.n * (g.p - g.y).abs()).sum() / g.n.sum())


def pdp(predict, X, col, grid):
    """Set one column to each grid value for every row, average the predictions."""
    out = []
    for v in grid:
        Z = X.copy(); Z[col] = v; out.append(float(np.mean(predict(Z))))
    return np.array(out)


def ladder_cv(t, k=3):
    """Every rung on k folds grouped by user. Returns (per-fold scores, out-of-fold probability per rung, folds)."""
    t = t.reset_index(drop=True); folds = group_folds(t.user.to_numpy(), k); F = hand_features(t.text)
    rows, oof = [], {r: np.zeros(len(t)) for r in LADDER}
    for i, (a, b) in enumerate(folds):
        tr, te = t.iloc[a], t.iloc[b]; out = run_ladder(tr, te, F.iloc[a], F.iloc[b])
        for r, p in out.items():
            oof[r][b] = p; rows.append({"fold": i, "rung": r, "majority": float(max(te.y.mean(), 1 - te.y.mean())), **scores(te.y, p)})
    return pd.DataFrame(rows), oof, folds
