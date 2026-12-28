"""Model zoo, scoring and time-based cross-validation."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CAT, NUM

SEED = 42
import os
NJ = 1 if os.environ.get("HOTEL_SMOKE") == "1" else 4   # one thread in smoke runs on the Mac, four on Kaggle


def scores(y, p):
    """AUC = chance a random cancelled booking is ranked above a random kept one (0.5 = coin flip, 1 = perfect).
    PR-AUC = precision/recall summary that cares about the cancelled class. Brier = mean squared gap between
    the probability and what happened (lower better). Log loss punishes confident wrong answers."""
    y, p = np.asarray(y), np.clip(np.asarray(p), 1e-6, 1 - 1e-6)
    return {"auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p), "brier": brier_score_loss(y, p), "logloss": log_loss(y, p)}


def month_folds(df, k=5, min_train_months=8):
    """Expanding-window folds on arrival month: train on everything before a block of months, test on the block."""
    ym = (df.arrival_date.dt.year * 12 + df.arrival_date.dt.month).values
    months = np.sort(np.unique(ym)); first = months[min_train_months:]
    blocks = np.array_split(first, k)
    for b in blocks:
        yield np.where(ym < b[0])[0], np.where(np.isin(ym, b))[0], f"{(b[0]-1)//12}-{(b[0]-1)%12+1:02d} to {(b[-1]-1)//12}-{(b[-1]-1)%12+1:02d}"


def logit(cols_num=NUM, cols_cat=CAT, C=1.0):
    pre = ColumnTransformer([("n", StandardScaler(), cols_num), ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=20), cols_cat)])
    return make_pipeline(pre, LogisticRegression(C=C, max_iter=500))


def lgbm(**kw):
    import lightgbm as lgb
    p = dict(n_estimators=300, learning_rate=.05, num_leaves=31, subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=SEED, n_jobs=NJ, verbose=-1)
    p.update(kw); return lgb.LGBMClassifier(**p)


def forest(**kw):
    p = dict(n_estimators=150, min_samples_leaf=5, n_jobs=NJ, random_state=SEED); p.update(kw)
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import OrdinalEncoder
    pre = ColumnTransformer([("n", "passthrough", NUM), ("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CAT)])
    return make_pipeline(pre, RandomForestClassifier(**p))


def baseline():
    return DummyClassifier(strategy="prior")


def cv_scores(make_model, df, cols, target="is_canceled", k=5):
    """Time-ordered CV: returns one row of scores per fold."""
    from sklearn.base import clone
    rows = []
    for tr, te, lab in month_folds(df, k):
        m = make_model().fit(df.iloc[tr][cols], df.iloc[tr][target])
        r = scores(df.iloc[te][target], m.predict_proba(df.iloc[te][cols])[:, 1]); r["fold"] = lab; r["n_train"] = len(tr); rows.append(r)
    return pd.DataFrame(rows)
