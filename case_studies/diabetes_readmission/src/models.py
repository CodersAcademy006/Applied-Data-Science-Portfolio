"""Model zoo, metrics and patient-grouped cross-validation. Target: readmitted within 30 days (1) or not (0)."""
import os
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, make_column_selector as sel
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NJ = int(os.environ.get("NJOBS", 2))   # 2 on the Mac, more on Kaggle
PREC = 0.20     # stated precision: of every 5 patients flagged, at least 1 is a true 30-day readmission
TOPK = 0.10     # stated capacity: a care team can follow up the riskiest 10% of discharges


def lgbm(**kw):
    import lightgbm as lgb
    p = dict(n_estimators=300, learning_rate=.03, num_leaves=8, min_child_samples=100, subsample=.8, subsample_freq=1,
             colsample_bytree=.7, reg_lambda=5, random_state=SEED, n_jobs=NJ, verbose=-1)
    p.update(kw); return lgb.LGBMClassifier(**p)


def onehot_lr(C=.05, **kw):
    ct = ColumnTransformer([("n", StandardScaler(), sel(dtype_include="number")),
                            ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=30), sel(dtype_include="category"))])
    return make_pipeline(ct, LogisticRegression(C=C, max_iter=400, **kw))


def zoo():
    ordc = ColumnTransformer([("c", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), sel(dtype_include="category"))],
                             remainder="passthrough")
    return {
        "Guess the base rate": DummyClassifier(strategy="prior"),
        "Shallow decision tree": make_pipeline(ordc, DecisionTreeClassifier(max_depth=4, min_samples_leaf=200, random_state=SEED)),
        "Logistic regression": onehot_lr(),
        "Random forest": make_pipeline(ordc, RandomForestClassifier(150, min_samples_leaf=40, max_features=.4, max_samples=.5, n_jobs=NJ, random_state=SEED)),
        "HistGradBoost": HistGradientBoostingClassifier(max_iter=200, learning_rate=.04, max_leaf_nodes=8, min_samples_leaf=100,
                                                        l2_regularization=5, categorical_features="from_dtype", random_state=SEED),
        "LightGBM": lgbm(),
    }


def recall_at_precision(y, p, prec=PREC):
    pr, rc, _ = precision_recall_curve(y, p)
    ok = pr[:-1] >= prec
    return float(rc[:-1][ok].max()) if ok.any() else 0.0


def recall_at_topk(y, p, k=TOPK):
    y, p = np.asarray(y), np.asarray(p)
    n = int(round(k * len(y))); idx = np.argsort(-p)[:n]
    return float(y[idx].sum() / y.sum())


def scores(y, p):
    """ROC-AUC, PR-AUC, recall at a stated precision, recall in the riskiest 10%, Brier score."""
    y, p = np.asarray(y), np.asarray(p)
    return {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
            "recall_at_prec20": recall_at_precision(y, p), "recall_top10": recall_at_topk(y, p), "brier": float(brier_score_loss(y, p))}


def same_order(table, cols, ref="PR-AUC"):
    """Which of `cols` rank the rows of `table` in exactly the same order as column `ref`."""
    want = list(table[ref].sort_values().index)
    return [c for c in cols if list(table[c].sort_values().index) == want]


def split(df, seed=SEED):
    """Row positions (train, test) for a hold-out set of about 20% of PATIENTS (all of a patient's rows stay together), keeping the readmission rate level."""
    return next(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(df, df.y, df.patient_nbr))


def cv_oof(model, X, y, groups, k=5, seed=SEED, fit_kw=None):
    """Patient-grouped k-fold. Returns (one row of scores per fold, out-of-fold predictions)."""
    oof, rows = np.zeros(len(y)), []
    for tr, te in StratifiedGroupKFold(k, shuffle=True, random_state=seed).split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr], **(fit_kw or {}))
        oof[te] = m.predict_proba(X.iloc[te])[:, 1]; rows.append(scores(y.iloc[te], oof[te]))
    return pd.DataFrame(rows), oof
