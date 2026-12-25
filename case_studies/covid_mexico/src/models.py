"""Models used in the study: plain ones first, then boosted trees. All accept sample weights."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import lightgbm as lgb


class Logit:
    """Logistic regression on standardised columns (age gets a square term, so the curve can bend)."""
    def __init__(self, cols, C=1.0): self.cols, self.C = cols, C
    def _x(self, df):
        X = df[self.cols].astype(float).drop(columns=[c for c in ["sector", "state"] if c in self.cols]).copy()
        X = X.fillna(self.med.reindex(X.columns))
        X["age2"] = X.EDAD ** 2
        return X
    def fit(self, df, y, w=None):
        base = df[self.cols].astype(float).drop(columns=[c for c in ["sector", "state"] if c in self.cols])
        self.med = base.median()
        X = self._x(df); self.sc = StandardScaler().fit(X)
        self.m = LogisticRegression(C=self.C, max_iter=300).fit(self.sc.transform(X), y, sample_weight=w); self.names = list(X.columns)
        return self
    def predict(self, df): return self.m.predict_proba(self.sc.transform(self._x(df)))[:, 1]
    def coef(self): return pd.Series(self.m.coef_[0], index=self.names)


class GBM:
    """LightGBM with a small number of trees; sector and state are treated as categories."""
    def __init__(self, cols, leaves=15, rounds=150, lr=0.06, min_leaf=60, seed=7):
        self.cols = cols; self.p = dict(num_leaves=leaves, n_estimators=rounds, learning_rate=lr, min_child_samples=min_leaf, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.8, reg_lambda=2.0, n_jobs=1, random_state=seed, verbose=-1)
    def _x(self, df):
        X = df[self.cols].copy()
        for c in ["sector", "state"]:
            if c in X: X[c] = X[c].astype("category") if not hasattr(self, "cats") else pd.Categorical(X[c], categories=self.cats[c])
        return X
    def fit(self, df, y, w=None):
        self.cats = {c: sorted(df[c].dropna().unique()) for c in ["sector", "state"] if c in self.cols}
        self.m = lgb.LGBMClassifier(**self.p).fit(self._x(df), y, sample_weight=w); return self
    def predict(self, df): return self.m.predict_proba(self._x(df))[:, 1]


def points_score(df):
    """A hand-made bedside score: 1 point per year of age over 50 (in 10 year steps), 1 per heart/kidney/diabetes/immune/COPD illness, 2 for pneumonia, 2 for hospital."""
    s = np.clip((df.EDAD.values - 40) // 10, 0, 6)
    for c in ["DIABETES", "RENAL_CRONICA", "INMUSUPR", "EPOC", "CARDIOVASCULAR", "HIPERTENSION", "OBESIDAD"]:
        s = s + np.nan_to_num(df[c].values)
    s = s + 2 * np.nan_to_num(df.pneumonia.values) + 2 * df.hospitalized.values
    return s.astype(float)
