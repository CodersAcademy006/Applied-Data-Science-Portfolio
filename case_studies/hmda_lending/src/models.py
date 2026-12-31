"""Feature table and boosted-tree settings. Race, ethnicity and sex are left out on purpose."""
import json, pathlib
import numpy as np
import pandas as pd
import lightgbm as lgb

CAT = ["purpose", "loan_type", "property", "lien", "occupancy", "county", "lender", "coapp"]
NUM = ["income", "amount", "lti", "tract_to_msamd_income", "minority_population"]


def features(d):
    X = d[CAT + NUM].copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    X["lti"] = X["lti"].replace([np.inf, -np.inf], np.nan)
    return X


def lgbm(**kw):
    p = dict(n_estimators=150, learning_rate=.07, num_leaves=31, min_child_samples=100, n_jobs=1, verbose=-1, random_state=0)
    p.update(kw)
    return lgb.LGBMClassifier(**p)
