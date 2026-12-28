"""Model zoo and CV helper. Target is log(price); metrics are reported in dollars."""
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42


def logt(model):
    return TransformedTargetRegressor(regressor=model, func=np.log, inverse_func=np.exp)


def zoo(seed=SEED):
    import lightgbm as lgb
    return {
        "Guess the median price": DummyRegressor(strategy="median"),
        "Straight line on dollars": LinearRegression(),
        "Straight line on log price": logt(make_pipeline(StandardScaler(), Ridge(1.0))),
        "Random Forest on log price": logt(RandomForestRegressor(200, min_samples_leaf=2, n_jobs=4, random_state=seed)),
        "HistGradBoost on log price": logt(HistGradientBoostingRegressor(max_iter=400, learning_rate=.08, random_state=seed)),
        "LightGBM on log price": logt(lgb.LGBMRegressor(n_estimators=600, learning_rate=.05, num_leaves=63, subsample=.8,
                                                     subsample_freq=1, colsample_bytree=.8, random_state=seed, n_jobs=4, verbose=-1)),
    }


def rmse(y, p): return float(np.sqrt(mean_squared_error(y, p)))


def scores(y, p):
    """Four numbers per model. 'miss' = typical gap between guess and real price."""
    y, p = np.asarray(y), np.asarray(p)
    return {"miss_usd": float(mean_absolute_error(y, p)), "miss_pct": float(100 * np.median(np.abs(p - y) / y)),
            "explained_pct": float(100 * r2_score(y, p)), "rmse_usd": rmse(y, p)}


def cv_table(model, X, y, k=5, seed=SEED):
    """k-fold cross-validation: returns one row of scores per fold."""
    from sklearn.base import clone
    rows = []
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        rows.append(scores(y.iloc[te], m.predict(X.iloc[te])))
    return pd.DataFrame(rows)


def split(df, test_size=.2, seed=SEED):
    """Hold-out test set, balanced across price bands. Touched only once, at the very end."""
    from sklearn.model_selection import train_test_split
    bands = pd.qcut(df.price, 10, labels=False)
    return train_test_split(df, test_size=test_size, random_state=seed, stratify=bands)
