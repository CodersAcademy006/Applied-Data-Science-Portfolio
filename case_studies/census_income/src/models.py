"""Models, categorical encoders, scores and group-fairness tables for the income question."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder
from sklearn.tree import DecisionTreeClassifier
from data import NUM_RAW

SEED = 42
NUM = NUM_RAW + ["edu_rank", "has_gain", "has_loss", "has_div", "full_year"]
MONEY = ["wage_per_hour", "capital_gains", "capital_losses", "dividends"]
CAT = ["class_of_worker", "industry_code", "occupation_code", "education", "enrolled_in_school", "marital_status", "major_industry",
       "major_occupation", "race", "hispanic_origin", "sex", "union_member", "unemployment_reason", "employment_status",
       "tax_filer_status", "prev_region", "prev_state", "household_detail", "household_summary", "migration_msa",
       "migration_region", "migration_within_region", "same_house_1y", "migration_sunbelt", "family_under_18",
       "father_birth_country", "mother_birth_country", "own_birth_country", "citizenship", "own_business",
       "veterans_questionnaire", "veterans_benefits", "year"]
ALL = CAT + NUM
HIGH_CARD = ["industry_code", "occupation_code", "prev_state", "household_detail", "father_birth_country",
             "mother_birth_country", "own_birth_country"]      # 20 or more answer values each
ENCODINGS = ["native", "ordinal", "onehot", "target", "frequency"]


class Freq(BaseEstimator, TransformerMixin):
    """Replace each category by how common it is in the training rows."""
    def __init__(self, cat):
        self.cat = cat

    def fit(self, X, y=None):
        self.maps_ = {c: X[c].fillna("?").value_counts(normalize=True).to_dict() for c in self.cat}
        return self

    def get_feature_names_out(self, input_features=None):
        return np.array(self.cat)

    def transform(self, X):
        return np.column_stack([X[c].fillna("?").map(self.maps_[c]).fillna(0).astype(float) for c in self.cat])


def _to_cat(X, cat=None, num=None):
    X = X[cat + num].copy()           # keep only the columns this model may see
    for c in cat:
        X[c] = X[c].astype("category")
    return X


def encoder(enc, cat, num):
    """Turns the raw table into numbers. Every encoder is fitted on the training rows only (inside each CV fold)."""
    if enc == "native":                                   # LightGBM reads the categories itself
        return FunctionTransformer(_to_cat, kw_args={"cat": cat, "num": num})
    if enc == "ordinal":                                  # arbitrary integer per answer, in alphabetical order
        c = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1, encoded_missing_value=-1)
    elif enc == "onehot":                                 # one yes/no column per answer; rare answers share one column
        c = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.002, sparse_output=True)
    elif enc == "target":                                 # each answer becomes its (smoothed, cross-fitted) share of high earners
        c = TargetEncoder()
    elif enc == "frequency":
        c = Freq(cat)
    else:
        raise ValueError(enc)
    return ColumnTransformer([("c", c, cat), ("n", "passthrough", num)])


def lgbm(n_trees=300, n_jobs=1, **kw):
    from lightgbm import LGBMClassifier
    p = dict(n_estimators=n_trees, learning_rate=0.08, num_leaves=31, min_child_samples=40, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, n_jobs=n_jobs, random_state=SEED, verbose=-1); p.update(kw)
    return LGBMClassifier(**p)


def make(kind, enc="native", drop=(), n_trees=300, n_jobs=1, **kw):
    """Fresh, unfitted model. kind: boosted | logit | tree | stump | prior. drop = columns the model may not see.
    The last pipeline step is always called 'm' so sample_weight can be passed as m__sample_weight."""
    cat = [c for c in CAT if c not in drop]; num = [c for c in NUM if c not in drop]
    if kind == "prior":
        return Pipeline([("sel", FunctionTransformer(lambda X: X[num])), ("m", DummyClassifier(strategy="prior"))])
    if kind == "boosted":
        return Pipeline([("e", encoder(enc, cat, num)), ("m", lgbm(n_trees, n_jobs, **kw))])
    if kind == "logit":
        money = [c for c in MONEY if c in num]; rest = [c for c in num if c not in money]
        pre = ColumnTransformer([
            ("c", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.002, sparse_output=True), cat),
            ("m", Pipeline([("log", FunctionTransformer(np.log1p)), ("s", StandardScaler())]), money),
            ("n", StandardScaler(), rest)])
        return Pipeline([("e", pre), ("m", LogisticRegression(C=kw.get("C", 0.3), max_iter=400))])
    if kind in ("tree", "stump"):
        depth = 1 if kind == "stump" else kw.get("depth", 3)
        return Pipeline([("e", encoder("onehot", cat, num)), ("m", DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=kw.get("leaf", 50), random_state=SEED))])
    raise ValueError(kind)


def score(y, p, w=None):
    """Ranking and probability scores. All take an optional weight so the same call gives the unweighted and the weighted view."""
    p0 = np.asarray(p, float); p = np.clip(p0, 1e-6, 1 - 1e-6)      # clipping is only for the probability scores; rule scores such as 0..5 points must keep their order for AUC and AP
    return {"auc": roc_auc_score(y, p0, sample_weight=w), "ap": average_precision_score(y, p0, sample_weight=w),
            "brier": brier_score_loss(y, p, sample_weight=w), "logloss": log_loss(y, p, sample_weight=w)}


def at_thr(y, p, thr, w=None):
    """What happens if everyone with score >= thr is called a high earner."""
    y = np.asarray(y); pred = np.asarray(p) >= thr; w = np.ones(len(y)) if w is None else np.asarray(w, float)
    tp = w[pred & (y == 1)].sum(); fp = w[pred & (y == 0)].sum(); fn = w[~pred & (y == 1)].sum(); tn = w[~pred & (y == 0)].sum()
    d = lambda a, b: float(a / b) if b > 0 else float("nan")
    ppv, tpr = d(tp, tp + fp), d(tp, tp + fn)
    return {"selected": d(tp + fp, w.sum()), "tpr": tpr, "fpr": d(fp, fp + tn), "ppv": ppv,
            "accuracy": d(tp + tn, w.sum()), "f1": d(2 * ppv * tpr, ppv + tpr) if ppv == ppv and tpr == tpr else float("nan")}


def best_thr(y, p, w=None):
    """Threshold that gives the best F1 (a balance of catching high earners and not crying wolf). Choose it on development data only."""
    grid = np.unique(np.quantile(p, np.linspace(0.5, 0.999, 150)))
    f = [np.nan_to_num(at_thr(y, p, t, w)["f1"]) for t in grid]
    return float(grid[int(np.argmax(f))])


def cv_oof(factory, df, folds=3, fit_weight=False, seed=SEED, feats=ALL):
    """Grouped, stratified k-fold. Returns (out-of-fold probabilities, one row of scores per fold).
    Each group of identical people stays in a single fold, so lookalikes never leak from train to validation."""
    X, y, g = df[feats], df.y.values, df.group.values
    w = df.weight.values / df.weight.mean()
    oof = np.zeros(len(df)); rows = []
    for k, (a, b) in enumerate(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(X, y, g)):
        m = factory()
        m.fit(X.iloc[a], y[a], **({"m__sample_weight": w[a]} if fit_weight else {}))
        oof[b] = m.predict_proba(X.iloc[b])[:, 1]
        s = score(y[b], oof[b]); sw = score(y[b], oof[b], w[b])
        rows.append({"fold": k, **s, **{f"w_{a_}": v for a_, v in sw.items()}})
    return oof, pd.DataFrame(rows)


def group_table(df, p, thr, col, min_n=30):
    """Fairness table: for each value of col, share selected, true-positive rate, false-positive rate, precision, AUC.
    Columns starting w_ use the instance weights, so they describe the whole US population the sample stands for."""
    rows = []
    for v, d in df.assign(_p=np.asarray(p)).groupby(col, observed=True):
        if len(d) < min_n:
            continue
        r = {col: v, "n": len(d), "base_rate": d.y.mean(), **at_thr(d.y, d._p, thr)}
        r.update({f"w_{k}": x for k, x in at_thr(d.y, d._p, thr, d.weight).items() if k in ("selected", "tpr", "fpr", "ppv")})
        r["w_base_rate"] = np.average(d.y, weights=d.weight)
        r["auc"] = roc_auc_score(d.y, d._p) if d.y.nunique() == 2 else np.nan
        rows.append(r)
    return pd.DataFrame(rows).set_index(col)
