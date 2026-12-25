"""Penn World Table 11.0: build the forecasting panel, the splits, the models and the scores.

One row = one country at one origin year t. The target is the average yearly growth of real GDP per person over the next
H = 5 years. Everything in the features comes from year t or earlier."""
import pathlib
import numpy as np, pandas as pd
from scipy.ndimage import maximum_filter1d
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = pathlib.Path(__file__).resolve().parents[1] / "data" / "pwt.parquet"
H = 5                          # forecast horizon in years
DEV_LAST = 2008                # last origin year in the development data (its window ends in 2013)
EXAM_FIRST, EXAM_LAST = 2014, 2018   # sealed exam origins (windows end 2019 to 2023)
HIDDEN_SHARE, HIDDEN_SEED = 0.2, 7   # share of countries never shown to development
FEATS = ["rel", "g5p", "g5pp", "inv", "lhc", "popg", "labsh", "lpl_i", "lpl_gdp", "trade", "emp_pop", "ltfp", "lkap", "avh_k"]
NAMES = {"rel": "income vs USA (log gap)", "g5p": "growth, last 5y", "g5pp": "growth, 5y before that", "inv": "investment share",
         "lhc": "log human capital", "popg": "population growth", "labsh": "labour share", "lpl_i": "log price of investment",
         "lpl_gdp": "log price level of GDP", "trade": "exports minus imports share", "emp_pop": "workers per person",
         "ltfp": "log TFP level (USA=1)", "lkap": "log capital per output", "avh_k": "hours worked (thousands)"}
GROUPS = {"income": ["rel"], "recent growth": ["g5p", "g5pp"], "saving and trade": ["inv", "trade", "lkap"],
          "people and skills": ["lhc", "popg", "emp_pop", "avh_k"], "prices": ["lpl_i", "lpl_gdp"], "productivity": ["ltfp", "labsh"]}


def load_raw():
    return pd.read_parquet(DATA)


def long_panel(raw=None):
    """Country-year table with log income per person and its helper columns."""
    d = (load_raw() if raw is None else raw).copy().sort_values(["countrycode", "year"]).reset_index(drop=True)
    d["y"] = d.rgdpo / d["pop"]
    d["ly"] = np.log(d.y)
    usa = d[d.countrycode == "USA"].set_index("year").ly
    d["ly_usa"] = d.year.map(usa)
    d["rel"] = d.ly - d.ly_usa
    return d


def build(raw=None):
    """Forecasting rows: features at origin t, target growth from t to t+H."""
    d = long_panel(raw)
    g = d.groupby("countrycode")
    d["g5p"] = (d.ly - g.ly.shift(H)) / H
    d["g5pp"] = (g.ly.shift(H) - g.ly.shift(2 * H)) / H
    d["popg"] = (np.log(d["pop"]) - np.log(g["pop"].shift(H))) / H
    d["inv"] = d.csh_i
    d["lhc"] = np.log(d.hc)
    d["lpl_i"] = np.log(d.pl_i)
    d["lpl_gdp"] = np.log(d.pl_gdpo)
    d["trade"] = d.csh_x + d.csh_m          # csh_m is stored as a negative number in PWT
    d["emp_pop"] = d.emp / d["pop"]
    d["ltfp"] = np.log(d.ctfp)
    d["lkap"] = np.log(d.cn / d.rgdpo)
    d["avh_k"] = d.avh / 1000
    d["g5"] = (g.ly.shift(-H) - d.ly) / H
    d["g_usa5"] = d.year.map(d[d.countrycode == "USA"].set_index("year").g5)
    d["gap5"] = d.g5 - d.g_usa5           # growth minus USA growth: positive means catching up
    return d[d.g5.notna() & d.rel.notna()].reset_index(drop=True)


def hidden_countries(codes):
    codes = np.array(sorted(codes))
    rng = np.random.default_rng(HIDDEN_SEED)
    return set(rng.choice(codes, int(round(HIDDEN_SHARE * len(codes))), replace=False))


def split(panel):
    """dev = shown countries with origin years up to DEV_LAST; exam = all countries, sealed origin years."""
    hid = hidden_countries(panel.countrycode.unique())
    dev = panel[(~panel.countrycode.isin(hid)) & (panel.year <= DEV_LAST) & (panel.year >= 1955)].reset_index(drop=True)
    exam = panel[(panel.year >= EXAM_FIRST) & (panel.year <= EXAM_LAST)].reset_index(drop=True)
    exam["hidden"] = exam.countrycode.isin(hid)
    return dev, exam, hid


# ---------------------------------------------------------------- models
class Clip(BaseEstimator, TransformerMixin):
    """Squeeze each column into its 1st to 99th percentile range (learned on the training rows) so one odd value cannot dominate a line."""
    def fit(self, X, y=None):
        X = np.asarray(X, float); self.lo, self.hi = np.nanpercentile(X, 1, axis=0), np.nanpercentile(X, 99, axis=0); return self
    def transform(self, X): return np.clip(np.asarray(X, float), self.lo, self.hi)


def ridge(alpha=30.0):
    return make_pipeline(Clip(), SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=alpha))


def boosted(max_depth=3, lr=0.05, leaf=40, iters=150, l2=1.0):
    return HistGradientBoostingRegressor(max_depth=max_depth, learning_rate=lr, min_samples_leaf=leaf, max_iter=iters, l2_regularization=l2, random_state=0)


class MeanModel:
    def fit(self, X, y): self.m = float(np.mean(y)); return self
    def predict(self, X): return np.full(len(X), self.m)


class Beta:
    """The textbook convergence line: growth = a + b * (income gap to the USA)."""
    def __init__(self, cols=("rel",)): self.cols = list(cols)
    def fit(self, X, y):
        A = np.c_[np.ones(len(X)), X[self.cols].to_numpy()]
        self.w = np.linalg.lstsq(A, y, rcond=None)[0]; return self
    def predict(self, X): return np.c_[np.ones(len(X)), X[self.cols].to_numpy()] @ self.w


class Persist:
    """Next 5 years will look like the last 5 years."""
    def fit(self, X, y): self.m = float(np.mean(y)); return self
    def predict(self, X): return X.g5p.fillna(self.m).to_numpy()


MODELS = {"mean": MeanModel, "beta line": Beta, "persistence": Persist, "ridge": ridge, "boosted": boosted}


# ---------------------------------------------------------------- splitters (each yields train_idx, test_idx)
def random_folds(df, k=5, seed=0, buffer=None):
    """Plain random row folds. With buffer=b, train rows of the same country within b years of any test row are dropped."""
    rng = np.random.default_rng(seed)
    f = rng.integers(0, k, len(df))
    for i in range(k):
        te = f == i
        tr = ~te
        if buffer:
            tr &= ~near_test(df, te, buffer)
        yield np.flatnonzero(tr), np.flatnonzero(te)


def near_test(df, te, b):
    """True for rows whose country has a test row within b years."""
    codes = df.countrycode.astype("category").cat.codes.to_numpy(); yrs = df.year.to_numpy() - df.year.min()
    M = np.zeros((codes.max() + 1, yrs.max() + 1), bool); M[codes[te], yrs[te]] = True
    D = maximum_filter1d(M, size=2 * b + 1, axis=1)
    return D[codes, yrs]


def group_folds(df, k=5, seed=0):
    rng = np.random.default_rng(seed)
    cs = np.array(sorted(df.countrycode.unique())); a = dict(zip(cs, rng.permutation(len(cs)) % k))
    f = df.countrycode.map(a).to_numpy()
    for i in range(k):
        yield np.flatnonzero(f != i), np.flatnonzero(f == i)


FWD_BLOCKS = [(1975, 1983), (1984, 1992), (1993, 2001), (2002, 2008)]


def forward_folds(df, blocks=FWD_BLOCKS):
    """Train only on windows that finished before the test block starts (origin <= start - H - 1)."""
    yr = df.year.to_numpy()
    for a, b in blocks:
        yield np.flatnonzero(yr <= a - H - 1), np.flatnonzero((yr >= a) & (yr <= b))


SCHEMES = {"random rows": random_folds, "random rows, 4-year buffer": lambda df: random_folds(df, buffer=4),
           "held-out countries": group_folds, "forward in time": forward_folds}


# ---------------------------------------------------------------- scoring
def mse(y, p): return float(np.mean((np.asarray(y) - np.asarray(p)) ** 2))
def rmse(y, p): return mse(y, p) ** 0.5


def skill(y, p, base):
    """Share of the error removed compared with always guessing `base` (the training mean)."""
    return 1 - mse(y, p) / mse(y, np.full(len(y), base))


def cv(df, model_fn, scheme, feats=FEATS, target="g5"):
    """Returns per-fold skill (against the training-fold mean), pooled out-of-fold predictions and the fold id."""
    X, y = df[feats], df[target].to_numpy()
    sk, oof, fold = [], np.full(len(df), np.nan), np.full(len(df), -1)
    for i, (tr, te) in enumerate(scheme(df)):
        m = model_fn().fit(X.iloc[tr], y[tr]); p = m.predict(X.iloc[te])
        sk.append(skill(y[te], p, y[tr].mean())); oof[te] = p; fold[te] = i
    return np.array(sk), oof, fold


def boot_countries(df_codes, stat, B=300, seed=0):
    """Country-clustered bootstrap: resample whole countries, because the rows of one country move together."""
    rng = np.random.default_rng(seed); cs = np.unique(df_codes); out = []
    for _ in range(B):
        out.append(stat(rng.choice(cs, len(cs), replace=True)))
    return np.array(out)
