"""Shared code for the loan_credit_risk study: loading, cleaning, features, models, money, score checks.

Set LCR_SMOKE=1 for a tiny run (used by the test); the numbers from a smoke run mean nothing.
"""
import os, pathlib, json
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss, average_precision_score

SMOKE = bool(os.environ.get("LCR_SMOKE"))
NJOBS = int(os.environ.get("NJOBS", "1"))
SEED = 42
ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RENAME = {"person_age": "age", "person_income": "income", "person_home_ownership": "home", "person_emp_length": "emp",
          "loan_intent": "intent", "loan_grade": "grade", "loan_amnt": "amnt", "loan_int_rate": "rate", "loan_status": "y",
          "loan_percent_income": "pct", "cb_person_default_on_file": "prior", "cb_person_cred_hist_length": "hist"}
HOMES = ["RENT", "MORTGAGE", "OWN", "OTHER"]
INTENTS = ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"]
GRADES = list("ABCDEFG")
AGE_BANDS = ["20-24", "25-29", "30-39", "40+"]


def load_raw(name="credit_risk.csv"):
    d = pd.read_csv(DATA / name).rename(columns=RENAME)
    if SMOKE:
        d = d.sample(5000, random_state=1).reset_index(drop=True)
    return d


def clean(raw):
    """Return the cleaned table and a log of every rule with how many rows it removed."""
    d, log = raw.copy(), []
    def rule(name, mask):
        nonlocal d
        log.append((name, int(mask.sum()))); d = d[~mask]
    rule("exact duplicate rows (same 12 values)", d.duplicated())
    rule("age above 100", d.age > 100)
    rule("employment length above 60 years", d.emp > 60)
    d = d.reset_index(drop=True)
    d["age_band"] = pd.cut(d.age, [0, 24, 29, 39, 200], labels=AGE_BANDS).astype(str)
    return d, log


def split_exam(d):
    """Fixed 80/20 split, stratified on the outcome. The 20% is the exam and is opened once in notebook 03."""
    i_dev, i_ex = train_test_split(np.arange(len(d)), test_size=0.2, random_state=SEED, stratify=d.y)
    return np.sort(i_dev), np.sort(i_ex)


def load():
    d, log = clean(load_raw())
    i_dev, i_ex = split_exam(d)
    return d, log, i_dev, i_ex


# ---------- features ----------
def design(d, drop=(), extra=False):
    """Numeric design matrix. Missing values stay as NaN (models decide what to do with them).
    extra=True adds the engineered columns tried in notebook 02."""
    X = pd.DataFrame(index=d.index)
    X["age"] = d.age; X["log_income"] = np.log10(d.income); X["emp"] = d.emp; X["amnt"] = d.amnt
    X["rate"] = d.rate; X["pct"] = d.pct; X["hist"] = d["hist"]
    X["rate_missing"] = d.rate.isna().astype(int); X["emp_missing"] = d.emp.isna().astype(int)
    X["grade_num"] = d.grade.map({g: i + 1 for i, g in enumerate(GRADES)})
    X["prior_default"] = (d.prior == "Y").astype(int)
    for h in HOMES: X["home_" + h] = (d.home == h).astype(int)
    for k in INTENTS: X["intent_" + k] = (d.intent == k).astype(int)
    if extra:
        X["rate_spread"] = d.rate - d.groupby("grade").rate.transform("median")   # how pricey for its own grade
        X["hist_share_of_life"] = d["hist"] / d.age
        X["income_left_after_loan"] = d.income - d.amnt
        X["log_amnt"] = np.log10(d.amnt)
    return X.drop(columns=[c for c in X.columns if any(c.startswith(p) for p in drop)])


LENDER = ["grade_num", "rate", "rate_missing"]   # columns that already carry the lender's own view of the applicant


def lgbm(n_estimators=250, num_leaves=15, learning_rate=0.05, **kw):
    from lightgbm import LGBMClassifier
    p = dict(n_estimators=n_estimators, num_leaves=num_leaves, learning_rate=learning_rate, min_child_samples=40,
             subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, n_jobs=NJOBS, verbose=-1, random_state=SEED)
    p.update(kw)
    return LGBMClassifier(**p)


def logit(C=1.0, **kw):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=C, max_iter=1000, **kw))


class Scorecard:
    """Credit-scorecard style model: cut each numeric column into bins, replace each bin by its weight of evidence
    (log of good/bad odds in that bin versus overall), then fit a plain logistic regression on those weights."""
    def __init__(self, bins=8, C=1.0):
        self.bins, self.C = bins, C

    def _bin(self, x, edges):
        b = np.searchsorted(edges, x, side="right")
        return np.where(np.isnan(x), -1, b)

    def fit(self, X, y):
        y = np.asarray(y); self.cols = list(X.columns); self.edges, self.woe = {}, {}
        base = np.log((y.sum() + .5) / ((1 - y).sum() + .5))
        for c in self.cols:
            x = X[c].to_numpy(float)
            u = np.unique(x[~np.isnan(x)])
            e = np.unique(np.quantile(x[~np.isnan(x)], np.linspace(0, 1, self.bins + 1)[1:-1])) if len(u) > 2 else np.array([u.mean()] if len(u) == 2 else [])
            b = self._bin(x, e); self.edges[c] = e
            self.woe[c] = {int(k): float(np.log((y[b == k].sum() + .5) / ((1 - y[b == k]).sum() + .5)) - base) for k in np.unique(b)}
        self.lr = LogisticRegression(C=self.C, max_iter=1000).fit(self._tf(X), y)
        return self

    def _tf(self, X):
        out = np.zeros((len(X), len(self.cols)))
        for j, c in enumerate(self.cols):
            b = self._bin(X[c].to_numpy(float), self.edges[c])
            out[:, j] = [self.woe[c].get(int(k), 0.0) for k in b]
        return out

    def predict_proba(self, X):
        return self.lr.predict_proba(self._tf(X))

    def get_params(self, deep=False):
        return {"bins": self.bins, "C": self.C}


def clone_model(m):
    from sklearn.base import clone
    return Scorecard(**m.get_params()) if isinstance(m, Scorecard) else clone(m)


def folds(y, k=5, seed=SEED):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))


def oof(model, X, y, fl):
    """Out-of-fold predicted default chance: each row is scored by a model that never saw it."""
    p = np.zeros(len(y)); y = np.asarray(y)
    for tr, va in fl:
        m = clone_model(model).fit(X.iloc[tr], y[tr]); p[va] = m.predict_proba(X.iloc[va])[:, 1]
    return p


def fold_auc(model, X, y, fl):
    y = np.asarray(y); out = []
    for tr, va in fl:
        m = clone_model(model).fit(X.iloc[tr], y[tr]); out.append(roc_auc_score(y[va], m.predict_proba(X.iloc[va])[:, 1]))
    return np.array(out)


# ---------- score checks ----------
def ks(y, p):
    """Largest gap between the score distributions of defaulters and non-defaulters (0 = same, 1 = fully separated)."""
    o = np.argsort(p); y = np.asarray(y)[o]
    return float(np.max(np.abs(np.cumsum(y) / y.sum() - np.cumsum(1 - y) / (1 - y).sum())))


def ece(y, p, bins=10):
    """Expected calibration error with equal-count bins: weighted average gap between predicted and observed rate."""
    y = np.asarray(y); o = np.argsort(p); parts = np.array_split(o, bins)
    return float(sum(len(i) / len(y) * abs(p[i].mean() - y[i].mean()) for i in parts))


def reliability(y, p, bins=10):
    y = np.asarray(y); o = np.argsort(p); parts = np.array_split(o, bins)
    return np.array([p[i].mean() for i in parts]), np.array([y[i].mean() for i in parts]), np.array([len(i) for i in parts])


def lift_table(y, p, n=10):
    y = np.asarray(y); o = np.argsort(-p); parts = np.array_split(o, n)
    t = pd.DataFrame({"decile": range(1, n + 1), "rows": [len(i) for i in parts], "defaults": [int(y[i].sum()) for i in parts]})
    t["rate"] = t.defaults / t.rows; t["lift"] = t.rate / y.mean(); t["cum_share_of_defaults"] = t.defaults.cumsum() / y.sum()
    return t


def boot_ci(fn, n, B=200, seed=0, level=95):
    """fn(index_array) -> number. Redraw rows with replacement B times; return (point, low, high)."""
    rng = np.random.default_rng(seed); pt = fn(np.arange(n))
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    a = (100 - level) / 2
    return float(pt), float(np.percentile(v, a)), float(np.percentile(v, 100 - a))


# ---------- money (every number here is an ASSUMPTION, shown in the notebooks) ----------
ASSUME = dict(years_of_interest=3.0, loss_given_default=0.6)


def money(d, rate_fill, years=None, lgd=None):
    """Per-loan outcome if approved: gain if it repays, loss if it defaults.
    gain = amount x interest rate x years of interest earned.  loss = amount x share of the principal not recovered."""
    years = ASSUME["years_of_interest"] if years is None else years
    lgd = ASSUME["loss_given_default"] if lgd is None else lgd
    r = d.rate.fillna(d.grade.map(rate_fill)).to_numpy() / 100
    return d.amnt.to_numpy() * r * years, d.amnt.to_numpy() * lgd


def profit(y, p, gain, loss, cut):
    """Total profit if every applicant with score below cut is approved."""
    a = p < cut; y = np.asarray(y)
    return float(np.where(y[a] == 0, gain[a], -loss[a]).sum())


def best_cut(y, p, gain, loss, grid=None):
    grid = np.linspace(0.02, 0.9, 89) if grid is None else grid
    v = np.array([profit(y, p, gain, loss, c) for c in grid])
    return float(grid[v.argmax()]), v, grid


# ---------- group table ----------
def group_table(df, p, cut, col, y="y"):
    rows = []
    for g, i in df.groupby(col).groups.items():
        i = df.index.get_indexer(i); yy = df[y].to_numpy()[i]; pp = p[i]; rej = pp >= cut
        rows.append(dict(group=g, n=len(i), default_rate=yy.mean(), mean_score=pp.mean(), approval_rate=1 - rej.mean(),
                         defaulters_caught=rej[yy == 1].mean() if (yy == 1).any() else np.nan,
                         good_applicants_refused=rej[yy == 0].mean() if (yy == 0).any() else np.nan,
                         auc=roc_auc_score(yy, pp) if 0 < yy.sum() < len(yy) else np.nan,
                         observed_over_predicted=yy.mean() / pp.mean()))
    return pd.DataFrame(rows).set_index("group")


def wilson(k, n, z=1.96):
    """95% range for a share k/n (Wilson interval): stays inside 0..1 even for small groups."""
    k, n = np.asarray(k, float), np.asarray(n, float); p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def rate_by(df, col, y="y"):
    """Default rate, count and 95% range per value of col."""
    g = df.groupby(col, observed=True)[y].agg(["sum", "size"]); g["rate"] = g["sum"] / g["size"]
    g["lo"], g["hi"] = wilson(g["sum"], g["size"]); return g


# ---------- conformal prediction sets (approve / decline / refer) ----------
def conformal_q(p, y, alpha):
    """Class-by-class split conformal. For each true class c the nonconformity score is 1 - (model chance of c).
    q_c is the score that 1-alpha of known rows of class c fall under (with the finite-sample +1 correction)."""
    p, y = np.asarray(p), np.asarray(y); q = {}
    for c, pc in ((0, 1 - p), (1, p)):
        s = np.sort(1 - pc[y == c]); n = len(s); k = int(np.ceil((n + 1) * (1 - alpha))) - 1
        q[c] = s[min(k, n - 1)] if k < n else np.inf
    return q


def conf_sets(p, q):
    """Code per loan: 0 = only 'repays' fits (approve), 1 = only 'defaults' fits (decline), 2 = both fit (refer), 3 = neither fits (refer)."""
    p = np.asarray(p); in0 = (p <= q[0]); in1 = ((1 - p) <= q[1])    # class 0 kept if 1-(1-p) <= q0 ; class 1 kept if 1-p <= q1
    return np.where(in0 & ~in1, 0, np.where(~in0 & in1, 1, np.where(in0 & in1, 2, 3)))


def referral_profit(y, p, gain, loss, cut, codes, ref_cost, h):
    """Money per loan when sure cases are decided by the sets and the rest go to a person.
    The person makes the right call with chance h; otherwise the cut-off rule decides. Every referral costs ref_cost."""
    y = np.asarray(y); ok = np.where(y == 0, gain, -loss); model_dec = np.where(p < cut, ok, 0.0); right = np.where(y == 0, gain, 0.0)
    ref = h * right + (1 - h) * model_dec - ref_cost
    return np.where(codes == 0, ok, np.where(codes == 1, 0.0, ref))
