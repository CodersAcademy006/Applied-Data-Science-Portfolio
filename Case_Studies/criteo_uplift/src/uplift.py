"""Uplift learners and evaluation, all written by hand (no uplift library).

Words: t = 1 if the user was in the treated group (could be shown the ad), y = the outcome (visit or conversion).
tau(x) = P(y=1 | treated, x) - P(y=1 | control, x) is the uplift: the extra chance the ad adds for a user like x."""
import joblib
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier as HGC, HistGradientBoostingRegressor as HGR
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SEED = 2026
# Strong regularisation on purpose: outcomes are rare, so a flexible model mostly fits noise.
GB = dict(max_iter=100, learning_rate=.08, max_leaf_nodes=15, min_samples_leaf=200, l2_regularization=1.0, early_stopping=False, random_state=SEED)
_trap = getattr(np, "trapezoid", None) or np.trapz


# ---------------------------------------------------------------- plain effects
def sdm(x1, x0):
    """Standardised mean difference: gap in means divided by the pooled spread. Under 0.1 is the usual 'balanced' rule."""
    s = np.sqrt((np.var(x1) + np.var(x0)) / 2)
    return (np.mean(x1) - np.mean(x0)) / s if s > 0 else 0.0


def effect(y, t):
    """Difference in outcome rate between treated and control, with a 95% range, a z-test p value and a relative lift."""
    y = np.asarray(y, float); t = np.asarray(t)
    y1, y0 = y[t == 1], y[t == 0]; n1, n0 = len(y1), len(y0)
    nan = dict(p1=np.nan, p0=np.nan, n1=n1, n0=n0, diff=np.nan, se=np.nan, lo=np.nan, hi=np.nan, rel=np.nan, rr_lo=np.nan, rr_hi=np.nan, z=np.nan, p=np.nan)
    if n1 == 0 or n0 == 0:
        return nan
    p1, p0 = y1.mean(), y0.mean(); d = p1 - p0
    se = np.sqrt(p1 * (1 - p1) / n1 + p0 * (1 - p0) / n0)
    out = dict(p1=p1, p0=p0, n1=n1, n0=n0, diff=d, se=se, lo=d - 1.96 * se, hi=d + 1.96 * se, rel=d / p0 if p0 > 0 else np.nan,
               z=d / se if se > 0 else 0.0, p=2 * stats.norm.sf(abs(d / se)) if se > 0 else 1.0, rr_lo=np.nan, rr_hi=np.nan)
    if p1 > 0 and p0 > 0:
        lse = np.sqrt((1 - p1) / (n1 * p1) + (1 - p0) / (n0 * p0)); rr = p1 / p0
        out["rr_lo"], out["rr_hi"] = rr * np.exp(-1.96 * lse) - 1, rr * np.exp(1.96 * lse) - 1
    return out


# ---------------------------------------------------------------- Qini curve and friends
def rank_order(score, seed=0):
    """Indices from highest to lowest score; ties broken at random so a constant score behaves like random targeting."""
    s = np.asarray(score); perm = np.random.default_rng(seed).permutation(len(s))
    return perm[np.argsort(-s[perm], kind="stable")]


def qbin(x, q, seed=0):
    """Cut x into q equal-sized groups (0 = lowest). Tied values are split at random, never by row position:
    the file is sorted in blocks and treatment share changes along it, so a position tie-break would leak file order into the groups."""
    x = np.asarray(x); o = np.random.default_rng(seed).permutation(len(x)); r = np.empty(len(x))
    r[o] = pd.Series(x[o]).rank(method="first").to_numpy()
    return pd.qcut(r, q, labels=False)


def qini(y, t, order, w=None, grid=100):
    """Qini (uplift) curve. At each share k of users targeted (best score first):
    gain(k) = (outcome rate of treated in the top k - outcome rate of control in the top k) * (users in the top k) / all users.
    It is the number of extra outcomes per user in the whole population if only the top k were shown the ad.
    At k = 1 it equals the plain average effect. w are optional bootstrap weights."""
    y = np.asarray(y, float); t = np.asarray(t, float); n = len(order)
    w = np.ones(n) if w is None else np.asarray(w, float)[order]
    yo, to = y[order], t[order]
    c1, c0 = np.cumsum(w * to), np.cumsum(w * (1 - to))
    cy1, cy0 = np.cumsum(w * to * yo), np.cumsum(w * (1 - to) * yo)
    idx = np.unique(np.clip((np.linspace(0, 1, grid + 1)[1:] * n).astype(int) - 1, 0, n - 1))
    r1 = np.divide(cy1[idx], c1[idx], out=np.zeros(len(idx)), where=c1[idx] > 0)
    r0 = np.divide(cy0[idx], c0[idx], out=np.zeros(len(idx)), where=c0[idx] > 0)
    gain = (r1 - r0) * (c1[idx] + c0[idx]) / (c1[-1] + c0[-1])
    return np.r_[0, (idx + 1) / n], np.r_[0, gain]


def auuc(x, gain):
    """Area between the Qini curve and the random-targeting line (units: extra outcomes per user, averaged over k).
    Positive means the score ranks users better than chance."""
    return float(_trap(gain - x * gain[-1], x))


def auuc_of(y, t, score, seed=0, grid=100):
    return auuc(*qini(y, t, rank_order(score, seed), grid=grid))


def boot_auuc(y, t, orders, B=200, seed=0, grid=100):
    """Bootstrap the exam rows (Poisson(1) weights, the same weights for every model so differences are paired)."""
    rng = np.random.default_rng(seed); out = {k: np.empty(B) for k in orders}
    for b in range(B):
        w = rng.poisson(1.0, len(y)).astype(float)
        for k, o in orders.items():
            out[k][b] = auuc(*qini(y, t, o, w, grid))
    return out


def boot_curve(y, t, order, B=200, seed=0, grid=50):
    """Bootstrap Qini curve: returns x and a (B, len(x)) matrix of gains."""
    rng = np.random.default_rng(seed); G = []
    for _ in range(B):
        x, g = qini(y, t, order, rng.poisson(1.0, len(y)).astype(float), grid); G.append(g)
    return x, np.array(G)


def decile_table(y, t, score, q=10, seed=0):
    """Split users into q equal groups by score (bin 1 = highest) and measure the real effect inside each group."""
    y = np.asarray(y); t = np.asarray(t); order = rank_order(score, seed); n = len(order)
    bucket = np.empty(n, int); bucket[order] = np.arange(n) * q // n
    rows = []
    for b in range(q):
        m = bucket == b
        e = effect(y[m], t[m]); e["bin"] = b + 1; e["score"] = float(np.mean(np.asarray(score)[m])); e["n"] = int(m.sum()); rows.append(e)
    return pd.DataFrame(rows)


def profit_curve(x, gain, cost, value):
    """Per user in the whole population: value of the extra outcomes minus the cost of showing the ad to the top x share."""
    return value * gain - cost * x


def best_share(x, gain, cost, value):
    p = profit_curve(x, gain, cost, value); i = int(np.argmax(p)); return float(x[i]), float(p[i])


# ---------------------------------------------------------------- learners (fit(X, y, t), predict(X) -> tau)
def _p(model, X):
    """P(y=1) even if the model saw only one class."""
    pr = model.predict_proba(X)
    return pr[:, 1] if pr.shape[1] == 2 else np.zeros(len(X))


class _Base:
    def __init__(self, **gb): self.gb = {**GB, **gb}
    def clf(self): return HGC(**self.gb)
    def reg(self): return HGR(**self.gb)


class TLearner(_Base):
    """Two models, one trained on treated users and one on control users. tau = difference of their predictions."""
    name = "T-learner (two models)"
    def fit(self, X, y, t):
        self.m1 = self.clf().fit(X[t == 1], y[t == 1]); self.m0 = self.clf().fit(X[t == 0], y[t == 0]); return self
    def parts(self, X): return _p(self.m1, X), _p(self.m0, X)
    def predict(self, X): a, b = self.parts(X); return a - b


class SLearner(_Base):
    """One model with the treatment flag as an extra column. tau = prediction with the flag at 1 minus at 0."""
    name = "S-learner (one model)"
    def fit(self, X, y, t):
        self.m = self.clf().fit(np.column_stack([X, t]), y); return self
    def predict(self, X):
        n = len(X); return _p(self.m, np.column_stack([X, np.ones(n)])) - _p(self.m, np.column_stack([X, np.zeros(n)]))


class SLogit:
    """One logistic model with the flag and every flag-times-feature interaction written out by hand."""
    name = "S-learner (logistic + interactions)"
    def __init__(self, C=.5): self.C = C
    def _design(self, Xs, t): return np.column_stack([Xs, t, Xs * t[:, None]])
    def fit(self, X, y, t):
        self.sc = StandardScaler().fit(X); self.m = LogisticRegression(C=self.C, max_iter=300).fit(self._design(self.sc.transform(X), np.asarray(t, float)), y); return self
    def predict(self, X):
        Xs = self.sc.transform(X); n = len(X)
        return self.m.predict_proba(self._design(Xs, np.ones(n)))[:, 1] - self.m.predict_proba(self._design(Xs, np.zeros(n)))[:, 1]


class ClassTransform(_Base):
    """Class transformation: z = 1 when (treated and y=1) or (control and y=0). With weights 1/e for treated and 1/(1-e)
    for control (e = treated share), P(z=1|x) = (1 + tau(x)) / 2, so tau = 2 P(z=1|x) - 1."""
    name = "Class transformation"
    def __init__(self, weighted=True, **gb): super().__init__(**gb); self.weighted = weighted
    def fit(self, X, y, t):
        t = np.asarray(t); y = np.asarray(y); e = t.mean()
        z = (y * t + (1 - y) * (1 - t)).astype(int)
        w = np.where(t == 1, 1 / e, 1 / (1 - e)) if self.weighted else None
        self.m = self.clf().fit(X, z, sample_weight=w); return self
    def predict(self, X): return 2 * _p(self.m, X) - 1 if self.weighted else 4 * _p(self.m, X) - 2  # unweighted version is biased when e != .5; kept only for the ablation


class XLearner(_Base):
    """X-learner: (1) T-learner outcome models, (2) imputed per-user effects (treated: y - mu0(x); control: mu1(x) - y),
    (3) regress those on x separately in each group, (4) blend with the treated share e as the weight on the control-based fit."""
    name = "X-learner"
    def fit(self, X, y, t):
        y = np.asarray(y, float); t = np.asarray(t); self.e = t.mean()
        mu1 = self.clf().fit(X[t == 1], y[t == 1]); mu0 = self.clf().fit(X[t == 0], y[t == 0])
        d1 = y[t == 1] - _p(mu0, X[t == 1]); d0 = _p(mu1, X[t == 0]) - y[t == 0]
        self.r1 = self.reg().fit(X[t == 1], d1); self.r0 = self.reg().fit(X[t == 0], d0); return self
    def predict(self, X): return self.e * self.r0.predict(X) + (1 - self.e) * self.r1.predict(X)


class ResponseModel(_Base):
    """The tempting mistake: predict who will visit at all (ignoring the treatment) and call that the score."""
    name = "Response model (who visits anyway)"
    def fit(self, X, y, t): self.m = self.clf().fit(X, y); return self
    def predict(self, X): return _p(self.m, X)


LEARNERS = {"T-learner": TLearner, "S-learner": SLearner, "S-logistic": SLogit, "Class transform": ClassTransform, "X-learner": XLearner}


def best_single_feature(X, y, t, names):
    """Baseline: the one feature (and direction) whose raw value ranks users best by AUUC on the training rows."""
    best = (None, 0, -np.inf)
    for j, nm in enumerate(names):
        for s in (1, -1):
            a = auuc_of(y, t, s * X[:, j])
            if a > best[2]: best = (nm, s, a)
    return best


def folds(t, y, k=3, seed=SEED):
    return list(StratifiedKFold(k, shuffle=True, random_state=seed).split(np.zeros(len(t)), np.asarray(t) * 2 + np.asarray(y)))


def oof_scores(make, X, y, t, fl):
    """Out-of-fold uplift scores: every row is scored by a model that never saw it. Also the AUUC of each held-out fold."""
    tau = np.zeros(len(y)); per = []
    for tr, va in fl:
        m = make().fit(X[tr], y[tr], t[tr]); tau[va] = m.predict(X[va]); per.append(auuc_of(y[va], t[va], tau[va]))
    return tau, np.array(per)


# ---------------------------------------------------------------- interpretation, by hand
def perm_importance(model, X, y, t, B=3, seed=0):
    """How much the exam AUUC drops when one feature is shuffled. Returns (base, matrix of drops [feature, repeat])."""
    rng = np.random.default_rng(seed); base = auuc_of(y, t, model.predict(X)); out = np.zeros((X.shape[1], B)); X = X.copy()
    for j in range(X.shape[1]):
        keep = X[:, j].copy()
        for b in range(B):
            X[:, j] = rng.permutation(keep); out[j, b] = base - auuc_of(y, t, model.predict(X))
        X[:, j] = keep
    return base, out


def partial_dependence(model, X, j, grid_n=15, n=20000, seed=0):
    """Set feature j to each grid value for a sample of users, predict uplift, keep every user's curve (ICE) so the average and the spread can be drawn."""
    rng = np.random.default_rng(seed); Xs = X[rng.choice(len(X), min(n, len(X)), replace=False)].copy()
    grid = np.unique(np.quantile(X[:, j], np.linspace(0, 1, grid_n)))  # whole range, so features with a big pile of one value still get a curve
    ice = np.empty((len(Xs), len(grid)))
    for k, v in enumerate(grid):
        Xs[:, j] = v; ice[:, k] = model.predict(Xs)
    return grid, ice


def cached(path, fn):
    """Fit once, reuse on re-runs (path is in a gitignored folder)."""
    if path.exists(): return joblib.load(path)
    path.parent.mkdir(parents=True, exist_ok=True); obj = fn(); joblib.dump(obj, path); return obj


class RandomScore:
    """Baseline: a random number per user, i.e. random targeting."""
    name = "Random"
    def __init__(self, seed=0): self.seed = seed
    def fit(self, X, y, t): return self
    def predict(self, X): return np.random.default_rng(self.seed).random(len(X))


class SingleFeature:
    """Baseline: rank users by the one raw feature (and direction) that did best on the training rows."""
    name = "Best single feature"
    def __init__(self, names): self.names = names
    def fit(self, X, y, t): self.f, self.s, _ = best_single_feature(X, np.asarray(y), np.asarray(t), self.names); self.j = self.names.index(self.f); return self
    def predict(self, X): return self.s * X[:, self.j]


def make_learners(gb):
    """Name -> constructor, every boosted learner using the same tuned settings gb."""
    return {"T-learner": lambda: TLearner(**gb), "S-learner": lambda: SLearner(**gb), "S-logistic": lambda: SLogit(),
            "Class transform": lambda: ClassTransform(**gb), "X-learner": lambda: XLearner(**gb)}
