"""30-day failure prediction: features, models, weighted metrics, alert-based evaluation, drive-level bootstrap, cost story."""
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from data import maker, fold_of, smart_id, MAKER_COLOR
MAKER_ORDER = list(MAKER_COLOR)

RULE_IDS = (5, 187, 188, 197, 198)          # the classic warning signs: reallocated, uncorrectable, command timeout, pending and offline sectors
BASE_IDS = (1, 3, 4, 5, 7, 9, 10, 12, 187, 188, 189, 190, 192, 193, 194, 197, 198, 199, 240, 241, 242)


def raw_cols(df, ids=BASE_IDS, min_cover=0.2):
    """Raw SMART columns we model on: the chosen attributes, present in at least `min_cover` of the rows."""
    out = []
    for i in ids:
        c = f"smart_{i}_raw"
        if c in df and df[c].notna().mean() >= min_cover: out.append(c)
    return out


def add_features(df):
    """Adds age_years, cap_tb, maker code and a count of rule columns above zero. Nothing from the future: only today's row."""
    d = df
    if "age_years" not in d:
        d["age_years"] = d.get("smart_9_raw", pd.Series(np.nan, index=d.index)) / 24 / 365.25
    d["cap_tb"] = d.capacity_bytes / 1e12
    d["maker"] = d.model.astype(str).map(maker)
    d["maker_code"] = d.maker.map({m: i for i, m in enumerate(MAKER_ORDER)}).astype(float)
    rc = [f"smart_{i}_raw" for i in RULE_IDS if f"smart_{i}_raw" in d]
    d["rule_hits"] = (d[rc].fillna(0) > 0).sum(axis=1) if rc else 0
    d["rule_any"] = (d.rule_hits > 0).astype(int)
    return d


def feature_list(df, ids=BASE_IDS, extra=("age_years", "cap_tb", "maker_code")):
    return raw_cols(df, ids) + [c for c in extra if c in df]


class LogReg:
    """Logistic regression on log1p of the raw counters (they span many orders of magnitude), missing = 0 plus a missing flag, standardised."""
    def __init__(self, C=1.0):
        self.C = C
    def _prep(self, X):
        X = X.copy()
        for c in list(X.columns):
            if c.startswith("smart_"):
                X[c + "_na"] = X[c].isna().astype(float)
                X[c] = np.log1p(X[c].fillna(0).clip(lower=0))
            elif c == "maker_code":
                for i, m in enumerate(MAKER_ORDER): X["maker_" + m] = (X[c] == i).astype(float)
                X = X.drop(columns=c)
            else:
                X[c] = X[c].fillna(self.med.get(c, 0))
        return X
    def fit(self, X, y, w):
        self.med = X.median(numeric_only=True).to_dict()
        P = self._prep(X); self.cols = list(P.columns)
        self.mu, self.sd = P.mean(), P.std().replace(0, 1)
        self.m = LogisticRegression(C=self.C, max_iter=300).fit(((P - self.mu) / self.sd).fillna(0), y, sample_weight=w)
        return self
    def predict_proba(self, X):
        P = self._prep(X).reindex(columns=self.cols, fill_value=0)
        return self.m.predict_proba(((P - self.mu) / self.sd).fillna(0))[:, 1]


class Boost:
    def __init__(self, **kw):
        self.kw = {"n_estimators": 150, "learning_rate": .08, "num_leaves": 15, "min_child_samples": 40, "subsample": .8, "subsample_freq": 1,
                   "colsample_bytree": .8, "reg_lambda": 1.0, "n_jobs": 2, "verbose": -1, "random_state": 42, **kw}
    def fit(self, X, y, w):
        import lightgbm as lgb
        self.m = lgb.LGBMClassifier(**self.kw).fit(X, y, sample_weight=w); self.cols = list(X.columns); return self
    def predict_proba(self, X):
        return self.m.predict_proba(X[self.cols])[:, 1]


class Rule:
    """No learning: score = how many of the classic SMART counters are above zero today."""
    def fit(self, X, y, w): return self
    def predict_proba(self, X):
        return X["rule_hits"].to_numpy(float) if "rule_hits" in X else np.zeros(len(X))


def w_auc(y, s, w):
    return roc_auc_score(y, s, sample_weight=w) if 0 < y.sum() < len(y) else np.nan


def w_ap(y, s, w):
    return average_precision_score(y, s, sample_weight=w) if y.sum() > 0 else np.nan


def threshold_for_budget(s, w, per_1000):
    """Score cut so that the weighted share of drive-days that ring the alarm is per_1000 / 1000."""
    o = np.argsort(-s); cw = np.cumsum(w[o]) / w.sum()
    k = np.searchsorted(cw, per_1000 / 1000.0)
    return float(s[o][min(k, len(s) - 1)])


def alarm_stats(df, s, thr):
    """Row-level and drive-level numbers at one threshold. df has y, weight, serial_number, days_to_fail (NaN for healthy)."""
    a = s >= thr
    w, y = df.weight.to_numpy(), df.y.to_numpy()
    alerts = (w * a).sum()
    out = {"alerts_per_1000_drive_days": 1000 * alerts / w.sum(), "precision": (w * a * y).sum() / alerts if alerts > 0 else np.nan,
           "row_recall": (w * a * y).sum() / (w * y).sum() if y.sum() else np.nan}
    return out


def drive_alarms(df, s, thr):
    """One row per drive. A drive 'fails' here if some evaluated row has y = 1 (it fails within the horizon of that row).
    first_alarm = first day the score reached thr; lead = days between that first alarm and the failure."""
    y = df.y.to_numpy() == 1
    t = pd.DataFrame({"serial_number": df.serial_number.to_numpy(), "date": df.date.to_numpy(), "weight": (df["drive_weight"] if "drive_weight" in df else df.weight).to_numpy(),
                      "fd": (df.date + pd.to_timedelta(df.days_to_fail, unit="D")).where(y).to_numpy(), "a": np.asarray(s) >= thr})
    t["alarm_date"] = t.date.where(t.a)
    g = t.groupby("serial_number").agg(weight=("weight", "first"), fail_date=("fd", "min"), first_alarm=("alarm_date", "min"))
    g["fail"] = g.fail_date.notna()
    g["alarmed"] = g.first_alarm.notna()
    g["lead"] = (g.fail_date - g.first_alarm).dt.days
    return g


def drive_level(g, within=30):
    """Share of failing drives alarmed at least 1 day ahead (and within `within` days before failing), median lead, and share of healthy drives that ring."""
    f, h = g[g.fail.astype(bool)], g[~g.fail.astype(bool)]
    caught = f[f.alarmed & (f.lead >= 1)]
    return {"failures": len(f), "caught": len(caught), "caught_share": len(caught) / len(f) if len(f) else np.nan,
            "median_lead_days": float(caught.lead.median()) if len(caught) else np.nan,
            "healthy_drives_alarmed_share": float((h.weight * h.alarmed).sum() / h.weight.sum()) if len(h) else np.nan}


def cluster_bootstrap(df, s, thr, n=200, seed=0):
    """Resample whole drives with replacement (a drive's days stay together). Returns a DataFrame of metrics per redraw.
    Redraws are done as integer multipliers on the weights, so no rows are copied."""
    rng = np.random.default_rng(seed)
    serial = df.serial_number.to_numpy()
    uniq, inv = np.unique(serial, return_inverse=True)
    w0, y = df.weight.to_numpy(), df.y.to_numpy()
    a = s >= thr
    g = drive_alarms(df, s, thr).reindex(uniq)
    fail, caught = g.fail.to_numpy(bool), (g.alarmed & (g.lead >= 1)).to_numpy(bool)
    leads, dw = g.lead.to_numpy(float), g.weight.to_numpy(float)
    order = np.argsort(-s); ss = np.asarray(s)[order]; last_of_tie = np.r_[ss[1:] != ss[:-1], True]
    rows = []
    for _ in range(n):
        mult = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))
        w = w0 * mult[inv]
        if w.sum() == 0 or (w * y).sum() == 0: continue
        al = (w * a).sum()
        tp = (w * a * y).sum()
        cs = np.cumsum((w * y)[order])[last_of_tie]; ca = np.cumsum(w[order])[last_of_tie]       # read the curve only where the score changes, so tied scores (the rule) are not ordered by luck
        prec = cs / np.maximum(ca, 1e-12); rec = cs / cs[-1]
        ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
        fm = fail & (mult > 0)
        m = mult[fm]; cm = caught[fm]
        hm = ~fail
        rows.append({"AP": ap, "alerts_per_1000": 1000 * al / w.sum(), "precision": tp / al if al else np.nan, "row_recall": tp / (w * y).sum(),
                     "drive_recall": (m * cm).sum() / m.sum() if m.sum() else np.nan,
                     "median_lead": float(np.median(np.repeat(leads[fm][cm], m[cm]))) if cm.sum() else np.nan,
                     "healthy_alarmed": float((dw[hm] * mult[hm] * g.alarmed.to_numpy(bool)[hm]).sum() / (dw[hm] * mult[hm]).sum())})
    return pd.DataFrame(rows)


def ci(x, lo=2.5, hi=97.5):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return (float(np.percentile(x, lo)), float(np.percentile(x, hi))) if len(x) else (np.nan, np.nan)


def cost(g, c_fail, c_swap, c_planned=None):
    """Money story per drive-level table g (from drive_alarms). c_fail = a surprise failure, c_swap = swapping a healthy drive,
    c_planned = a planned swap of a drive that really was about to fail (default = c_swap). Weighted back to the whole fleet.
    Returns dict with total cost and the do-nothing cost."""
    c_planned = c_swap if c_planned is None else c_planned
    fail = g.fail.astype(bool)
    caught = fail & g.alarmed & (g.lead >= 1)
    missed = fail & ~caught
    hz = (~fail) & g.alarmed
    w = g.weight
    tot = (w[missed].sum() * c_fail) + (w[caught].sum() * c_planned) + (w[hz].sum() * c_swap)
    none = w[fail].sum() * c_fail
    return {"cost": float(tot), "do_nothing": float(none), "saved": float(none - tot), "missed": float(w[missed].sum()), "caught": float(w[caught].sum()), "healthy_swapped": float(w[hz].sum())}


def single_feature_auc(df, cols):
    out = {}
    for c in cols:
        x = df[c].fillna(0).to_numpy(float)
        out[c] = w_auc(df.y.to_numpy(), x, df.weight.to_numpy())
    return pd.Series(out)


def drive_folds(df, n=3):
    """Folds that keep all days of a drive on one side."""
    f = fold_of(df.serial_number, n)
    return [(np.where(f != k)[0], np.where(f == k)[0]) for k in range(n)]


def pdp(model, X, col, grid, w=None, n=2000, seed=0):
    """Partial dependence by hand: set one column to each grid value for everyone, average the predicted risk (weighted)."""
    X = X.sample(min(n, len(X)), random_state=seed); ww = None if w is None else w.loc[X.index].to_numpy()
    out = []
    for v in grid:
        Z = X.copy(); Z[col] = v
        out.append(np.average(model.predict_proba(Z), weights=ww))
    return np.array(out)


def permutation_importance(model, X, y, w, cols, metric=w_ap, repeats=3, seed=0):
    rng = np.random.default_rng(seed)
    base = metric(y, model.predict_proba(X), w)
    rows = []
    for c in cols:
        drops = []
        for _ in range(repeats):
            Z = X.copy(); Z[c] = rng.permutation(Z[c].to_numpy())
            drops.append(base - metric(y, model.predict_proba(Z), w))
        rows.append({"feature": c, "drop": float(np.mean(drops)), "sd": float(np.std(drops))})
    return pd.DataFrame(rows).sort_values("drop", ascending=False)


def make_from_name(name):
    """Rebuild a model from the name used in the notebook grids, for example 'LogReg C=0.3' or 'Boost leaves=15 trees=150 lr=0.08'."""
    if name.startswith("LogReg"):
        return LogReg(C=float(name.split("C=")[1]))
    kv = dict(p.split("=") for p in name.split()[1:])
    return Boost(num_leaves=int(kv["leaves"]), n_estimators=int(kv["trees"]), learning_rate=float(kv["lr"]))


def wilson(k, n, z=1.96):
    """95% range for a share k / n that stays inside 0..1 and works for k = 0 or k = n."""
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)
