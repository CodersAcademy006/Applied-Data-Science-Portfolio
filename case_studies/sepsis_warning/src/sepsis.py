"""Loading, features, the alarm simulator and the model, shared by the four notebooks.

Words used everywhere:
  onset    the ICU hour where sepsis starts (the file's label turns on 6 hours earlier, so onset = first label hour + 6)
  alarm    the model's risk score crosses a threshold; after an alarm the patient stays quiet for REFRACTORY hours
  useful   an alarm in the HORIZON hours before onset. Every other alarm before onset counts as false.
  budget   false alarms allowed per ICU bed per day
  warning  onset minus the hour of the first useful alarm, 0 when there is none
"""
import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
HORIZON, REFRACTORY, BUDGET = 12, 8, 0.1
BUDGETS = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0]

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
        "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium", "Bilirubin_total",
        "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]
CLOCK = ["ICULOS", "HospAdmTime", "Unit1", "Unit2"]
PERSON = ["Age", "Gender"]


def raw():
    d = pd.read_parquet(ROOT / "data" / "sepsis.parquet")
    d["hosp"] = np.where(d.Patient_ID >= 100000, "B", "A")
    if os.environ.get("SMOKE"):                       # quick run through every code path on 1 patient in 10
        d = d[d.Patient_ID % 10 == 0].reset_index(drop=True)
    return d


def patients(d):
    """One row per patient: hours, label rows, onset hour, whether the onset can be trusted, and the split."""
    g = d.groupby("Patient_ID", sort=True)
    p = g.agg(hosp=("hosp", "first"), hours=("ICULOS", "size"), first_icu=("ICULOS", "first"), sepsis=("SepsisLabel", "max"),
              age=("Age", "first"), male=("Gender", "first"), micu=("Unit1", "first"), sicu=("Unit2", "first"))
    first = d[d.SepsisLabel == 1].groupby("Patient_ID").ICULOS.first()
    p["onset"] = first.reindex(p.index) + 6
    # label already on in the very first row: sepsis started before or right at arrival, so there is no honest onset hour
    p["early"] = (first.reindex(p.index) == p.first_icu).fillna(False).astype(bool)
    p["exam"] = [(h == "A") and int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 10 < 2 for i, h in zip(p.index, p.hosp)]
    p["split"] = np.where(p.hosp == "B", "B", np.where(p.exam, "A exam", "A dev"))
    return p


def rows(d, p, split):
    """Hours of one split that the study scores: early-label patients removed, hours from onset onwards removed."""
    ids = p.index[(p.split == split) & ~p.early]
    x = d[d.Patient_ID.isin(ids)].reset_index(drop=True)
    onset = p.onset.reindex(x.Patient_ID).to_numpy()
    keep = ~(x.ICULOS.to_numpy() >= onset)          # NaN onset (no sepsis) compares False, so every hour stays
    return x[keep].reset_index(drop=True)


def meta(x, p):
    onset = p.onset.reindex(x.Patient_ID).to_numpy()
    t = x.ICULOS.to_numpy()
    lead = onset - t                                 # hours until onset, NaN for patients without sepsis
    y = ((lead > 0) & (lead <= HORIZON)).astype(np.int8)
    return {"pid": x.Patient_ID.to_numpy(), "t": t, "onset": onset, "y": y}


def features(x, fill=None, seed=SEED):
    """Causal features (each row only sees the same patient's past). Returns a frame and the column groups.

    values    what was measured: last value, 6 hour mean and change for vitals
    ordering  what the staff chose to measure: counts and hours since last time, no values
    clock     hours in the ICU, unit, hours between hospital and ICU admission
    person    age and sex
    fill      a frame of real training values. Never-measured values are replaced by a random real value (one per patient),
              so the model cannot tell "never measured" from the number alone."""
    pid = x.Patient_ID
    cols = VITALS + LABS
    measured = x[cols].notna()
    last = x.groupby(pid)[cols].ffill()
    if fill is not None:
        rng = np.random.default_rng(seed)
        codes, uniq = pd.factorize(pid)
        for c in cols:
            pool = fill[c].dropna().to_numpy()
            if not len(pool):                         # hospital A never records EtCO2: nothing to draw from
                continue
            draw = pool[rng.integers(0, len(pool), len(uniq))][codes]
            v = last[c].to_numpy(copy=True)
            last[c] = np.where(np.isnan(v), draw, v).astype(np.float32)
    f, groups = {}, {"values": [], "ordering": [], "clock": [], "person": []}

    def add(group, name, v):
        f[name] = np.asarray(v, dtype=np.float32)
        groups[group].append(name)

    for c in cols:
        add("values", f"{c}_last", last[c])
    for c in VITALS:
        r = last[c].groupby(pid).rolling(6, min_periods=1).mean().to_numpy()
        add("values", f"{c}_mean6", r)
        add("values", f"{c}_change6", last[c].to_numpy() - last[c].groupby(pid).shift(6).to_numpy())
    cum = measured.astype(np.int16).groupby(pid).cumsum()
    old = cum.groupby(pid).shift(24).fillna(0)
    hour = x.ICULOS
    for c in cols:
        add("ordering", f"{c}_count24", cum[c].to_numpy() - old[c].to_numpy())
        since = hour - hour.where(measured[c]).groupby(pid).ffill()
        add("ordering", f"{c}_since", since)
    n_lab = measured[LABS].sum(axis=1)
    add("ordering", "labs_now", n_lab)
    add("ordering", "labs_last6", n_lab.groupby(pid).rolling(6, min_periods=1).sum().to_numpy())
    add("ordering", "labs_last24", n_lab.groupby(pid).rolling(24, min_periods=1).sum().to_numpy())
    for c in CLOCK:
        add("clock", c, x[c])
    for c in PERSON:
        add("person", c, x[c])
    return pd.DataFrame(f), groups


def pick(groups, names):
    return [c for g in names for c in groups[g]]


SETS = {"values only": ["values", "person"], "ordering only": ["ordering"], "values + ordering": ["values", "ordering", "person"],
        "everything": ["values", "ordering", "clock", "person"], "clock only": ["clock"]}


def fit(X, y, cols, seed=SEED, neg=0.3, trees=150, leaves=31, rate=0.05):
    """LightGBM on all positive hours and a random share of the other hours. Returns (model, columns, kept share)."""
    import lightgbm as lgb
    rng = np.random.default_rng(seed)
    idx = np.flatnonzero((y == 1) | (rng.random(len(y)) < neg))
    m = lgb.LGBMClassifier(n_estimators=trees, num_leaves=leaves, learning_rate=rate, min_child_samples=200,
                           subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=5, random_state=seed,
                           n_jobs=1, verbose=-1)
    m.fit(X[cols].iloc[idx], y[idx])
    return m, cols, neg


def score(model, X):
    """Chance that onset is within the next HORIZON hours, corrected for the thinned-out negative hours."""
    m, cols, r = model
    p = m.predict_proba(X[cols])[:, 1]
    return p * r / (p * r + 1 - p)


def folds(pid, k=3, seed=SEED):
    """Patient-grouped folds: every hour of one patient lands in the same fold."""
    codes, uniq = pd.factorize(pid)
    return np.random.default_rng(seed).integers(0, k, len(uniq))[codes]


def cv_score(X, y, pid, cols, k=3, **kw):
    f = folds(pid, k)
    out = np.zeros(len(y))
    for i in range(k):
        tr = f != i
        out[~tr] = score(fit(X[tr], y[tr], cols, **kw), X[~tr])
    return out


def rule_score(x):
    """A bedside rule with no fitting: one point each for the four inflammation signs and two quick sepsis signs.
    Missing values score nothing. Small ties are broken by heart rate so that a threshold can be placed."""
    last = x.groupby("Patient_ID")[["HR", "Temp", "Resp", "WBC", "SBP"]].ffill()
    s = ((last.HR > 90).astype(float) + ((last.Temp > 38) | (last.Temp < 36)).astype(float) + (last.Resp > 20).astype(float)
         + ((last.WBC > 12) | (last.WBC < 4)).astype(float) + (last.Resp >= 22).astype(float) + (last.SBP <= 100).astype(float))
    return (s + last.HR.fillna(0) / 1000).to_numpy()


# ---------------------------------------------------------------- the alarm simulator

def alarms(score, m, thr, refractory=REFRACTORY):
    """Row numbers where an alarm sounds. Rows must be sorted by patient and hour."""
    hot = np.flatnonzero(score >= thr)
    pid, t = m["pid"][hot].tolist(), m["t"][hot].tolist()
    keep, who, quiet = [], None, -1.0
    for i, p, h in zip(hot.tolist(), pid, t):
        if p != who or h >= quiet:
            keep.append(i)
            who, quiet = p, h + refractory
    return np.asarray(keep, dtype=np.int64)


class Ward:
    """Fixed facts of one set of hours, so that thresholds can be compared quickly."""

    def __init__(self, m, horizon=HORIZON):
        self.m, self.horizon = m, horizon
        self.code, self.ids = pd.factorize(m["pid"])
        lead = m["onset"] - m["t"]
        self.lead = lead
        self.useful = (lead > 0) & (lead <= horizon)
        self.bed_days = (~self.useful).sum() / 24           # hours in which any alarm would be false
        onset = pd.Series(m["onset"]).groupby(self.code).first().to_numpy()
        self.onset = onset
        self.sepsis = ~np.isnan(onset)

    def per_patient(self, score, thr, refractory=REFRACTORY):
        """(warning hours, false alarms) for every patient."""
        a = alarms(score, self.m, thr, refractory)
        n = len(self.ids)
        false = np.bincount(self.code[a[~self.useful[a]]], minlength=n)
        good = a[self.useful[a]]
        warn = np.zeros(n)
        np.maximum.at(warn, self.code[good], self.lead[good])
        return warn, false

    def at(self, score, thr, refractory=REFRACTORY):
        warn, false = self.per_patient(score, thr, refractory)
        w = warn[self.sepsis]
        return {"thr": thr, "false_per_bed_day": false.sum() / self.bed_days, "hours": w.mean(), "caught": (w > 0).mean(),
                "median_lead": float(np.median(w[w > 0])) if (w > 0).any() else 0.0}

    def curve(self, score, refractory=REFRACTORY):
        """Walk the threshold down until the false alarms pass 2 per bed per day."""
        q = 1 - np.geomspace(2e-5, 0.6, 70)
        out = []
        for thr in np.unique(np.quantile(score, q))[::-1]:
            out.append(self.at(score, thr, refractory))
            if out[-1]["false_per_bed_day"] > 2:
                break
        return pd.DataFrame(out)

    def budget(self, score, budget=BUDGET, refractory=REFRACTORY):
        """The lowest threshold that keeps false alarms within the budget, found by bisection, and what it gives."""
        s = np.sort(score)
        lo, hi = 0, len(s) - 1                             # index into sorted scores; higher index = fewer alarms
        best = self.at(score, np.inf, refractory)
        while lo <= hi:
            mid = (lo + hi) // 2
            r = self.at(score, s[mid], refractory)
            if r["false_per_bed_day"] <= budget:
                best, hi = r, mid - 1
            else:
                lo = mid + 1
        return best


def bootstrap(ward, scores, thrs, n=300, seed=SEED):
    """Resample whole patients. For each score/threshold pair returns arrays of hours, caught share and false rate."""
    per = [ward.per_patient(s, t) for s, t in zip(scores, thrs)]
    useful = np.bincount(ward.code[ward.useful], minlength=len(ward.ids))
    days = (np.bincount(ward.code, minlength=len(ward.ids)) - useful) / 24
    rng = np.random.default_rng(seed)
    out = np.zeros((n, len(per), 3))
    for b in range(n):
        k = np.bincount(rng.integers(0, len(ward.ids), len(ward.ids)), minlength=len(ward.ids))
        ks = k * ward.sepsis
        for j, (warn, false) in enumerate(per):
            out[b, j] = (ks @ warn) / ks.sum(), (ks @ (warn > 0)) / ks.sum(), (k @ false) / (k @ days)
    return out


# ---------------------------------------------------------------- one split, ready for modelling

def build(x, fill):
    """Feature frame for one set of hours. 'values' columns are gap-filled; the same columns with the gaps left in start with raw_."""
    X, g = features(x, fill=fill)
    R, _ = features(x, fill=None)
    for c in g["values"]:
        X["raw_" + c] = R[c].to_numpy()
    g["raw"] = ["raw_" + c for c in g["values"]]
    return X, g


def sets(g):
    """The inputs compared everywhere. Hours-since columns can grow as long as the stay, so they act as a hidden clock;
    the 24 hour counts stop carrying stay length after the first day. 'everything' is what most public notebooks feed the model."""
    return {"clock only": g["clock"], "values, gaps filled": g["values"] + g["person"], "values, gaps left in": g["raw"] + g["person"],
            "ordering only": g["ordering"],
            "ordering, counts only": [c for c in g["ordering"] if not c.endswith("_since")],
            "no clock inputs": g["values"] + [c for c in g["ordering"] if not c.endswith("_since")] + g["person"], "everything": g["raw"] + g["ordering"] + g["clock"] + g["person"]}
