"""PaySim data: load the Kaggle csv (or a tiny synthetic stand-in for smoke runs), add past-only account features,
and draw the working sample (all frauds, a fixed share of normals, with weights that put the real mix back)."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

SMOKE = os.environ.get("PAYSIM_SAMPLE") == "1"          # synthetic 60k-row stand-in, for checking code on a small machine
ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/paysim_smoke") if SMOKE else ROOT      # smoke files never touch the repo
DATA, CACHE = WORK / "data", WORK / "data" / "cache"
FULL, SAMPLE = DATA / "full.parquet", DATA / "sample.parquet"
NORMAL_SHARE = float(os.environ.get("PAYSIM_NORMAL_SHARE", "0.5" if SMOKE else "0.05"))   # fraction of normal rows kept in the sample
SCOPE = ["TRANSFER", "CASH_OUT"]     # the only types that ever carry fraud (proved in notebook 01 on all rows)
LABEL_LAG = 24                       # hours until a fraud label is known to the bank (used by the past-fraud feature)
DEV_END = 600                        # steps 1..600 = development, 601..743 = sealed final exam
RAW_COLS = {"step": "step", "type": "type", "amount": "amount", "oldbalanceOrg": "old_orig", "newbalanceOrig": "new_orig",
            "oldbalanceDest": "old_dest", "newbalanceDest": "new_dest", "isFraud": "is_fraud", "isFlaggedFraud": "flagged"}


def find_csv():
    for base in ("/kaggle/input", str(DATA), str(ROOT / "data")):
        hits = sorted(Path(base).rglob("PS_*.csv")) if Path(base).exists() else []
        if hits:
            return hits[0]
    raise FileNotFoundError("PaySim csv not found: attach Kaggle dataset ealaxi/paysim1 or put it in data/")


def read_csv(path):
    """Read the real file. Account names become integer ids; only the first letter of the destination name is kept (C = customer, M = merchant)."""
    df = pd.read_csv(path, dtype={"type": "category", "nameOrig": "category", "nameDest": "category"})
    d = df["nameDest"]
    merchant = np.asarray(d.cat.categories.str.startswith("M"))[d.cat.codes.values]
    out = df.rename(columns=RAW_COLS)[list(RAW_COLS.values())].copy()
    out["type"] = out["type"].astype(str)
    out["orig_id"] = df["nameOrig"].cat.codes.astype("int32").values
    out["dest_id"] = d.cat.codes.astype("int32").values
    out["dest_merchant"] = merchant
    for c in ("is_fraud", "flagged"):
        out[c] = out[c].astype("int8")
    return out


def synthetic(n=60_000, seed=0):
    """A small made-up frame with the same columns and the same quirks as PaySim (fraud only in TRANSFER/CASH_OUT, fraud empties the
    sender, mule destinations are reused, merchants carry no balances). Only for smoke runs. Numbers from it mean nothing."""
    r = np.random.default_rng(seed)
    t = r.choice(["PAYMENT", "CASH_OUT", "CASH_IN", "TRANSFER", "DEBIT"], n, p=[.34, .35, .22, .085, .005])
    step = np.sort(r.integers(1, 744, n))
    amt = np.round(np.exp(r.normal(11, 1.3, n)) / 40, 2) + 1
    old_o = np.round(np.exp(r.normal(10.5, 2.2, n)), 2) * (r.random(n) > .3)
    old_o = np.maximum(old_o, amt * (r.random(n) > .8))
    new_o = np.maximum(old_o - amt, 0)
    merch = np.isin(t, ["PAYMENT", "DEBIT"])
    old_d = np.round(np.exp(r.normal(11, 2, n)), 2) * (r.random(n) > .35)
    new_d = old_d + amt
    old_d[merch] = 0; new_d[merch] = 0
    scope = np.isin(t, SCOPE)
    fraud = scope & (r.random(n) < .02)
    dest = r.integers(0, n // 3, n)
    mules = r.integers(0, 150, n) + n
    amt[fraud] = np.minimum(amt[fraud] * 8, 10_000_000)
    old_o[fraud] = amt[fraud]; new_o[fraud] = 0
    old_d[fraud] = 0
    new_d[fraud] = np.where(t[fraud] == "TRANSFER", 0, amt[fraud])
    dest[fraud & (t == "TRANSFER")] = mules[fraud & (t == "TRANSFER")]
    flagged = (fraud & (t == "TRANSFER") & (amt > 200_000) & (r.random(n) < .3)).astype("int8")
    orig = np.arange(n); orig[r.random(n) < .001] = 7
    return pd.DataFrame({"step": step, "type": t, "amount": amt, "old_orig": old_o, "new_orig": new_o, "old_dest": old_d, "new_dest": new_d,
                         "is_fraud": fraud.astype("int8"), "flagged": flagged, "orig_id": orig.astype("int32"),
                         "dest_id": dest.astype("int32"), "dest_merchant": merch})


def _past_before(df, key):
    """For every row: how many rows, and how much money, the same account saw in STRICTLY EARLIER hours (same-hour rows never count,
    because their order inside the hour is unknown). df must be sorted by step."""
    g = df.groupby([key, "step"], sort=True)["amount"].agg(["size", "sum"])
    past = g.groupby(level=0).cumsum() - g
    j = df[[key, "step"]].join(past, on=[key, "step"])
    return j["size"].fillna(0).values, j["sum"].fillna(0).values


def add_past_features(df):
    """Account history built from the past only. Sorted by step first. Labels are used only after LABEL_LAG hours (a fraud is not known the minute it happens)."""
    df = df.sort_values("step", kind="stable").reset_index(drop=True)
    df["hour"] = (df.step % 24).astype("int8"); df["day"] = ((df.step - 1) // 24).astype("int16")
    df["dest_n_past"], df["dest_amt_past"] = _past_before(df, "dest_id")
    rep = df.orig_id.duplicated(keep=False)            # origin accounts almost never repeat: only compute for the ones that do
    n_o = np.zeros(len(df))
    if rep.any():
        n_o[rep.values] = _past_before(df[rep].reset_index(drop=True), "orig_id")[0]
    df["orig_n_past"] = n_o
    lag = np.zeros(len(df))
    fr = df[df.is_fraud == 1]
    if len(fr):
        fsteps = fr.groupby("dest_id")["step"].apply(lambda s: np.sort(s.values)).to_dict()
        sub = df[df.dest_id.isin(list(fsteps))]
        for d, idx in sub.groupby("dest_id").indices.items():
            pos = sub.index.values[idx]
            lag[pos] = np.searchsorted(fsteps[d], df.step.values[pos] - LABEL_LAG, side="right")
    df["dest_fraud_past"] = lag
    return df


def build_full():
    df = synthetic() if SMOKE else read_csv(find_csv())
    return add_past_features(df)


def make_sample(df, share=None, seed=42):
    """In-scope rows: every fraud, a fixed share of normals. w = 1 for fraud, 1/share for a kept normal, so weighted sums match the full file."""
    share = NORMAL_SHARE if share is None else share
    d = df[df.type.isin(SCOPE)]
    keep = (d.is_fraud == 1) | (np.random.default_rng(seed).random(len(d)) < share)
    s = d[keep].copy()
    s["w"] = np.where(s.is_fraud == 1, 1.0, 1.0 / share)
    return s.reset_index(drop=True)


def build_all():
    DATA.mkdir(parents=True, exist_ok=True); CACHE.mkdir(parents=True, exist_ok=True)
    df = build_full(); df.to_parquet(FULL)
    s = make_sample(df); s.to_parquet(SAMPLE)
    return df, s


def load_full(cols=None):
    if not FULL.exists():
        build_all()
    return pd.read_parquet(FULL, columns=cols)


def load_sample():
    if not SAMPLE.exists():
        build_all()
    return pd.read_parquet(SAMPLE)


def split(s):
    """Time split on the hour counter. Development = steps 1..DEV_END, final exam = the rest. The exam is read only in notebook 03."""
    return s[s.step <= DEV_END].reset_index(drop=True), s[s.step > DEV_END].reset_index(drop=True)
