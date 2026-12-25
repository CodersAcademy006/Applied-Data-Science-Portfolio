"""Load and prepare the claim-frequency file. One row = one policy with its insured time (Exposure, in years)."""
import os, pathlib
import numpy as np, pandas as pd

SMOKE = bool(os.environ.get("INS_SAMPLE"))
PROJ = pathlib.Path(__file__).resolve().parent.parent
RAW = PROJ / "data" / "freq.parquet"
CAT = ["Area", "VehBrand", "VehGas", "Region"]
NUM = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "Density"]
FEATS = NUM + CAT
SEED = 7


def load_raw():
    d = pd.read_parquet(RAW)
    if SMOKE:
        d = d.sample(40000, random_state=0).reset_index(drop=True)
    return d


def prepare(raw):
    """Keeps the raw counts in *_raw columns, then applies the usual cleaning: claims capped at 4, exposure capped at 1 year.
    `sig` is a number that is the same for rows with identical feature values (likely the same car and driver, renewed)."""
    d = raw.copy()
    d["IDpol"] = d.IDpol.astype(int)
    d["VehGas"] = d.VehGas.astype(str).str.strip("'")
    for c in CAT:
        d[c] = d[c].astype(str)
    d["ClaimNb_raw"], d["Exposure_raw"] = d.ClaimNb, d.Exposure
    d["ClaimNb"] = d.ClaimNb.clip(upper=4)
    d["Exposure"] = d.Exposure.clip(upper=1.0)
    d["sig"] = pd.util.hash_pandas_object(d[FEATS], index=False).astype("uint64")
    return d


def split(d, share=0.2, seed=SEED):
    """Development rows and sealed exam rows. Rows with identical features always land on the same side."""
    rs = np.random.RandomState(seed)
    u = d.sig.unique()
    exam_sig = set(rs.choice(u, int(len(u) * share), replace=False))
    m = d.sig.isin(exam_sig).values
    return d[~m].reset_index(drop=True), d[m].reset_index(drop=True)


def folds(d, k=5, seed=SEED):
    """Fold number per row; rows with identical features share a fold."""
    rs = np.random.RandomState(seed)
    u = d.sig.unique()
    f = dict(zip(u, rs.randint(0, k, len(u))))
    return d.sig.map(f).values


def load():
    d = prepare(load_raw())
    return d
