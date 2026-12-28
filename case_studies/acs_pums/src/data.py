"""Loading the cached PUMS parquet (full or smoke sample) and the fixed exam split."""
import os
from pathlib import Path
import numpy as np, pandas as pd

SMOKE = os.environ.get("ACS_SAMPLE") == "1"
STATE, YEAR = os.environ.get("ACS_STATE", "pa").lower(), os.environ.get("ACS_YEAR", "2024")
PROJ = Path(__file__).resolve().parents[1]
RAW = PROJ / "data" / ("sample.parquet" if SMOKE else f"acs_{STATE}_{YEAR}.parquet")


def load_raw():
    if not RAW.exists():
        raise FileNotFoundError(f"{RAW} missing: run `python get_data.py` first")
    return pd.read_parquet(RAW)


def bucket(serialno, k=5):
    """Stable household bucket. Bucket 0 is the final exam (about 20% of households), opened once in notebook 03."""
    return (pd.util.hash_array(serialno.astype(str).to_numpy()) % np.uint64(k)).astype(int)


def split_exam(df):
    m = bucket(df.SERIALNO) == 0
    return df[~m], df[m]
