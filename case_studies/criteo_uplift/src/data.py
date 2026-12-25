"""Load the fixed sample, split it into development rows and the sealed exam half, audit it.

CRITEO_SAMPLE=1 switches to the 30,000 synthetic rows (Mac smoke test). Notebooks 00-02 only ever call dev(); only
notebook 03 calls open_exam(), which leaves a marker file so the 'opened once' claim can be checked."""
import json, os, time
from pathlib import Path
import numpy as np, pandas as pd

SMOKE = bool(os.environ.get("CRITEO_SAMPLE"))
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SRC = DATA / ("synthetic.parquet" if SMOKE else "sample.parquet")
COUNTS = DATA / "full_counts.json"
FEATS = [f"f{i}" for i in range(12)]
SPLIT_SEED = 7
OUT = Path("/tmp/criteo_smoke") if SMOKE else ROOT
CACHE = Path("/tmp/criteo_smoke/cache") if SMOKE else ROOT / "cache"


def load_sample():
    df = pd.read_parquet(SRC).reset_index(drop=True)
    df["row_id"] = np.arange(len(df))
    need = FEATS + ["treatment", "conversion", "visit", "exposure"]
    assert all(c in df.columns for c in need), "missing columns"
    return df


def _halves(n):
    idx = np.random.default_rng(SPLIT_SEED).permutation(n)
    return np.sort(idx[n // 2:]), np.sort(idx[:n // 2])   # dev, exam


def dev(df=None):
    """The development half: everything is explored, tuned and cross-validated here."""
    df = load_sample() if df is None else df
    return df.iloc[_halves(len(df))[0]].reset_index(drop=True)


def open_exam(df=None):
    """The sealed half. Called once, in notebook 03. Writes a marker with the time; a second call prints a warning."""
    df = load_sample() if df is None else df
    OUT.mkdir(parents=True, exist_ok=True)
    mark = OUT / "exam_opened.txt"
    if mark.exists():
        print("WARNING: the exam half was opened before:", mark.read_text().strip())
    mark.write_text(time.strftime("opened %Y-%m-%d %H:%M:%S"))
    return df.iloc[_halves(len(df))[1]].reset_index(drop=True)


def full_counts():
    """Rates measured on the whole 14M-row file by get_data.py (None in smoke mode)."""
    return json.loads(COUNTS.read_text()) if COUNTS.exists() and not SMOKE else None


def audit(df):
    """Counts of every data-quality issue we look for."""
    t, v, c, e = df.treatment, df.visit, df.conversion, df.exposure
    return {
        "rows": len(df),
        "missing cells": int(df.isna().sum().sum()),
        "exact duplicate rows": int(df.drop(columns="row_id", errors="ignore").duplicated().sum()),
        "treatment not 0/1": int((~t.isin([0, 1])).sum()),
        "visit not 0/1": int((~v.isin([0, 1])).sum()),
        "conversion not 0/1": int((~c.isin([0, 1])).sum()),
        "conversion without a visit": int(((c == 1) & (v == 0)).sum()),
        "exposed but in control": int(((e == 1) & (t == 0)).sum()),
        "exposed treated users": int(((e == 1) & (t == 1)).sum()),
        "constant feature columns": int((df[FEATS].nunique() <= 1).sum()),
        "infinite feature cells": int(np.isinf(df[FEATS].to_numpy()).sum()),
    }
