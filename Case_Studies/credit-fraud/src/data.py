"""Load, audit, clean and split the credit card fraud data. Every cleaning rule is logged with a count."""
from pathlib import Path
import numpy as np
import pandas as pd

import os
DATA = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
_KAGGLE = sorted(Path("/kaggle/input").glob("**/creditcard.csv")) if Path("/kaggle/input").exists() else []
if not DATA.exists() and _KAGGLE:
    DATA = _KAGGLE[0]
V = [f"V{i}" for i in range(1, 29)]
REVIEW_COST = 5.0   # assumed cost in currency units of a human reviewing one alert


def load_raw(path=DATA):
    """SMOKE=1 in the environment keeps a 20,000-row random sample (up to 400 frauds) for quick checks on a small machine."""
    df = pd.read_csv(path)
    if os.environ.get("SMOKE"):
        fr = df[df.Class == 1].sample(min(400, int(df.Class.sum())), random_state=0)
        df = pd.concat([fr, df[df.Class == 0].sample(20000 - len(fr), random_state=0)]).sort_values("Time", kind="stable")
    return df


def audit(df):
    """Counts of every data-quality issue we check for."""
    return {
        "rows": len(df),
        "frauds": int(df.Class.sum()),
        "missing cells": int(df.isna().sum().sum()),
        "exact duplicate rows": int(df.duplicated().sum()),
        "duplicate rows that are fraud": int(df[df.duplicated()].Class.sum()),
        "Amount equal to 0": int((df.Amount == 0).sum()),
        "negative Amount": int((df.Amount < 0).sum()),
        "Time not sorted": int((df.Time.diff().dropna() < 0).sum()),
    }


def clean(df):
    """Returns (clean_df, log). Rule: drop exact duplicate rows, keep the first copy. Order by Time."""
    log = []
    out = df.sort_values("Time", kind="stable")
    d = int(out.duplicated().sum()); log.append(("exact duplicate rows (kept first copy)", d))
    out = out.drop_duplicates().reset_index(drop=True)
    return out, log


def time_split(df, test_frac=.2):
    """Train on the earliest rows, test on the latest. df must be sorted by Time."""
    cut = int(len(df) * (1 - test_frac))
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)
