"""Load, audit and clean the diamonds data. Every cleaning rule is logged with a count."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "diamonds.csv"
CUT = ["Fair", "Good", "Very Good", "Premium", "Ideal"]
COLOR = ["J", "I", "H", "G", "F", "E", "D"]          # J worst .. D best
CLARITY = ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"]  # worst .. best


def load_raw(path=DATA):
    df = pd.read_csv(path, index_col=0).reset_index(drop=True)
    for c, order in [("cut", CUT), ("color", COLOR), ("clarity", CLARITY)]:
        df[c] = pd.Categorical(df[c], categories=order, ordered=True)
    return df


def audit(df):
    """Counts of every data-quality issue we check for."""
    volume_depth = 100 * 2 * df.z / (df.x + df.y)
    return {
        "rows": len(df),
        "missing cells": int(df.isna().sum().sum()),
        "exact duplicate rows": int(df.duplicated().sum()),
        "zero x/y/z": int((df[["x", "y", "z"]] == 0).any(axis=1).sum()),
        "y or z > 20 mm": int(((df.y > 20) | (df.z > 20)).sum()),
        "depth% disagrees with x,y,z (>1pt)": int(((df.depth - volume_depth).abs() > 1).sum()),
        "price at ceiling (>18000)": int((df.price > 18000).sum()),
    }


def clean(df):
    """Returns (clean_df, log). Rules: drop zero or impossible dimensions, drop exact duplicates."""
    log, out = [], df.copy()
    for name, mask in [
        ("zero x/y/z", (out[["x", "y", "z"]] == 0).any(axis=1)),
        ("y or z > 20 mm (entry errors)", (out.y > 20) | (out.z > 20)),
    ]:
        log.append((name, int(mask.sum()))); out = out[~mask]
    d = int(out.duplicated().sum()); log.append(("exact duplicates (kept first)", d))
    out = out.drop_duplicates().reset_index(drop=True)
    return out, log
