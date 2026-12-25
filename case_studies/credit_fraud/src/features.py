"""Feature engineering. Uses only the row itself (no labels, no other rows), so it is safe before the split."""
import numpy as np
import pandas as pd
from data import V


def add_features(df):
    f = df.copy()
    f["hour"] = (f.Time // 3600) % 24                 # hour of day, 0-23 (first transaction taken as hour 0)
    f["log_amount"] = np.log1p(f.Amount)
    f["round_amount"] = (f.Amount % 1 == 0).astype(int)   # whole-number amounts, a card-testing habit
    f["tiny_amount"] = (f.Amount < 2).astype(int)
    return f

BASE = V + ["log_amount", "hour"]
NO_TIME = V + ["log_amount"]
ENG = V + ["log_amount", "hour", "round_amount", "tiny_amount"]
