"""Load the daily Ethereum table. One place for the split sizes and the smoke-mode knobs."""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("ETH_SAMPLE") == "1"          # small knobs for a quick code check; the data is always the real file
OUT_DIR = "/tmp/eth_smoke" if SMOKE else str(ROOT)
EXAM_DAYS = 365       # the sealed final exam: the last 365 scored days
FOLD_DAYS, N_FOLDS = 180, 4   # rolling-origin backtest on the development part
WARMUP = 60           # first rows are dropped so every rolling feature has a full window
SEED = 42


def knob(full, smoke):
    return smoke if SMOKE else full


def load_daily():
    """One row per calendar day, oldest first. Columns: open high low close volume mcap. The index is the UTC day."""
    raw = pd.read_csv(DATA / "eth_daily.csv")
    d = pd.DataFrame({"open": raw.open, "high": raw.high, "low": raw.low, "close": raw.close, "volume": raw.volume, "mcap": raw.marketCap})
    d.index = pd.to_datetime(raw.timeOpen, utc=True).dt.tz_localize(None).dt.normalize()
    d.index.name = "day"
    d = d[~d.index.duplicated()].sort_index()
    assert d.index.equals(pd.date_range(d.index.min(), d.index.max())), "calendar days are missing"
    return d


def file_facts():
    return json.loads((DATA / "file_facts.json").read_text())
