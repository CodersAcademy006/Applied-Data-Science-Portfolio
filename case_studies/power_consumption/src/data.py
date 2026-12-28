"""Load the hourly table built by get_data.py and turn it into hourly and daily series.
Every rule for the '?' readings is written here once: a bucket is NaN (unknown) when too few minutes in it have a real reading.
Nothing is filled with zero and nothing is interpolated in this file."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from dateutil.easter import easter

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("POWER_SAMPLE") == "1"          # small knobs for quick code checks; the data itself is the real series
OUT_DIR = "/tmp/power_smoke" if SMOKE else str(ROOT)
DAY_MIN_COVER = 0.90      # a day counts as measured when at least 90% of its 1,440 minutes have a real reading
HOUR_MIN_COVER = 0.75     # an hour counts as measured when at least 45 of its 60 minutes have a real reading
GAP = 7                   # days left empty between the end of training data and the first scored day
EXAM_DAYS = 180           # the sealed final exam: the last 180 measured days
VAL_DAYS, N_FOLDS = 90, 3  # rolling-origin backtest on the development part: three 90-day blocks


def knob(full, smoke):
    """Heavy sizes live here: the full number on Kaggle, a tiny one in smoke mode."""
    return smoke if SMOKE else full


def load_hourly():
    h = pd.read_parquet(DATA / "hourly.parquet")
    h = h.reindex(pd.date_range(h.index.min(), h.index.max(), freq="h"))
    h.index.name = "hour"
    h["n_obs"] = h.n_obs.fillna(0)
    return h


def load_outages():
    return pd.read_parquet(DATA / "outages.parquet")


def load_minutes():
    p = DATA / ("minutes_sample.parquet" if SMOKE else "minutes.parquet")
    return pd.read_parquet(p)


def hourly_series(h):
    """Average power (kW) per hour, NaN when fewer than 45 minutes had a reading. In kW an hour's average equals its energy in kWh."""
    s = (h.gap_sum / h.n_obs).where(h.n_obs >= 60 * HOUR_MIN_COVER)
    s.name = "kw"
    return s


def daily_frame(h):
    """One row per day. kwh = average power on measured minutes x 24 hours, so a few missing minutes do not shrink the day.
    Days with under 90% of minutes measured get NaN (unknown)."""
    d = h.resample("D").agg({"gap_sum": "sum", "sm1_sum": "sum", "sm2_sum": "sum", "sm3_sum": "sum", "volt_sum": "sum", "n_obs": "sum", "n_rows": "sum"})
    ok = d.n_obs >= 1440 * DAY_MIN_COVER
    per_min = lambda c: d[c] / d.n_obs
    out = pd.DataFrame(index=d.index)
    out["coverage"] = d.n_obs / 1440
    out["kwh"] = (per_min("gap_sum") * 24).where(ok)
    for i in (1, 2, 3):                                  # sub-meters are in watt-hours per minute
        out[f"sm{i}_kwh"] = (per_min(f"sm{i}_sum") * 1440 / 1000).where(ok)
    out["other_kwh"] = out.kwh - out[["sm1_kwh", "sm2_kwh", "sm3_kwh"]].sum(axis=1)
    out["volt"] = (d.volt_sum / d.n_obs).where(ok)
    out.index.name = "day"
    return out


def french_holidays(years):
    """Public holidays in France (the household is near Paris)."""
    out = set()
    for y in years:
        for m, dd in [(1, 1), (5, 1), (5, 8), (7, 14), (8, 15), (11, 1), (11, 11), (12, 25)]:
            out.add(pd.Timestamp(y, m, dd))
        e = pd.Timestamp(easter(y))
        out |= {e + pd.Timedelta(days=k) for k in (1, 39, 50)}
    return out


def period_label(idx):
    """Plain-language period of the year for error analysis: public holiday, Christmas break, summer break, ordinary."""
    hol = french_holidays(range(idx.year.min(), idx.year.max() + 1))
    lab = pd.Series("ordinary day", index=idx)
    md = idx.month * 100 + idx.day
    lab[(md >= 1220) | (md <= 105)] = "Christmas break (20 Dec to 5 Jan)"
    lab[(md >= 715) & (md <= 831)] = "summer break (15 Jul to 31 Aug)"
    lab[idx.isin(list(hol))] = "public holiday"
    return lab


def season(idx):
    m = idx.month
    return pd.Series(np.select([m.isin([12, 1, 2]), m.isin([3, 4, 5]), m.isin([6, 7, 8])], ["winter", "spring", "summer"], "autumn"), index=idx)


def split_dates(daily):
    """Last measured day, exam window, development window. The exam is the last EXAM_DAYS days; the gap sits before it."""
    last = daily.kwh.last_valid_index()
    exam_start = last - pd.Timedelta(days=EXAM_DAYS - 1)
    dev_end = exam_start - pd.Timedelta(days=GAP + 1)
    return exam_start, last, dev_end
