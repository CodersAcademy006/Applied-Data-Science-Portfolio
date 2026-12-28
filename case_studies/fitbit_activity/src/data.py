"""Load the daily table built by get_data.py and apply the study's rules, written once, here.

Rules
* A day is "worn" when the tracker has all 1,440 minutes and at least 30 of them show a step. Notebook 01 checks this cut against the data.
  Days that are not worn stay unknown (NaN). They are never filled with zero and never interpolated.
* The sealed exam is the last stretch of the file: forecasts for 29 April to 11 May 2016. Notebooks 00 to 02 only ever see days before 29 April.
  `dev_daily()` enforces that, and `exam_daily()` is called in notebook 03 only.
* Forecast windows are 14-day stretches. V (15 to 28 April) is the development window, X (29 April to 11 May) is the exam.
"""
import json, os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT_DIR = str(ROOT)
SEED = 42
MIN_MOVING = 30                                  # minutes with at least one step for a day to count as worn
EXAM_START = pd.Timestamp("2016-04-29")           # target days from here on are the sealed exam
EXAM_END = pd.Timestamp("2016-05-11")             # 12 May is a half day, the file stops at 16:00
V_START, V_END = pd.Timestamp("2016-04-15"), pd.Timestamp("2016-04-28")
KS = [0, 1, 2, 3, 5, 7, 10, 14, 21]               # days of own history the personal baseline may use
MAX_K = max(KS)
MIN_WINDOW_ROWS = 7                                # a person is scored in a window only with at least 7 usable forecast days in it


def load_daily():
    d = pd.read_parquet(DATA / "daily.parquet")
    d["date"] = pd.to_datetime(d.date)
    d["worn"] = (d.n_minutes == 1440) & (d.moving_minutes >= MIN_MOVING)
    d["full_day"] = d.n_minutes == 1440
    d["steps_w"] = d.steps.where(d.worn)         # unknown when not worn
    d["steps_raw"] = d.steps.where(d.full_day)    # zeros kept, used only to measure what ignoring wear does
    d["sleep_h"] = d.sleep_asleep / 60
    d["dow"] = d.date.dt.dayofweek
    codes = {i: f"P{n+1:02d}" for n, i in enumerate(sorted(d.Id.unique()))}
    d["person"] = d.Id.map(codes)
    return d


def dev_daily():
    """Everything before the exam window. Nothing from 29 April on leaves this function."""
    d = load_daily()
    return d[d.date < EXAM_START].reset_index(drop=True)


def exam_daily():
    """The full file including the exam days. Only notebook 03 calls this."""
    return load_daily()


def facts():
    return json.loads((DATA / "file_facts.json").read_text())
