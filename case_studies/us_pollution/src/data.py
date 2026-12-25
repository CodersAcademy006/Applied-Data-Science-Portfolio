"""Load the US pollution tables. One place for the split dates, the coverage rule and the policy dates."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("POL_SAMPLE") == "1"
OUT_DIR = "/tmp/pol_smoke" if SMOKE else str(ROOT)
POLS = ["NO2", "O3", "SO2", "CO"]
UNITS = {"NO2": "ppb", "O3": "ppm", "SO2": "ppb", "CO": "ppm"}
MIN_DAYS = 20                      # a site-month counts only if the monitor reported on at least 20 days
EXAM_START = pd.Timestamp("2014-01-01")   # sealed final exam: every month from here to the end of the file
SEED = 42
# Dates people often tie to air rules. Dates are from memory of public EPA pages and are only labels: the study tests them against random dates.
POLICY = {
    "NOx SIP Call (ozone season starts)": "2004-05-01",
    "Highway diesel sulfur cut (ULSD)": "2006-10-01",
    "CAIR first NOx season": "2009-01-01",
    "CAIR SO2 cap starts": "2010-01-01",
    "Ozone standard tightened (75 ppb)": "2008-03-01",
    "Cross-State rule finalised": "2011-07-01",
}
CONTROL = {"Recession starts": "2007-12-01", "Recession ends": "2009-06-01"}


def site_month():
    """One row per site, pollutant and month: mean of the daily means, number of days, city, state."""
    t = pd.read_parquet(DATA / "site_month.parquet")
    t["month"] = pd.to_datetime(t["month"])
    if SMOKE:
        keep = sorted(t.site.unique())[::12]
        t = t[t.site.isin(keep)]
    return t


def dev_exam(t):
    return t[t.month < EXAM_START].copy(), t[t.month >= EXAM_START].copy()


def good(t):
    return t[t.days >= MIN_DAYS]
