"""Load, audit and clean NYC yellow taxi trips. Every validity rule is named and counted; nothing disappears silently."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("NYC_SAMPLE") == "1"                       # small real-data sample for quick code checks
RAW = DATA / ("sample.parquet" if SMOKE else "raw_sample.parquet")
CLEAN = DATA / ("clean_sample.parquet" if SMOKE else "clean.parquet")
MONTHS = ["2024-01"] if SMOKE else os.environ.get("NYC_MONTHS", "2024-01,2024-02").split(",")
JOBS = int(os.environ.get("NYC_JOBS", "1" if SMOKE else "2"))
MONEY = ["fare_amount", "extra", "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge", "congestion_surcharge", "airport_fee"]
FLAG_ONLY = {"total does not add up"}                             # audited and counted, but the trips stay (money bookkeeping flaw, trip itself is fine)
PAY = {0: "flex fare (type 0)", 1: "card", 2: "cash", 3: "no charge", 4: "dispute", 5: "unknown", 6: "voided"}
RATE = {1: "standard", 2: "JFK flat fare", 3: "Newark", 4: "Nassau/Westchester", 5: "negotiated", 6: "group ride", 99: "unknown code"}


def study_window():
    """First instant of the first month up to the first instant after the last month."""
    ms = sorted(pd.Period(m) for m in MONTHS)
    return ms[0].start_time, (ms[-1] + 1).start_time


def add_basics(df):
    """Derived columns used by every rule: duration in minutes, speed, sum of money parts."""
    df = df.copy()
    df["dur_min"] = (df.tpep_dropoff_datetime - df.tpep_pickup_datetime).dt.total_seconds() / 60
    df["speed_mph"] = df.trip_distance / (df.dur_min / 60).where(df.dur_min > 0)
    df["parts_sum"] = df[MONEY].fillna(0).sum(axis=1)
    return df


def load_raw(path=RAW):
    df = pd.read_parquet(path)
    return add_basics(df)


def rules(df):
    """Ordered dict: rule name -> (plain description, boolean mask that is True for a BAD row)."""
    lo, hi = study_window()
    p = df.tpep_pickup_datetime
    d = df.dur_min
    money_neg = (df[["extra", "mta_tax", "tip_amount", "tolls_amount", "improvement_surcharge", "congestion_surcharge", "airport_fee"]] < 0).any(axis=1)
    R = {
        "pickup outside study months": ("pickup time falls outside the months this file should hold (dates like 2002 or 2009)", (p < lo) | (p >= hi)),
        "exact duplicate row": ("every column identical to an earlier row", df.drop(columns=["month"], errors="ignore").duplicated()),
        "dropoff not after pickup": ("dropoff time equals or precedes pickup time", d <= 0),
        "trip under 1 minute": ("trip shorter than one minute", (d > 0) & (d < 1)),
        "trip over 3 hours": ("trip longer than three hours (forgotten meters)", d > 180),
        "zero or negative distance": ("meter distance is zero or below", df.trip_distance <= 0),
        "distance over 100 miles": ("more than 100 miles, farther than any New York trip", df.trip_distance > 100),
        "impossible speed": ("average speed above 80 mph inside a city", df.speed_mph > 80),
        "crawling speed": ("average speed below 1 mph on a trip of 10 minutes or more", (df.speed_mph < 1) & (d >= 10)),
        "fare zero or negative": ("metered fare is zero or below (refunds, test rides)", df.fare_amount <= 0),
        "negative surcharge": ("a surcharge, tip or toll column holds a negative number", money_neg),
        "zone id unknown": ("pickup or dropoff zone is 264 or 265 (Unknown / N/A) or outside 1 to 263", ~df.pulocationid.between(1, 263) | ~df.dolocationid.between(1, 263)),
        "passenger count zero or over 6": ("zero passengers, or more than a yellow cab can carry", (df.passenger_count == 0) | (df.passenger_count > 6)),
        "rate code 99": ("rate code is 99 (not a real code)", df.ratecodeid == 99),
        "missing passenger and rate code": ("passenger count and rate code both empty (flex fare rows, payment type 0)", df.passenger_count.isna() & df.ratecodeid.isna()),
        "total does not add up": ("total_amount differs from fare plus all extras by more than 5 cents", (df.total_amount - df.parts_sum).abs() > 0.05),
    }
    return R


def audit(df):
    """Table of every rule: rows failing it, share, rows failing only this rule. Independent of order."""
    R = rules(df)
    M = pd.DataFrame({k: v[1].fillna(False).astype(bool) for k, v in R.items()})
    n = M.sum(axis=1)
    out = pd.DataFrame({"rule": list(R), "plain words": [v[0] for v in R.values()],
                        "rows failing": M.sum().values, "share %": (100 * M.mean()).round(3).values,
                        "rows failing only this rule": [(M[k] & (n == 1)).sum() for k in R]})
    return out, M


def clean(df):
    """Returns (clean table, waterfall log). Rules are applied in order; each row is charged to the first rule it fails."""
    out, M = audit(df)
    alive = pd.Series(True, index=df.index)
    steps = []
    for k in M.columns:
        hit = M[k] & alive
        if k not in FLAG_ONLY: alive &= ~M[k]
        steps.append({"rule": k, "removed here": 0 if k in FLAG_ONLY else int(hit.sum()), "rows left": int(alive.sum()),
                      "action": "flag only, rows stay" if k in FLAG_ONLY else "drop"})
    log = pd.DataFrame(steps)
    log.insert(1, "rows failing alone or overlapping", out["rows failing"].values)
    c = df[alive].copy()
    c["total_mismatch"] = M.loc[alive, "total does not add up"].values
    c["pay"] = c.payment_type.map(PAY).fillna("other")
    c["rate"] = c.ratecodeid.map(RATE).fillna("other")
    return c.reset_index(drop=True), log


def time_split(df, days=7):
    """train = everything before the tune week; tune = the 7 days before the last 7; exam = the last 7 days.
    If the file holds under 4 weeks (the smoke sample) or a week has under 300 rows, fall back to time fractions. Returns split labels."""
    t = df.tpep_pickup_datetime
    end = t.max().normalize() + pd.Timedelta(days=1)
    e0, t0 = end - pd.Timedelta(days=days), end - pd.Timedelta(days=2 * days)
    lab = np.where(t >= e0, "exam", np.where(t >= t0, "tune", "train"))
    if (t.max() - t.min()).days < 28 or (lab == "tune").sum() < 300 or (lab == "exam").sum() < 300:
        q = t.rank(pct=True)
        lab = np.where(q > .88, "exam", np.where(q > .76, "tune", "train"))
    return pd.Series(lab, index=df.index)
