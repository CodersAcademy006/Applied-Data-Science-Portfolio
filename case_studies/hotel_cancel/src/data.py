"""Load, rebuild dates, audit and clean the hotel booking data. Every cleaning rule is logged with a count."""
from pathlib import Path
import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data" / "hotel_bookings.csv"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]
DEV_END = pd.Timestamp("2016-12-31")   # arrivals up to here = practice data; arrivals after = final exam
LEAK = ["reservation_status", "reservation_status_date"]            # reveal the outcome
LATE = ["assigned_room_type", "booking_changes", "required_car_parking_spaces", "total_of_special_requests"]  # arrive after booking


import os, tempfile
SMOKE = os.environ.get("HOTEL_SMOKE") == "1"   # smoke run: 20,000 real rows, outputs go to a temp folder
SMOKE_ROWS = 20000


def out_dir(proj):
    """Where reports are written: the project, or a temp folder during a smoke run."""
    return Path("/tmp/hotel_smoke") if SMOKE else proj


def _smoke(df):
    return df.sample(SMOKE_ROWS, random_state=0).reset_index(drop=True) if SMOKE and len(df) > SMOKE_ROWS else df


def read_plain(path=DATA):
    """The file exactly as written (text NULL and NA kept as text)."""
    return _smoke(pd.read_csv(path, keep_default_na=False))


def load_raw(path=DATA):
    """'NULL' and 'NA' strings become real missing values (agent, company, country, children)."""
    df = _smoke(pd.read_csv(path, na_values=["NULL", "NA"], keep_default_na=False))
    m = {n: i + 1 for i, n in enumerate(MONTHS)}
    df["arrival_date"] = pd.to_datetime(dict(year=df.arrival_date_year, month=df.arrival_date_month.map(m), day=df.arrival_date_day_of_month))
    df["status_date"] = pd.to_datetime(df.reservation_status_date)
    return df


def audit(df):
    """Counts for each trap we check."""
    guests = df.adults + df.children.fillna(0) + df.babies
    return {
        "rows": len(df), "exact duplicate rows": int(df.drop(columns=["arrival_date", "status_date"]).duplicated().sum()),
        "adr < 0": int((df.adr < 0).sum()), "adr == 0": int((df.adr == 0).sum()), "adr > 1000": int((df.adr > 1000).sum()),
        "adults == 0": int((df.adults == 0).sum()), "no guests at all": int((guests == 0).sum()),
        "children missing": int(df.children.isna().sum()), "agent missing": int(df.agent.isna().sum()),
        "company missing": int(df.company.isna().sum()), "country missing": int(df.country.isna().sum()),
        "lead_time > 365": int((df.lead_time > 365).sum()), "zero-night stays": int((df.stays_in_weekend_nights + df.stays_in_week_nights == 0).sum()),
    }


def clean(df):
    """Returns (clean_df, log). Drops impossible rows and fills gaps with explicit labels."""
    log, out = [], df.copy()
    for name, mask in [
        ("adr below 0 (a negative price)", out.adr < 0),
        ("adr above 1000 (a 5400 per night entry)", out.adr > 1000),
        ("no guests at all (adults, children, babies all 0)", (out.adults + out.children.fillna(0) + out.babies) == 0),
    ]:
        log.append((name, int(mask.sum()))); out = out[~mask]
    log.append(("children missing, set to 0", int(out.children.isna().sum()))); out["children"] = out.children.fillna(0).astype(int)
    log.append(("country missing, labelled 'Unknown'", int(out.country.isna().sum()))); out["country"] = out.country.fillna("Unknown")
    out["has_agent"] = out.agent.notna().astype(int); out["has_company"] = out.company.notna().astype(int)
    log.append(("agent missing, flag has_agent = 0", int((out.has_agent == 0).sum())))
    log.append(("company missing, flag has_company = 0", int((out.has_company == 0).sum())))
    return out.reset_index(drop=True), log
