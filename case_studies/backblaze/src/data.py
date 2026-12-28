"""Load the two tables, clean the daily rows, build the one-row-per-drive survival table and the 30-day failure labels."""
import os, re, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SMOKE = os.environ.get("BACKBLAZE_SAMPLE") == "1" or "--synthetic" in sys.argv or "--real-sample" in sys.argv
DATA = Path("/tmp/backblaze_smoke/data") if SMOKE else ROOT / "data"
OUT = Path("/tmp/backblaze_smoke") if SMOKE else ROOT        # where reports/ goes
HORIZON = 30                                                 # "fails within the next 30 days"
EXAM_DRIVE_SHARE = 0.4                                       # share of drives that only ever appear in the final exam
DAYS_PER_YEAR = 365.25


def _hash(serial):
    return pd.util.hash_pandas_object(pd.Series(serial).astype(str), index=False).to_numpy()


def healthy_sample_mask(serial, k):
    """True for 1 drive in k, chosen by a hash of the serial number (same drive, same answer, every day)."""
    return _hash(serial) % np.uint64(k) == 0


def exam_drive_mask(serial):
    """True for the drives kept for the final exam. Uses other bits of the hash than the healthy sample, so the two draws are independent."""
    return ((_hash(serial) >> np.uint64(20)) % np.uint64(100)) < int(EXAM_DRIVE_SHARE * 100)


def fold_of(serial, n=3):
    return ((_hash(serial) >> np.uint64(36)) % np.uint64(n)).astype(int)


def maker(model):
    m = str(model).upper()
    if re.match(r"^(SEAGATE|ST\d)", m): return "Seagate"
    if re.match(r"^(HGST|HITACHI|HU[HSA]|HD[SET])", m): return "HGST"
    if re.match(r"^(WDC|WD\d|WUH)", m): return "Western Digital"
    if re.match(r"^(TOSHIBA|MG\d|MD\d|DT\d)", m): return "Toshiba"
    return "Other"


def load_drives():
    d = pd.read_parquet(DATA / "drives.parquet")
    d["maker"] = d.model.map(maker)
    return d


def load_days(columns=None):
    d = pd.read_parquet(DATA / "driveday.parquet", columns=columns)
    if "model" in d: d["model"] = d.model.astype("category")
    return d


def smart_columns(df):
    return [c for c in df.columns if c.startswith("smart_")]


def smart_id(col):
    return int(col.split("_")[1])


def clean_days(df):
    """Returns (clean rows, log of (rule, rows removed))."""
    log, out = [], df
    def drop(name, mask):
        nonlocal out
        log.append((name, int(mask.sum()))); out = out[~mask]
    drop("exact duplicate drive-day", out.duplicated(["serial_number", "date"]))
    drop("capacity_bytes <= 0 (junk code -1)", out.capacity_bytes <= 0)
    return out, log


def drive_table(drives, min_days=2, max_age_years=15):
    """One row per drive for survival analysis.
    Time scale = age in days. A drive is first seen at age_in (from its power-on hours) and watched for n_days days, so
    it is at risk on ages (age_in, age_out]. If it failed the event happens at age_out; otherwise it is censored there."""
    d = drives.copy()
    d["maker"] = d.model.map(maker)
    d["cap_tb"] = (d.capacity_bytes / 1e12).round(0)
    d["age_in"] = np.floor(d.first_h9 / 24)
    d["age_known"] = d.age_in.notna() & (d.age_in >= 0) & (d.age_in <= max_age_years * DAYS_PER_YEAR)
    d["age_in"] = d.age_in.where(d.age_known)
    d["age_out"] = d.age_in + d.n_days
    d["event"] = d.failed.astype(int)
    d["status"] = np.where(d.event == 1, "failed", np.where(d.last_date < d.last_date.max() - pd.Timedelta(days=2), "left the data without failing", "still running"))
    d["exposure_days"] = d.n_days
    d["usable"] = d.age_known & (d.n_days >= 1)
    return d


def add_labels(days, drives, horizon=HORIZON):
    """days_to_fail for rows of failed drives (0 = the failure row itself) and the 30-day label y.
    y = 1 if the drive fails 1..horizon days after the reading. The failure-day row is dropped (nothing left to predict).
    Healthy drives are only used up to (last date - horizon) because later rows have no full follow-up window."""
    fd = drives.loc[drives.failed == 1].set_index("serial_number").last_date
    d = days.copy()
    d["fail_date"] = d.serial_number.map(fd)
    d["days_to_fail"] = (d.fail_date - d.date).dt.days
    last = d.date.max()
    ok_failed = d.fail_date.notna() & (d.days_to_fail >= 1) & (d.date <= last - pd.Timedelta(days=horizon))      # same cut-off as healthy rows, otherwise the last month holds failed drives only and the weighted rates there are inflated
    ok_healthy = d.fail_date.isna() & (d.date <= last - pd.Timedelta(days=horizon))
    d = d[ok_failed | ok_healthy].copy()
    d["y"] = (d.days_to_fail.le(horizon) & d.days_to_fail.notna()).astype(int)
    d["exam_drive"] = exam_drive_mask(d.serial_number)
    return d


def split_dates(d, horizon=HORIZON):
    """Final exam = the last 35% of usable days; development = the days that end at least `horizon` days before the exam starts
    (so no development label looks into the exam period)."""
    lo, hi = d.date.min(), d.date.max()
    span = (hi - lo).days
    exam_start = lo + pd.Timedelta(days=int(span * .65))
    dev_end = exam_start - pd.Timedelta(days=horizon + 1)
    return dev_end, exam_start


def dev_exam(d):
    dev_end, exam_start = split_dates(d)
    dev = d[(~d.exam_drive) & (d.date <= dev_end)].copy()
    exam = d[(d.exam_drive) & (d.date >= exam_start)].copy()
    return dev, exam


def thin(df, frac, seed=0):
    """Keep every row of drives that fail and a fraction of the other rows; weights go up by 1/frac so totals stay unbiased."""
    rng = np.random.default_rng(seed)
    keep = (df.y == 1) | (rng.random(len(df)) < frac)
    out = df[keep].copy()
    out["drive_weight"] = out.weight                      # what one drive stands for in drive-level tables (thinning must not change it)
    out["weight"] = np.where(out.y == 1, out.weight, out.weight / frac)
    return out


MAKER_COLOR = {"Seagate": "#d95f02", "HGST": "#1b9e77", "Western Digital": "#7570b3", "Toshiba": "#e7298a", "Other": "#8c8c8c"}


def prepare():
    """Everything the notebooks need: (drive table, clean daily rows, labelled daily rows with weights)."""
    T = drive_table(load_drives())
    days, log = clean_days(load_days())
    return T, days, add_labels(days, T), log
