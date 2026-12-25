"""Load the listings, find the junk (fake prices, impossible odometers and years), and clean."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("USEDCARS_SAMPLE") == "1"          # small sample, only to test the code
RAW = DATA / ("sample.parquet" if SMOKE else "vehicles.parquet")
CLEAN = DATA / ("clean_sample.parquet" if SMOKE else "clean.parquet")


def _post_year(path=RAW, default=2021):
    """Year the listings were posted, read from the file's own posting dates (the median year), so car age and the year limits follow the data."""
    try:
        return int(pd.to_datetime(pd.read_parquet(path, columns=["posting_date"]).posting_date, errors="coerce").dt.year.median())
    except Exception:
        return default


POST_YEAR = _post_year()
PRICE_MIN, PRICE_MAX = 500, 150_000
YEAR_MIN, YEAR_MAX = 1990, POST_YEAR + 1                      # next model year is already on sale in autumn
ODO_MAX = 500_000
DUPKEY = ["price", "year", "manufacturer", "model", "odometer", "state", "paint_color", "transmission", "fuel"]
LADDER = "01234567890123456789"


def load_raw(path=RAW):
    df = pd.read_parquet(path)
    for c in ("posting_date",):
        df[c] = pd.to_datetime(df[c])
    # the real file stores some numbers as text, so turn them into numbers (bad text becomes missing)
    for c in ("price", "year", "odometer", "lat", "long"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")  # plain float64, so medians and plots never meet pandas NA
    return df


def price_reason(p):
    """Why a price cannot be a real asking price for a car. 'ok' means it passes."""
    p = pd.Series(p)
    s = p.fillna(-1).astype("int64").astype(str)
    out = pd.Series("ok", index=p.index)
    out[p > PRICE_MAX] = "above 150,000 (not a real car price)"
    out[(s.str.len() >= 6) & s.map(lambda x: len(set(x)) == 1)] = "repeated digit (111111, 9999999)"
    out[s.map(lambda x: len(x) >= 6 and x in LADDER)] = "ladder digits (123456789)"
    out[(p > 0) & (p < PRICE_MIN)] = "1 to 499 (placeholder or fee)"
    out[p == 0] = "zero"
    out[p.isna()] = "missing"
    return out


def odo_reason(o, year):
    r = pd.Series("ok", index=o.index)
    r[o > ODO_MAX] = "above 500,000 miles"
    r[o.fillna(-1).astype("int64").astype(str).isin(["123456", "1234567", "12345678", "1234", "12345"])] = "ladder digits"
    r[(o == 0) & ((POST_YEAR - year) > 3)] = "0 miles on a car older than 3 years"
    return r


def audit(df):
    """Counts of every kind of junk, as {label: count}. Overlaps are possible."""
    out = {f"price: {k}": int(v) for k, v in price_reason(df.price).value_counts().items() if k != "ok"}
    out.update({f"odometer: {k}": int(v) for k, v in odo_reason(df.odometer, df.year).value_counts().items() if k != "ok"})
    out["year: missing"] = int(df.year.isna().sum())
    out["year: before 1990"] = int((df.year < YEAR_MIN).sum())
    out[f"year: after {YEAR_MAX}"] = int((df.year > YEAR_MAX).sum())
    out["same car listed again (same price, year, make, model, odometer, state, colour, gearbox, fuel)"] = int(df.duplicated(DUPKEY).sum())
    out["no posting date"] = int(df.posting_date.isna().sum())
    return out


def clean(df):
    """Returns (clean table, log). log = [(rule, rows removed)] in order applied. Row labels of the clean table are
    the labels in df, so the removed rows are df.loc[~df.index.isin(clean.index)]."""
    log, out = [], df.copy()

    def drop(name, mask):
        log.append((name, int(mask.sum())))
        return out[~mask.values] if hasattr(mask, "values") else out[~mask]

    out = drop("price is zero, 1 to 499, ladder or repeated digits, or above 150,000", price_reason(out.price) != "ok")
    out = drop(f"year missing, before 1990 or after {YEAR_MAX}", ~out.year.between(YEAR_MIN, YEAR_MAX))
    out = drop("odometer above 500,000, ladder digits, or 0 on an old car", odo_reason(out.odometer, out.year) != "ok")
    out = drop("no posting date", out.posting_date.isna())
    out = drop("same car posted again", out.duplicated(DUPKEY))
    out = out.copy()
    bad_geo = ~(out.lat.between(24, 50) & out.long.between(-125, -66))
    log.append(("coordinates outside the US (set to empty, row kept)", int(bad_geo.sum())))
    out.loc[bad_geo, ["lat", "long"]] = np.nan
    vin = out.VIN.where(out.VIN.str.len() == 17)
    out["grp"] = vin.fillna(out.manufacturer.astype(str) + "|" + out.model.astype(str) + "|" + out.year.astype(int).astype(str) + "|" + (out.odometer.fillna(-1) // 5000).astype(int).astype(str))
    out["y"] = np.log(out.price)
    return out, log
