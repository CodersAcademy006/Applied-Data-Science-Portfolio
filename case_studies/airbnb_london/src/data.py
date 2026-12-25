"""Load, type, audit and clean the Inside Airbnb London tables. Every cleaning rule is logged with a row count."""
import json, os, re
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SMOKE = os.environ.get("AIRBNB_SAMPLE") == "1"          # small real-data sample (first rows of each file), for code checks only
DATA = ROOT / "data" / ("sample" if SMOKE else "")
CENTRE = (51.5074, -0.1278)                              # Charing Cross, used as "the centre of London"
SMOKE_ROWS = 10_000
LONDON_BOX = dict(lat=(51.28, 51.70), lon=(-0.52, 0.34))  # Greater London, with a little slack


def need(name):
    p = DATA / name
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: run get_data.py {'--sample' if SMOKE else ''} first")
    return p


def load_table(name):
    t = pd.read_parquet(need(f"{name}.parquet"))
    return t.head(SMOKE_ROWS) if SMOKE and name == "listings" else t     # memory guard: smoke never uses more than 10,000 listings


def load_geo():
    return json.loads(need("neighbourhoods.geojson").read_text())


def load_meta():
    p = DATA / "meta.json"
    return json.loads(p.read_text()) if p.exists() else {}


def haversine_km(lat, lon, lat0=CENTRE[0], lon0=CENTRE[1]):
    lat, lon = np.radians(lat), np.radians(lon)
    a = np.sin((lat - np.radians(lat0)) / 2) ** 2 + np.cos(lat) * np.cos(np.radians(lat0)) * np.sin((lon - np.radians(lon0)) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def parse_price(s):
    """'$1,234.50' -> 1234.5. The sign is a dollar sign even though the prices are pounds (the quote data says GBP)."""
    return pd.to_numeric(s.astype("string").str.replace(r"[^0-9.\-]", "", regex=True), errors="coerce")


def parse_bath(s):
    """'1.5 shared baths' -> (1.5, shared, private). 'Half-bath' -> 0.5."""
    t = s.astype("string").str.lower()
    n = pd.to_numeric(t.str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    n = n.where(~t.str.contains("half", na=False), 0.5)
    return n, t.str.contains("shared", na=False).astype(int), t.str.contains("private", na=False).astype(int)


def type_listings(raw):
    """Raw strings -> typed columns. Nothing is dropped here; cleaning rules come next."""
    d = raw.copy()
    d["price"] = parse_price(d["price"])
    d["bathrooms_n"], d["bath_shared"], d["bath_private"] = parse_bath(d["bathrooms_text"])
    for c in ("host_is_superhost", "host_identity_verified", "host_has_profile_pic", "has_availability", "instant_bookable"):
        if c in d:
            d[c] = d[c].map({"t": 1.0, "f": 0.0})
    for c in ("first_review", "last_review", "host_since", "last_scraped"):
        if c in d:
            d[c] = pd.to_datetime(d[c], errors="coerce")
    d["host_id"] = d["host_id"].astype("Int64")
    for c in d.columns:                      # plain float64 everywhere (nullable dtypes trip up plotting and sklearn)
        if str(d[c].dtype) in ("Float64", "Int64") and c != "host_id":
            d[c] = d[c].astype("float64")
    return d


def audit(d):
    """Counts of every data-quality issue we look for (on typed listings)."""
    box = LONDON_BOX
    return {
        "rows": len(d),
        "duplicate listing ids": int(d["id"].duplicated().sum()),
        "price empty": int(d["price"].isna().sum()),
        "price at or below 10": int((d["price"] <= 10).sum()),
        "price above 2,000 a night": int((d["price"] > 2000).sum()),
        "price above 10,000 a night": int((d["price"] > 10000).sum()),
        "accommodates 0 or above 16": int(((d["accommodates"] < 1) | (d["accommodates"] > 16)).sum()),
        "bedrooms above 10": int((d["bedrooms"] > 10).sum()),
        "outside the Greater London box": int((~d["latitude"].between(*box["lat"]) | ~d["longitude"].between(*box["lon"])).sum()),
        "no borough name": int(d["neighbourhood_cleansed"].isna().sum()),
        "availability_365 above 365": int((d["availability_365"] > 365).sum()),
        "review score of exactly 0": int((d["review_scores_rating"] == 0).sum()),
        "first review after last review": int((d["first_review"] > d["last_review"]).sum()),
        "has reviews but no review score": int(((d["number_of_reviews"] > 0) & d["review_scores_rating"].isna()).sum()),
        "minimum nights above maximum nights": int((d["minimum_nights"] > d["maximum_nights"]).sum()),
        "bedrooms empty": int(d["bedrooms"].isna().sum()),
        "columns that are 100% empty": int((d.isna().mean() == 1).sum()),
    }


def clean(d):
    """Returns (listings, log). log = list of (rule, rows removed). Price stays NaN where the site shows no price:
    those rows are kept for the occupancy and map work and left out of the price model later."""
    log, out = [], d.copy()
    box = LONDON_BOX

    def drop(name, mask):
        log.append((name, int(mask.sum()))); return out[~mask]

    out = drop("duplicate listing ids", out["id"].duplicated())
    out = drop("no borough name or no coordinates", out["neighbourhood_cleansed"].isna() | out["latitude"].isna() | out["longitude"].isna())
    out = drop("coordinates outside the Greater London box", ~out["latitude"].between(*box["lat"]) | ~out["longitude"].between(*box["lon"]))
    out = drop("accommodates 0 or above 16 (an unusual home)", (out["accommodates"] < 1) | (out["accommodates"] > 16))
    out = drop("price at or below 10, or above 5,000 a night (typing slips, test prices)", out["price"].notna() & ((out["price"] <= 10) | (out["price"] > 5000)))
    out = drop("availability_365 above 365 (impossible)", out["availability_365"] > 365)
    out = out.copy()
    out.loc[out["review_scores_rating"] == 0, [c for c in out if c.startswith("review_scores_")]] = np.nan   # a 0 on a 0-5 scale means 'no score'
    log.append(("review score of exactly 0 turned into empty (no row removed)", 0))
    out["dist_centre_km"] = haversine_km(out["latitude"].to_numpy(), out["longitude"].to_numpy())
    out["log_price"] = np.log(out["price"].astype(float))
    return out.reset_index(drop=True), log


def borough_polygons(geo):
    """{borough name: list of rings (each an array of lon, lat)} from the geojson, with no geopandas."""
    out = {}
    for f in geo["features"]:
        g, name = f["geometry"], f["properties"].get("neighbourhood")
        polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]]
        out[name] = [np.asarray(p[0]) for p in polys]
    return out
