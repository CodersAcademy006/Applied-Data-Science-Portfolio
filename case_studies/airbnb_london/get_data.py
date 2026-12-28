"""Download Inside Airbnb London and turn it into small tables (curl + streaming, nothing raw is committed).

  python get_data.py             full: downloads about 420 MB of .gz files and streams them (about 10-20 min, run on Kaggle)
  python get_data.py --sample    smoke: downloads only the first few MB of each .gz (never the whole file) and keeps
                                 at most 20,000 rows of each table, into data/sample/ (for the Mac)

Tables written (parquet) next to each other in data/ (full) or data/sample/ (smoke):
  listings            one row per listing, raw strings kept (price is still '$267.50'), long text dropped
  calendar_listing    one row per listing: unavailable shares, minimum nights, length of blocked runs
  calendar_month      listing x month: days, unavailable days
  calendar_dow        listing x weekday: days, unavailable days
  reviews_listing     one row per listing: review counts, text length, topic hit counts, word-list counts
  reviews_year        listing x year: review count
  reviews_month       month: review count over the whole city
  reviews_sample      about 1 in 25 reviews with text (first 300 characters) for the text experiments
  neighbourhoods.geojson, meta.json
"""
import io, json, os, subprocess, sys, zlib
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))
from text import TOPICS, POSITIVE, NEGATIVE, ENGLISH_RE  # noqa: E402

DATE = os.environ.get("AIRBNB_DATE", "2026-09-17")
BASE = f"https://data.insideairbnb.com/united-kingdom/england/london/{DATE}"
URLS = {"listings": f"{BASE}/data/listings.csv.gz", "calendar": f"{BASE}/data/calendar.csv.gz",
        "reviews": f"{BASE}/data/reviews.csv.gz", "geo": f"{BASE}/visualisations/neighbourhoods.geojson"}
SAMPLE = "--sample" in sys.argv
OUT = HERE / "data" / ("sample" if SAMPLE else "")
RAW = HERE / "data" / ("raw_sample" if SAMPLE else "raw")
PREFIX_BYTES = {"listings": 9_000_000, "calendar": 5_000_000, "reviews": 8_000_000}   # smoke: only this many compressed bytes
CAP = 20_000                                                                           # smoke: rows kept per table
KEEP = """id name description host_id host_name host_since hosts_time_as_host_years hosts_time_as_host_months host_location host_response_time
host_response_rate host_acceptance_rate host_is_superhost host_listings_count host_total_listings_count host_identity_verified host_has_profile_pic
neighbourhood_cleansed neighbourhood_group_cleansed latitude longitude property_type room_type accommodates bathrooms bathrooms_text bedrooms beds
amenities price minimum_nights maximum_nights minimum_nights_avg_ntm has_availability availability_30 availability_60 availability_90 availability_365
number_of_reviews number_of_reviews_ltm number_of_reviews_l30d first_review last_review estimated_occupancy_l365d estimated_revenue_l365d
review_scores_rating review_scores_accuracy review_scores_cleanliness review_scores_checkin review_scores_communication review_scores_location
review_scores_value license instant_bookable calculated_host_listings_count calculated_host_listings_count_entire_homes
calculated_host_listings_count_private_rooms calculated_host_listings_count_shared_rooms reviews_per_month last_scraped source""".split()
NUMERIC = """id host_id hosts_time_as_host_years hosts_time_as_host_months host_listings_count host_total_listings_count latitude longitude accommodates
bathrooms bedrooms beds minimum_nights maximum_nights minimum_nights_avg_ntm availability_30 availability_60 availability_90 availability_365
number_of_reviews number_of_reviews_ltm number_of_reviews_l30d estimated_occupancy_l365d estimated_revenue_l365d review_scores_rating
review_scores_accuracy review_scores_cleanliness review_scores_checkin review_scores_communication review_scores_location review_scores_value
calculated_host_listings_count calculated_host_listings_count_entire_homes calculated_host_listings_count_private_rooms
calculated_host_listings_count_shared_rooms reviews_per_month""".split()


def fetch(name):
    """curl (python's ssl fails on some Macs). Smoke mode asks for the first bytes only."""
    RAW.mkdir(parents=True, exist_ok=True)
    ext = ".geojson" if name == "geo" else ".csv.gz"
    p = RAW / (name + ext)
    if p.exists() and p.stat().st_size > 0:
        return p
    cmd = ["curl", "-sSL", "--retry", "3", "--max-time", "1800", "-o", str(p)]
    if SAMPLE and name in PREFIX_BYTES:
        cmd += ["-r", f"0-{PREFIX_BYTES[name]}"]
    subprocess.run(cmd + [URLS[name]], check=True)
    print(f"{name}: {p.stat().st_size / 1e6:.1f} MB", flush=True)
    return p


def prefix_text(path):
    """Decompress a truncated .gz (smoke mode). Truncation just ends the stream; the last partial line is dropped later."""
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    t = d.decompress(Path(path).read_bytes()).decode("utf-8", "ignore")
    t = t[: t.rfind("\n") + 1]
    return t + '"\n' if t.count('"') % 2 else t       # close a quote left open by the cut


def read_csv(path, **kw):
    """Full mode: read the .gz directly (c engine). Smoke mode: read the truncated prefix with the forgiving python engine."""
    if SAMPLE:
        return pd.read_csv(io.StringIO(prefix_text(path)), engine="python", on_bad_lines="skip", **kw)
    return pd.read_csv(path, compression="gzip", **kw)


def do_listings(p):
    ch = read_csv(p, dtype=str, usecols=lambda c: c in KEEP)
    missing = [c for c in KEEP if c not in ch.columns]
    print("columns missing in this scrape:", missing)
    ch["description_len"] = ch["description"].fillna("").str.len() if "description" in ch else np.nan
    ch = ch.drop(columns=["description"], errors="ignore")
    for c in NUMERIC:
        if c in ch:
            ch[c] = pd.to_numeric(ch[c], errors="coerce")
    ch = ch.dropna(subset=["id"]).drop_duplicates("id")
    if SAMPLE:
        ch = ch.head(CAP)
    ch["id"] = ch["id"].astype("int64")
    ch.to_parquet(OUT / "listings.parquet")
    print("listings", ch.shape)
    return set(ch["id"])


def _runs(ch):
    """Blocked-night runs per listing inside one chunk of whole listings."""
    u = ch["unavail"].to_numpy(); lid = ch["listing_id"].to_numpy()
    start = np.r_[True, (u[1:] != u[:-1]) | (lid[1:] != lid[:-1])]
    rid = start.cumsum()
    r = pd.DataFrame({"listing_id": lid, "u": u, "rid": rid}).groupby("rid").agg(listing_id=("listing_id", "first"), u=("u", "first"), n=("u", "size"))
    r = r[r["u"]]
    g = r.groupby("listing_id")["n"]
    out = pd.DataFrame({"n_blocks": g.size(), "longest_block": g.max()})
    out["long_block_days"] = r[r["n"] >= 14].groupby("listing_id")["n"].sum()
    return out.fillna(0)


def do_calendar(p):
    total = 0; carry = None; start_date = None
    lst, mon, dow, run = [], [], [], []

    def process(ch):
        nonlocal start_date
        if ch is None or not len(ch):
            return
        ch = ch.sort_values(["listing_id", "date"])
        ch["unavail"] = ch["available"].eq("f")
        d = pd.to_datetime(ch["date"], errors="coerce")
        ch = ch[d.notna()].copy(); d = d[d.notna()]
        if start_date is None:
            start_date = d.min()
        off = (d - start_date).dt.days
        ch["ym"] = (d.dt.year * 100 + d.dt.month).astype("int32")
        ch["dow"] = d.dt.dayofweek.astype("int8")
        ch["u30"] = ch["unavail"] & (off < 30); ch["u90"] = ch["unavail"] & (off < 90)
        ch["d30"] = off < 30; ch["d90"] = off < 90
        lst.append(ch.groupby("listing_id").agg(days=("unavail", "size"), unavail=("unavail", "sum"), days30=("d30", "sum"), u30=("u30", "sum"),
                                                days90=("d90", "sum"), u90=("u90", "sum"), min_nights_first=("minimum_nights", "first"),
                                                min_nights_max=("minimum_nights", "max"), min_nights_changes=("minimum_nights", "nunique")))
        mon.append(ch.groupby(["listing_id", "ym"]).agg(days=("unavail", "size"), unavail=("unavail", "sum")))
        dow.append(ch.groupby(["listing_id", "dow"]).agg(days=("unavail", "size"), unavail=("unavail", "sum")))
        run.append(_runs(ch))

    for chunk in read_csv(p, chunksize=2_000_000, dtype={"listing_id": "float64", "available": str, "date": str}):
        chunk = chunk.dropna(subset=["listing_id", "date", "available"])
        chunk["listing_id"] = chunk["listing_id"].astype("int64")
        chunk["minimum_nights"] = pd.to_numeric(chunk["minimum_nights"], errors="coerce")
        chunk = chunk[["listing_id", "date", "available", "minimum_nights"]]
        if carry is not None:
            chunk = pd.concat([carry, chunk], ignore_index=True)
        last = chunk["listing_id"].iloc[-1]
        carry = chunk[chunk["listing_id"] == last]       # the last listing may continue in the next chunk
        chunk = chunk[chunk["listing_id"] != last]
        total += len(chunk); process(chunk)
        if SAMPLE and total >= CAP * 40:
            break
    process(carry); total += 0 if carry is None else len(carry)
    add = lambda parts, keys: pd.concat(parts).groupby(level=keys).agg("sum")
    L = pd.concat(lst).groupby(level=0).agg({"days": "sum", "unavail": "sum", "days30": "sum", "u30": "sum", "days90": "sum", "u90": "sum",
                                             "min_nights_first": "first", "min_nights_max": "max", "min_nights_changes": "max"})
    R = pd.concat(run).groupby(level=0).agg({"n_blocks": "sum", "longest_block": "max", "long_block_days": "sum"})
    L = L.join(R).fillna({"n_blocks": 0, "longest_block": 0, "long_block_days": 0})
    L["share_unavail"] = L["unavail"] / L["days"]
    L = L.reset_index()
    if SAMPLE:
        L = L.head(CAP)
    L.to_parquet(OUT / "calendar_listing.parquet")
    M = add(mon, [0, 1]).reset_index()
    D = add(dow, [0, 1]).reset_index()
    if SAMPLE:
        keep = set(L["listing_id"]); M = M[M["listing_id"].isin(keep)]; D = D[D["listing_id"].isin(keep)]
    M.to_parquet(OUT / "calendar_month.parquet"); D.to_parquet(OUT / "calendar_dow.parquet")
    print("calendar rows read", total, "listings", len(L), "start", start_date)
    return {"calendar_rows_read": int(total), "calendar_start": str(start_date)[:10]}


def do_reviews(p):
    topic_re = {k: v for k, v in TOPICS.items()}
    parts, years, months, samples = [], [], [], []
    total = 0
    for ch in read_csv(p, chunksize=300_000, dtype={"listing_id": "float64", "id": "float64", "date": str, "comments": str}, usecols=["listing_id", "id", "date", "comments"]):
        ch = ch.dropna(subset=["listing_id", "id", "date"])
        if SAMPLE:
            ch = ch.head(max(0, CAP - total))
            if not len(ch):
                break
        ch["listing_id"] = ch["listing_id"].astype("int64"); ch["id"] = ch["id"].astype("int64")
        total += len(ch)
        txt = ch["comments"].fillna(""); low = txt.str.lower()
        f = pd.DataFrame({"listing_id": ch["listing_id"].to_numpy()})
        f["n"] = 1; f["chars"] = txt.str.len().to_numpy()
        eng = low.str.contains(ENGLISH_RE, regex=True).to_numpy(); f["english"] = eng
        for k, rx in topic_re.items():
            f["t_" + k] = low.str.contains(rx, regex=True).to_numpy()
        auto = f["t_auto_cancel"].to_numpy()
        real = eng & ~auto                              # sentiment only on English, non-automated reviews
        f["n_text"] = real
        f["pos_words"] = np.where(real, low.str.count(POSITIVE).to_numpy(), 0)
        f["neg_words"] = np.where(real, low.str.count(NEGATIVE).to_numpy(), 0)
        f["pos_reviews"] = f["pos_words"] > 0; f["neg_reviews"] = f["neg_words"] > 0
        parts.append(f.groupby("listing_id").sum())
        d = pd.to_datetime(ch["date"], errors="coerce")
        years.append(pd.DataFrame({"listing_id": ch["listing_id"].to_numpy(), "year": d.dt.year.to_numpy(), "auto": auto}).dropna().groupby(["listing_id", "year"]).agg(n=("auto", "size"), n_auto=("auto", "sum")))
        months.append(pd.DataFrame({"ym": (d.dt.year * 100 + d.dt.month).to_numpy()}).dropna().groupby("ym").size().rename("n").to_frame())
        keep = (ch["id"] % 25 == 0).to_numpy()
        s = pd.DataFrame({"review_id": ch["id"].to_numpy(), "listing_id": ch["listing_id"].to_numpy(), "date": ch["date"].to_numpy(),
                          "text": txt.str.slice(0, 300).to_numpy(), "english": eng, "auto_cancel": auto,
                          "pos_words": f["pos_words"].to_numpy(), "neg_words": f["neg_words"].to_numpy()})[keep]
        samples.append(s)
        if total % 600_000 < 300_000:
            print("reviews read", total, flush=True)
    A = pd.concat(parts).groupby(level=0).sum().reset_index()
    A.to_parquet(OUT / "reviews_listing.parquet")
    pd.concat(years).groupby(level=[0, 1]).sum().reset_index().to_parquet(OUT / "reviews_year.parquet")
    pd.concat(months).groupby(level=0).sum().reset_index().to_parquet(OUT / "reviews_month.parquet")
    S = pd.concat(samples); S.to_parquet(OUT / "reviews_sample.parquet")
    print("reviews rows", total, "listings", len(A), "text sample", len(S))
    return {"reviews_rows_read": int(total)}


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {"scrape_date_in_url": DATE, "mode": "sample" if SAMPLE else "full"}
    paths = {k: fetch(k) for k in URLS}
    (OUT / "neighbourhoods.geojson").write_bytes(paths["geo"].read_bytes())
    do_listings(paths["listings"])
    meta |= do_calendar(paths["calendar"])
    meta |= do_reviews(paths["reviews"])
    meta["raw_sizes_mb"] = {k: round(v.stat().st_size / 1e6, 1) for k, v in paths.items()}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))
