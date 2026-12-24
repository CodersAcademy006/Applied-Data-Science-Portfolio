"""Features for the taxi models. Two honesty levels: what is known when the ride is requested ("at booking": time and zones)
and what is only known after the ride (meter distance and minutes)."""
import numpy as np
import pandas as pd
from zones import BOROUGHS, AIRPORTS

AIR_IDS = list(AIRPORTS)
ZONE_CATS = list(range(1, 264))
BOOK_TIME = ["hour", "dow", "is_weekend", "rush", "pax"]
BOOK_ZONE = ["pu", "do", "pu_b", "do_b"]
BOOK_GEO = ["dist_c", "dx", "dy", "same_zone", "same_borough", "air_pu", "air_do", "pu_cx", "pu_cy", "do_cx", "do_cy"]
AFTER = ["trip_distance"]
BOOK = BOOK_TIME + BOOK_ZONE + BOOK_GEO
TIP_FEATS = ["fare_amount", "trip_distance", "dur_min", "tolls_amount", "extra"] + BOOK
CATS = ["pu", "do", "pu_b", "do_b"]


def regime(df):
    """Fare regime: flat-fare airport trips follow their own rules, so they are split from metered city trips."""
    r = pd.Series("metered city trip", index=df.index)
    r[(df.ratecodeid == 1) & (df.pulocationid.isin([132, 138]) | df.dolocationid.isin([132, 138]))] = "metered airport trip (JFK or LGA)"
    r[df.ratecodeid.isin([4, 5, 6])] = "negotiated or out of town"
    r[df.ratecodeid == 3] = "Newark flat"
    r[df.ratecodeid == 2] = "JFK flat fare"
    return r


def add_features(df, zt):
    z = zt.set_index("id")
    d = df.copy()
    t = d.tpep_pickup_datetime
    d["hour"] = t.dt.hour; d["dow"] = t.dt.day_of_week; d["is_weekend"] = (d.dow >= 5).astype(int)
    d["rush"] = ((d.dow < 5) & (d.hour.between(7, 9) | d.hour.between(16, 19))).astype(int)
    d["pax"] = d.passenger_count.fillna(1).clip(1, 6)
    d["pu"], d["do"] = d.pulocationid.astype(int), d.dolocationid.astype(int)
    bi = {b: i for i, b in enumerate(BOROUGHS)}
    d["pu_borough"] = d.pu.map(z.borough); d["do_borough"] = d.do.map(z.borough)
    d["pu_b"] = d.pu_borough.map(bi).fillna(-1).astype(int); d["do_b"] = d.do_borough.map(bi).fillna(-1).astype(int)
    for p, c in (("pu", "pu"), ("do", "do")):
        d[f"{p}_cx"] = d[c].map(z.cx); d[f"{p}_cy"] = d[c].map(z.cy)
    d["dx"] = d.do_cx - d.pu_cx; d["dy"] = d.do_cy - d.pu_cy
    d["dist_c"] = np.hypot(d.dx, d.dy)
    d["same_zone"] = (d.pu == d["do"]).astype(int); d["same_borough"] = (d.pu_b == d.do_b).astype(int)
    d["air_pu"] = d.pu.isin(AIR_IDS).astype(int); d["air_do"] = d["do"].isin(AIR_IDS).astype(int)
    d["regime"] = regime(d)
    d["y_log"] = np.log(d.dur_min)
    d["pu_zone"] = d.pu.map(z.zone); d["do_zone"] = d["do"].map(z.zone)
    d["date"] = t.dt.normalize(); d["one"] = 1
    d["pre_tip"] = d.total_amount - d.tip_amount                      # the bill before the tip: the tip screen takes its percentages from this
    d["tip_share"] = d.tip_amount / d.pre_tip.where(d.pre_tip > 0)
    return d


def as_model_frame(df, feats):
    """Feature columns in model form: zone ids and borough codes become fixed-level categories, so train and exam line up."""
    X = df[feats].copy()
    for c in CATS:
        if c in X:
            X[c] = pd.Categorical(X[c], categories=ZONE_CATS if c in ("pu", "do") else list(range(-1, len(BOROUGHS))))
    return X


def build(exam=False, nrows=None):
    """Clean table + features + split label. The exam rows are returned only when exam=True (notebook 03 asks once)."""
    import data, zones
    zt, _ = zones.load_zones()
    d = add_features(pd.read_parquet(data.CLEAN), zt)
    d["split"] = data.time_split(d).values
    if not exam: d = d[d.split != "exam"].reset_index(drop=True)
    return d, zt
