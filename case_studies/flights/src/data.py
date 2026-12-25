"""Read the 2015 flights file, repair junk airport codes, put every flight on a clock, and build the things that
are known TWO HOURS BEFORE a flight leaves: the aircraft's previous leg and the state of the departure airport.
Everything here that looks at other flights only uses flights whose events had already happened before that moment."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("FLIGHTS_SAMPLE") == "1"          # tiny made-up frame, code check only
_p = "smoke_" if SMOKE else ""
SAMPLE, POP, JUNK = DATA / f"{_p}flights_sample.parquet", DATA / f"{_p}population.json", DATA / f"{_p}junk_codes.parquet"
MODELS = DATA / ("smoke_models" if SMOKE else "models")        # cached fitted models (not committed)
AIRPORTS_F, AIRLINES_F = DATA / f"{_p}airports.parquet", DATA / f"{_p}airlines.parquet"
HUBS = ["ATL", "ORD", "DFW"]                              # every departure from these is kept in the sample
RATE = float(os.environ.get("FLIGHTS_RATE", "0.05"))      # share of all other departures kept
LEAD = 120                                                # minutes before scheduled departure: the moment of prediction
TRAIN_MONTHS, TUNE_MONTHS, EXAM_MONTHS = list(range(1, 10)), [10], [11, 12]
DAYS = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])      # days before each month in 2015

INT_COLS = {"YEAR": "int16", "MONTH": "int8", "DAY": "int8", "DAY_OF_WEEK": "int8", "FLIGHT_NUMBER": "int32",
            "SCHEDULED_DEPARTURE": "int16", "SCHEDULED_ARRIVAL": "int16", "DISTANCE": "int16", "DIVERTED": "int8", "CANCELLED": "int8"}
CAT_COLS = ["AIRLINE", "TAIL_NUMBER", "ORIGIN_AIRPORT", "DESTINATION_AIRPORT", "CANCELLATION_REASON"]
FLOAT_COLS = ["DEPARTURE_TIME", "DEPARTURE_DELAY", "TAXI_OUT", "WHEELS_OFF", "SCHEDULED_TIME", "ELAPSED_TIME", "AIR_TIME", "WHEELS_ON",
              "TAXI_IN", "ARRIVAL_TIME", "ARRIVAL_DELAY", "AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY", "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]
RAW_COLS = list(INT_COLS) + CAT_COLS + FLOAT_COLS


def read_raw(path, nrows=None):
    """flights.csv with compact types (5.8M rows, about 1.5 GB in memory). Airport columns hold letters and numbers, so they are text."""
    dt = {**INT_COLS, **{c: "category" for c in CAT_COLS}, **{c: "float32" for c in FLOAT_COLS}}
    df = pd.read_csv(path, usecols=RAW_COLS, dtype=dt, nrows=nrows)
    return df[RAW_COLS]


def standardise(df):
    """Make an in-memory raw frame (for example the made-up one) look like read_raw's output."""
    out = df[RAW_COLS].copy()
    for c, t in INT_COLS.items(): out[c] = out[c].astype(t)
    for c in CAT_COLS: out[c] = out[c].astype(object).where(out[c].notna(), None).astype("category")
    for c in FLOAT_COLS: out[c] = out[c].astype("float32")
    return out


def _num_mask(s):
    cats = pd.Index(s.cat.categories.astype(str)); isn = np.asarray(cats.str.fullmatch(r"\d+"), dtype=bool)
    codes = s.cat.codes.to_numpy()
    return (codes >= 0) & isn[np.clip(codes, 0, None)]


def recover_codes(df, min_votes=5, min_share=0.9):
    """From a point in the year some airports show up as 5-digit numbers (government airport IDs) where IATA letter codes belong.
    The same scheduled flight (airline, flight number, scheduled minute, distance) flew earlier in the year with letters, so we
    let those earlier rows vote for what each number means. Returns (frame with codes repaired, table of what each number became)."""
    keys = ["AIRLINE", "FLIGHT_NUMBER", "SCHEDULED_DEPARTURE", "DISTANCE"]
    n_before = int(_num_mask(df["ORIGIN_AIRPORT"]).sum() + _num_mask(df["DESTINATION_AIRPORT"]).sum())
    votes = []
    for col in ("ORIGIN_AIRPORT", "DESTINATION_AIRPORT"):
        num = _num_mask(df[col])
        if not num.any():
            continue
        ref = df.loc[~num, keys + [col]].astype({"AIRLINE": str, col: str}).drop_duplicates()
        ref = ref[~ref.duplicated(keys, keep=False)]                   # keep only keys that point to one airport
        mine = df.loc[num, keys + [col]].astype({"AIRLINE": str, col: str})
        m = mine.merge(ref, on=keys, suffixes=("_id", "_iata"))
        votes.append(m.groupby([f"{col}_id", f"{col}_iata"]).size())
    cols = ["id", "iata", "votes", "total", "share", "accepted"]
    if not votes:
        empty = pd.DataFrame(columns=cols); empty.attrs["numeric_cells_before"] = n_before
        return df, empty
    v = pd.concat([x.rename_axis(["id", "iata"]) for x in votes]).groupby(level=[0, 1]).sum().rename("votes").reset_index()
    v["total"] = v.groupby("id").votes.transform("sum"); v["share"] = v.votes / v.total
    top = v.sort_values("votes", ascending=False).drop_duplicates("id").copy()
    top["accepted"] = (top.total >= min_votes) & (top.share >= min_share)
    mapping = dict(zip(top.id[top.accepted], top.iata[top.accepted]))
    new_cats = sorted(set(mapping.get(str(c), str(c)) for c in df.ORIGIN_AIRPORT.cat.categories)
                      | set(mapping.get(str(c), str(c)) for c in df.DESTINATION_AIRPORT.cat.categories))
    out = df.copy()
    for col in ("ORIGIN_AIRPORT", "DESTINATION_AIRPORT"):
        s = out[col]; oc = [mapping.get(str(c), str(c)) for c in s.cat.categories]
        remap = pd.Index(new_cats).get_indexer(oc); codes = s.cat.codes.to_numpy()
        out[col] = pd.Categorical.from_codes(np.where(codes >= 0, remap[np.clip(codes, 0, None)], -1), categories=new_cats)
    top = top[cols].reset_index(drop=True); top.attrs["numeric_cells_before"] = n_before
    return out, top


def add_clock(df):
    """Minutes since 2015-01-01 00:00 on the clock of the airport in question. HHMM numbers (0930) are NOT minutes: convert first."""
    doy = DAYS[df.MONTH.to_numpy().astype(int) - 1] + df.DAY.to_numpy().astype(int) - 1
    hm = lambda x: (x // 100) * 60 + x % 100
    dep_clock, arr_clock = hm(df.SCHEDULED_DEPARTURE.to_numpy().astype(int)), hm(df.SCHEDULED_ARRIVAL.to_numpy().astype(int))
    st = df.SCHEDULED_TIME.to_numpy().astype("float64")
    d = (arr_clock - dep_clock - st + 720) % 1440 - 720                 # time zone gap between the two airports (clock difference minus block time)
    tzd = np.where(np.isfinite(d), np.round(d / 60) * 60, 0.0); tzd = np.where(np.abs(tzd) > 360, 0.0, tzd)
    df["doy"] = doy.astype("int16")
    df["dow"] = ((doy + 3) % 7).astype("int8")                          # Monday = 0 (1 Jan 2015 was a Thursday)
    df["t_sd"] = (doy * 1440 + dep_clock).astype("int32")               # scheduled departure, departure-airport clock
    df["t_sa"] = (df.t_sd + np.nan_to_num(st) + tzd).astype("float64")  # scheduled arrival, arrival-airport clock
    df["t_ad"] = df.t_sd + df.DEPARTURE_DELAY.astype("float64")         # actual departure
    df["t_aa"] = df.t_sa + df.ARRIVAL_DELAY.astype("float64")           # actual arrival
    return df


def add_cascade(df):
    """For every flight find the SAME aircraft's previous leg and keep only what was known at (scheduled departure - LEAD)."""
    n = len(df)
    tail = df.TAIL_NUMBER.cat.codes.to_numpy().astype("int64")
    order = np.lexsort((df.t_sd.to_numpy(), tail))
    same = (tail[order][1:] == tail[order][:-1]) & (tail[order][1:] >= 0)
    prev = np.full(n, -1, dtype="int64"); prev[order[1:][same]] = order[:-1][same]
    has = prev >= 0; p = np.where(has, prev, 0)
    o, d = df.ORIGIN_AIRPORT.cat.codes.to_numpy(), df.DESTINATION_AIRPORT.cat.codes.to_numpy()
    slack = (df.t_sd.to_numpy() - df.t_sa.to_numpy()[p]).astype("float64")
    ok_prev = (df.CANCELLED.to_numpy()[p] == 0) & (df.DIVERTED.to_numpy()[p] == 0)
    valid = has & (d[p] == o) & (slack >= 0) & (slack <= 720) & ok_prev          # same airport, sensible gap, no cancellation or diversion
    t0 = df.t_sd.to_numpy() - LEAD
    landed = valid & (df.t_aa.to_numpy()[p] <= t0)
    departed = valid & (df.t_ad.to_numpy()[p] <= t0)
    df["slack"] = np.where(valid, slack, np.nan).astype("float32")                    # scheduled minutes on the ground between the two legs
    df["prev_arr_delay"] = np.where(landed, df.ARRIVAL_DELAY.to_numpy()[p], np.nan).astype("float32")   # only if the plane had landed by t0
    df["prev_dep_delay"] = np.where(departed, df.DEPARTURE_DELAY.to_numpy()[p], np.nan).astype("float32")
    df["prev_airborne"] = (departed & ~landed).astype("int8")
    day = pd.Series(tail[order] * 1000 + df.doy.to_numpy()[order])
    pos = day.groupby(day).cumcount().to_numpy()
    cp = np.full(n, np.nan, dtype="float32"); cp[order] = pos; cp[tail < 0] = np.nan
    df["chain_pos"] = cp                                                    # 0 = first flight of the aircraft's day (known from the schedule)
    return df


def _state(group, hb_ev, x_ev, ev_mask, hour0):
    """Sum and count of x for events of `group` in the two full hour-bins before the prediction hour (bins that end before t0 only)."""
    H = 9000
    g = group.astype("int64")
    ev = pd.DataFrame({"k": g[ev_mask] * H + hb_ev[ev_mask], "x": x_ev[ev_mask]}).groupby("k").x.agg(["sum", "count"])
    s = np.zeros(len(g)); c = np.zeros(len(g))
    for back in (1, 2):
        r = ev.reindex(g * H + (hour0 - back)).fillna(0)
        s += r["sum"].to_numpy(); c += r["count"].to_numpy()
    return s, c


def add_airport_state(df):
    """Average departure delay at the same airport (and for the same airline) in the two full hours before the prediction moment."""
    o = df.ORIGIN_AIRPORT.cat.codes.to_numpy().astype("int64"); a = df.AIRLINE.cat.codes.to_numpy().astype("int64")
    t0 = df.t_sd.to_numpy() - LEAD; hour0 = np.floor(t0 / 60).astype("int64") + 24      # +24 keeps keys positive
    dd = df.DEPARTURE_DELAY.to_numpy().astype("float64"); ev = np.isfinite(dd)
    hb = np.floor(np.nan_to_num(df.t_ad.to_numpy()) / 60).astype("int64") + 24
    mean = lambda s, c: np.where(c > 0, s / np.maximum(c, 1), np.nan).astype("float32")
    s, c = _state(o, hb, dd, ev, hour0)
    df["origin_delay_2h"] = mean(s, c); df["origin_n_2h"] = c.astype("float32")
    s2, c2 = _state(o, hb, (dd >= 15).astype(float), ev, hour0)
    df["origin_late_share_2h"] = mean(s2, c2)
    s3, c3 = _state(o * 64 + a, hb, dd, ev, hour0); df["oa_delay_2h"] = mean(s3, c3)
    s4, c4 = _state(a, hb, dd, ev, hour0); df["airline_delay_2h"] = mean(s4, c4)
    # cancellations: bins by SCHEDULED hour (a cancelled flight has no actual time). Assumption stated in the notebook:
    # a flight scheduled before the prediction hour has had its cancellation announced by then.
    shb = np.floor(df.t_sd.to_numpy() / 60).astype("int64") + 24; canc = df.CANCELLED.to_numpy().astype(float)
    sc, nc = _state(o, shb, canc, np.ones(len(df), bool), hour0)
    df["origin_cancel_2h"] = mean(sc, nc)
    no = int(o.max()) + 1; Hh = 24 * 368
    flat = o * Hh + np.clip(shb, 0, Hh - 1)
    gn = np.bincount(flat, minlength=no * Hh).reshape(no, Hh // 24, 24).astype("float32")
    gc = np.bincount(flat, weights=canc, minlength=no * Hh).reshape(no, Hh // 24, 24).astype("float32")
    gn, gc = np.cumsum(gn, axis=2), np.cumsum(gc, axis=2)                   # running total inside each calendar day
    q = np.clip(hour0 - 1, 0, Hh - 1); same_day = (q // 24) == (np.clip(hour0, 0, Hh - 1) // 24)   # before 01:00 nothing earlier today
    cn, cc = gn[o, q // 24, q % 24], gc[o, q // 24, q % 24]
    df["origin_cancel_today"] = np.where(same_day & (cn > 0), cc / np.maximum(cn, 1), np.nan).astype("float32")
    return df


def to_sample(df, rate=RATE, seed=42):
    """All departures from the hubs (weight 1) plus a random share `rate` of the rest (weight 1/rate)."""
    hub = df.ORIGIN_AIRPORT.astype(str).isin(HUBS).to_numpy()
    keep = hub | (np.random.default_rng(seed).random(len(df)) < rate)
    out = df[keep].copy(); out["w"] = np.where(hub[keep], 1.0, 1.0 / rate).astype("float32")
    return out.reset_index(drop=True)


def population_facts(df):
    """What the full file says, so the sample's weights can be checked against it."""
    valid = (df.CANCELLED == 0) & (df.DIVERTED == 0) & df.ARRIVAL_DELAY.notna()
    y = (df.ARRIVAL_DELAY >= 15)
    return {"rows": int(len(df)), "rows_by_month": df.groupby("MONTH", observed=True).size().astype(int).to_dict(),
            "cancelled_by_month": df.groupby("MONTH", observed=True).CANCELLED.sum().astype(int).to_dict(),
            "rows_by_origin": df.ORIGIN_AIRPORT.astype(str).value_counts().head(60).astype(int).to_dict(),
            "delay15_rate_by_month": y[valid].groupby(df.MONTH[valid]).mean().round(5).to_dict(),
            "delay15_rate": float(y[valid].mean()), "mean_arr_delay": float(df.ARRIVAL_DELAY[valid].mean()),
            "cancel_rate": float(df.CANCELLED.mean()), "tails": int(df.TAIL_NUMBER.nunique())}
