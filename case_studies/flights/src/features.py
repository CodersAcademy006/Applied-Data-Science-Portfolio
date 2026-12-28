"""Feature groups, the leak table, targets, splits and the simple rule tables used as the baseline to beat."""
import numpy as np
import pandas as pd
from data import TRAIN_MONTHS, TUNE_MONTHS, EXAM_MONTHS, LEAD, HUBS

# Which columns exist when? The prediction moment is LEAD (120) minutes before the scheduled departure.
LEAK_TABLE = pd.DataFrame([
    ("MONTH, DAY, AIRLINE, FLIGHT_NUMBER, TAIL_NUMBER, ORIGIN, DESTINATION, SCHEDULED_*, DISTANCE", "the published schedule", "weeks before", "yes"),
    ("previous leg of the same aircraft: its arrival delay", "known once that plane has landed", "only if it landed before T-2h", "yes, when landed"),
    ("previous leg of the same aircraft: its departure delay", "known once that plane has left", "only if it left before T-2h", "yes, when departed"),
    ("departure delays of other flights at the airport", "known once those flights left", "flights that left before T-2h", "yes, hours before T-2h only"),
    ("DEPARTURE_TIME, DEPARTURE_DELAY", "when this flight pushes back", "T + delay", "NO (this is the answer in disguise)"),
    ("TAXI_OUT, WHEELS_OFF", "after pushback, before take-off", "T + delay + taxi", "NO"),
    ("AIR_TIME, ELAPSED_TIME, WHEELS_ON, TAXI_IN", "during or after the flight", "after take-off", "NO"),
    ("ARRIVAL_TIME, ARRIVAL_DELAY", "when it lands", "after landing", "NO (this is the target)"),
    ("AIR_SYSTEM_DELAY, SECURITY_DELAY, AIRLINE_DELAY, LATE_AIRCRAFT_DELAY, WEATHER_DELAY", "airline report of the cause", "after landing, only filled when 15+ min late", "NO (empty unless the flight was late)"),
    ("CANCELLED, CANCELLATION_REASON, DIVERTED", "outcome of this flight", "at or after scheduled departure", "NO (second target)"),
], columns=["columns", "what they are", "when they exist", "usable at T-2h?"])
LATE_COLS = ["DEPARTURE_DELAY", "TAXI_OUT", "WHEELS_OFF", "AIR_TIME", "ELAPSED_TIME", "WHEELS_ON", "TAXI_IN", "ARRIVAL_TIME",
             "AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY", "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]

SCHEDULE = ["month", "dow", "sched_hour", "distance", "sched_time", "days_to_holiday", "airline", "origin", "dest", "origin_hub"]
AIRPORT = ["origin_delay_2h", "origin_late_share_2h", "origin_n_2h", "oa_delay_2h", "airline_delay_2h", "origin_cancel_2h", "origin_cancel_today"]
CASCADE = ["slack", "prev_arr_delay", "prev_dep_delay", "prev_airborne", "chain_pos"]
FEATS = SCHEDULE + AIRPORT + CASCADE
CATS = ["airline", "origin", "dest"]
GROUPS = {"schedule": SCHEDULE, "airport state": AIRPORT, "aircraft chain": CASCADE}
HOLIDAYS = pd.to_datetime(["2015-01-01", "2015-05-25", "2015-07-04", "2015-09-07", "2015-11-26", "2015-12-25"]).day_of_year.values - 1


def prepare(df):
    """Friendly column names, the schedule-based features and the targets. Does not look at any outcome to build a feature."""
    d = df
    d["origin"], d["dest"], d["airline"] = d.ORIGIN_AIRPORT, d.DESTINATION_AIRPORT, d.AIRLINE
    d["month"] = d.MONTH.astype("int8"); d["distance"] = d.DISTANCE.astype("float32"); d["sched_time"] = d.SCHEDULED_TIME
    d["sched_hour"] = ((d.SCHEDULED_DEPARTURE // 100) + (d.SCHEDULED_DEPARTURE % 100) / 60).astype("float32")
    d["hour"] = (d.SCHEDULED_DEPARTURE // 100).clip(0, 23).astype("int8")
    d["days_to_holiday"] = np.abs(d.doy.to_numpy()[:, None] - HOLIDAYS[None, :]).min(axis=1).astype("float32")
    d["origin_hub"] = d.origin.astype(str).isin(HUBS).astype("int8")
    d["split"] = np.where(d.MONTH.isin(EXAM_MONTHS), "exam", np.where(d.MONTH.isin(TUNE_MONTHS), "tune", "train"))
    d["valid"] = (d.CANCELLED == 0) & (d.DIVERTED == 0) & d.ARRIVAL_DELAY.notna()
    d["y15"] = (d.ARRIVAL_DELAY >= 15).astype("int8")
    d["late_min"] = d.ARRIVAL_DELAY
    d["canc"] = d.CANCELLED.astype("int8")
    d["season"] = d.MONTH.map({12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer"}).fillna("autumn")
    return d


def _by(df, keys):
    """Group labels as plain text, so tables built on one frame can be looked up from another (categorical levels differ otherwise)."""
    arrs = [df[k].astype(str).to_numpy() for k in keys]
    return arrs[0] if len(arrs) == 1 else pd.MultiIndex.from_arrays(arrs)


def rule_fit(train, keys, target="y15", m=30):
    """The rule table: average of the target per group, pulled toward the overall average when the group is small (m = pretend rows)."""
    g0 = train[target].mean()
    t = train[target].groupby(_by(train, keys)).agg(["sum", "count"])
    return (t["sum"] + m * g0) / (t["count"] + m), g0


def rule_apply(df, table, g0, keys):
    return table.reindex(_by(df, keys)).fillna(g0).to_numpy()


def rule_quantiles(train, keys, qs=(0.1, 0.5, 0.9)):
    """Quantile table for minutes late by group; small groups fall back to the overall quantile when applied."""
    allq = train.late_min.quantile(list(qs)).to_numpy()
    g = train.late_min.groupby(_by(train, keys))
    return {q: g.quantile(q) for q in qs}, g.size(), allq


def rule_quantiles_apply(df, tab, keys, min_n=30):
    out, n, allq = tab
    idx = _by(df, keys)
    ok = n.reindex(idx).fillna(0).to_numpy() >= min_n
    return np.column_stack([np.where(ok, out[q].reindex(idx).to_numpy(), allq[i]) for i, q in enumerate(out)])


RULES = {"R0 overall rate": None, "R1 hour": ["hour"], "R2 airline": ["airline"], "R3 departure airport": ["origin"], "R4 airline and hour": ["airline", "hour"]}
def rule_scores(train, test):
    """All simple rules fitted on `train`, scored on `test`. R6 adds a bump when the aircraft's previous leg is known to be 30+ minutes late."""
    out = {}
    out["R0 overall rate"] = np.full(len(test), train.y15.mean())
    for name, keys in RULES.items():
        if keys: t, g0 = rule_fit(train, keys); out[name] = rule_apply(test, t, g0, keys)
    rt = train.assign(route=train.origin.astype(str) + "-" + train.dest.astype(str)); te = test.assign(route=test.origin.astype(str) + "-" + test.dest.astype(str))
    t, g0 = rule_fit(rt, ["route"]); out["R5 route"] = rule_apply(te, t, g0, ["route"])
    bump = ((test.prev_dep_delay >= 30) | (test.prev_arr_delay >= 30)).to_numpy() * 0.35
    out["R6 airline-hour + late previous leg"] = np.clip(out["R4 airline and hour"] + bump, 0, 1)
    return out

def weighted_mean(x, w):
    x, w = np.asarray(x, float), np.asarray(w, float); m = np.isfinite(x)
    return float((x[m] * w[m]).sum() / w[m].sum()) if m.any() else np.nan
