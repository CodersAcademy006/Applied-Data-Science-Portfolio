"""Tiny made-up stand-in for the real flights.csv. ONLY for smoke runs on a small machine: same columns, same quirks
(HHMM clocks, empty cells for cancelled flights, delay-cause columns only when 15+ late, numeric airport codes from October),
but the numbers are invented. Metrics computed on it mean nothing; it only checks that the code runs."""
import numpy as np
import pandas as pd

# iata: (hours from UTC, x miles, y miles)
AIRPORTS = {"ATL": (-5, 0, 0), "ORD": (-6, -600, 400), "DFW": (-6, -800, -200), "LAX": (-8, -1900, -100), "DEN": (-7, -1200, 300),
            "JFK": (-5, 750, 400), "BOS": (-5, 900, 500), "SEA": (-8, -2100, 900), "MIA": (-5, 100, -600), "MSP": (-6, -700, 650),
            "PHX": (-7, -1600, -200), "SFO": (-8, -2000, 300), "LGA": (-5, 740, 410), "IAH": (-6, -700, -400), "DTW": (-5, -250, 450),
            "CLT": (-5, 200, 50), "LAS": (-8, -1700, 100), "SLC": (-7, -1400, 400), "BWI": (-5, 600, 350), "PHL": (-5, 700, 400),
            "MCO": (-5, 100, -400), "EWR": (-5, 730, 420), "PDX": (-8, -2100, 800), "STL": (-6, -450, 250), "SAN": (-8, -1900, -150)}
NE = {"BOS", "JFK", "LGA", "EWR", "PHL", "BWI", "DTW"}
STORM_DAYS = {25, 26, 45, 46, 47, 51}          # day of year (0-based): late Jan, mid Feb storms
AIRLINES = ["DL", "UA", "AA", "WN", "B6", "AS"]
CUM = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30])


def tables():
    ap = pd.DataFrame([(k, f"{k} Airport", k, "XX", "USA", 30 + y / 100, -90 + x / 60) for k, (tz, x, y) in AIRPORTS.items()],
                      columns=["IATA_CODE", "AIRPORT", "CITY", "STATE", "COUNTRY", "LATITUDE", "LONGITUDE"])
    al = pd.DataFrame({"IATA_CODE": AIRLINES, "AIRLINE": [f"{a} Airlines" for a in AIRLINES]})
    return al, ap


def hhmm(m):
    m = np.mod(np.nan_to_num(np.asarray(m, dtype=float)), 1440).astype(int)
    return (m // 60) * 100 + m % 60


def make_raw(n_tails=40, seed=0):
    rng = np.random.default_rng(seed)
    names = list(AIRPORTS); hubs = ["ATL", "ORD", "DFW"]
    ids = {a: 10000 + 37 * i for i, a in enumerate(names)}
    doy = np.arange(365); month = np.searchsorted(CUM, doy, side="right"); day = doy - CUM[month - 1] + 1
    air_eff = dict(zip(AIRLINES, [0, 4, 3, 2, 6, -2]))
    frames = []
    for t in range(n_tails):
        al = AIRLINES[t % 6]; tail = f"N{t:03d}{al}"
        cur = rng.choice(hubs) if t % 3 else rng.choice(names)
        utc = int(rng.integers(5 * 60, 8 * 60)) - AIRPORTS[cur][0] * 60
        prev_arr = np.zeros(365); prev_slack = 90; fn0 = 100 * (t + 1)
        for k in range(int(rng.integers(3, 7))):
            dest = rng.choice([a for a in names if a != cur])
            (tz0, x0, y0), (tz1, x1, y1) = AIRPORTS[cur], AIRPORTS[dest]
            dist = int(max(150, np.hypot(x1 - x0, y1 - y0)))
            block = int(35 + dist / 8); loc_dep = utc + tz0 * 60
            if loc_dep > 22 * 60: break
            carry = np.clip(prev_arr - (prev_slack - 45) * 0.3, 0, None) * 0.7 if k else np.zeros(365)
            storm = np.isin(doy, list(STORM_DAYS)) & ((cur in NE) or (dest in NE))
            dep_delay = (air_eff[al] + (loc_dep / 60 - 6) * 0.9 + rng.exponential(8, 365) - 6 + carry
                         + np.where(rng.random(365) < .06, rng.exponential(60, 365), 0) + np.where(storm, 70, 0))
            arr_delay = dep_delay - dist / 400 + rng.normal(-2, 9, 365)
            canc = (rng.random(365) < 0.004) | (storm & (rng.random(365) < 0.5))
            reason = np.where(storm, "B", rng.choice(["A", "B", "C"], 365, p=[.5, .3, .2]))
            div = (~canc) & (rng.random(365) < 0.002)
            ar = np.where(canc | div, np.nan, arr_delay); dp = np.where(canc, np.nan, dep_delay)
            sched_arr = loc_dep + block + (tz1 - tz0) * 60
            late = np.where(np.isnan(ar), False, ar >= 15)
            cause = lambda p: np.where(late & (rng.random(365) < p), rng.exponential(20, 365).round(), np.nan)
            f = pd.DataFrame({"YEAR": 2015, "MONTH": month, "DAY": day, "DAY_OF_WEEK": (doy + 3) % 7 + 1, "AIRLINE": al,
                              "FLIGHT_NUMBER": fn0 + k, "TAIL_NUMBER": tail, "ORIGIN_AIRPORT": cur, "DESTINATION_AIRPORT": dest,
                              "SCHEDULED_DEPARTURE": hhmm(loc_dep), "DEPARTURE_TIME": np.where(canc, np.nan, hhmm(loc_dep + np.nan_to_num(dp))),
                              "DEPARTURE_DELAY": dp.round(), "TAXI_OUT": np.where(canc, np.nan, 10 + rng.exponential(8, 365).round()),
                              "SCHEDULED_TIME": block, "ELAPSED_TIME": np.where(canc | div, np.nan, block + (ar - dp).round()),
                              "AIR_TIME": np.where(canc | div, np.nan, block - 25), "DISTANCE": dist,
                              "SCHEDULED_ARRIVAL": hhmm(sched_arr), "ARRIVAL_TIME": np.where(canc | div, np.nan, hhmm(sched_arr + np.nan_to_num(ar))),
                              "ARRIVAL_DELAY": ar.round(), "DIVERTED": div.astype(int), "CANCELLED": canc.astype(int),
                              "CANCELLATION_REASON": np.where(canc, reason, None),
                              "AIR_SYSTEM_DELAY": cause(.4), "SECURITY_DELAY": np.where(late, 0, np.nan),
                              "AIRLINE_DELAY": cause(.4), "LATE_AIRCRAFT_DELAY": cause(.5), "WEATHER_DELAY": cause(.15)})
            f["WHEELS_OFF"] = np.where(f.DEPARTURE_TIME.isna(), np.nan, hhmm(f.DEPARTURE_TIME.fillna(0) // 100 * 60 + f.DEPARTURE_TIME.fillna(0) % 100 + f.TAXI_OUT.fillna(0)))
            f["WHEELS_ON"] = np.where(f.ARRIVAL_TIME.isna(), np.nan, f.ARRIVAL_TIME); f["TAXI_IN"] = np.where(f.ARRIVAL_TIME.isna(), np.nan, 6.0)
            frames.append(f)
            prev_arr, prev_slack = np.nan_to_num(ar), int(rng.integers(45, 100))
            utc += block + prev_slack; cur = dest
    df = pd.concat(frames, ignore_index=True)
    # numeric airport codes from October on, for about a third of the rows (the real file does something like this)
    for col in ("ORIGIN_AIRPORT", "DESTINATION_AIRPORT"):
        m = (df.MONTH >= 10) & (rng.random(len(df)) < 0.35)
        df.loc[m, col] = df.loc[m, col].map(ids).astype(str)
    return df
