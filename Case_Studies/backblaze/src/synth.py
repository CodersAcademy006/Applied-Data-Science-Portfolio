"""Tiny synthetic stand-in for the Backblaze daily csv files (same column names), for Mac smoke runs and tests.
Not real data: it only exercises every code path (censoring, delayed entry, empty SMART columns, junk values)."""
import numpy as np, pandas as pd
from pathlib import Path

MODELS = {  # model: (share of fleet, capacity TB, yearly failure scale, has smart 187/188)
    "ST12000NM0008": (.28, 12, 1.0, True), "ST4000DM000": (.12, 4, 3.0, True), "HGST HUH721212ALN604": (.25, 12, .4, False),
    "WDC WUH721816ALE6L4": (.15, 16, .5, False), "TOSHIBA MG07ACA14TA": (.15, 14, .8, False), "ST8000DM002": (.04, 8, 1.5, True),
    "WDC WD60EFRX": (.01, 6, 2.0, False)}
SMART = [1, 3, 4, 5, 7, 9, 10, 12, 187, 188, 189, 190, 192, 193, 194, 197, 198, 199, 241, 242]


def write_daily_csvs(folder, n_drives=2500, n_days=150, start="2025-01-01", seed=0):
    """One csv per day, named YYYY-MM-DD.csv, one row per drive that is alive that day."""
    rng = np.random.default_rng(seed)
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    names = list(MODELS); share = np.array([MODELS[m][0] for m in names]); share = share / share.sum()
    mi = rng.choice(len(names), n_drives, p=share)
    age0 = rng.gamma(2.0, 900, n_drives) * (rng.random(n_drives) < .85)            # days old on day 0 (some are brand new)
    enter = np.where(rng.random(n_drives) < .12, rng.integers(0, n_days - 20, n_drives), 0)
    scale = np.array([MODELS[names[i]][2] for i in mi])
    age_mid = age0 + enter
    # bathtub: higher hazard when very young and when old; yearly failure ~ 1-4 percent
    haz = scale * 0.06 / 365 * (1 + 2.5 * np.exp(-age_mid / 120) + (age_mid / 1900) ** 3)
    fail_day = np.full(n_drives, 10**6)
    for i in range(n_drives):
        t = rng.geometric(min(haz[i], .5))
        if enter[i] + t < n_days: fail_day[i] = enter[i] + t
    retire = np.where((rng.random(n_drives) < .03) & (fail_day > 10**5), rng.integers(30, n_days, n_drives), 10**6)
    last = np.minimum(fail_day, retire)
    warn = (rng.random(n_drives) < .55) & (fail_day < 10**5)                       # about half of the failing drives show warning signs
    base5 = (rng.random(n_drives) < .02) * rng.integers(1, 40, n_drives)
    serial = np.array([f"SYN{ i:06d}" for i in range(n_drives)])
    seen_empty = {"smart_2_raw", "smart_255_raw"}
    dates = pd.date_range(start, periods=n_days)
    for d in range(n_days):
        alive = np.where((enter <= d) & (d <= last))[0]
        if len(alive) == 0: continue
        n = len(alive)
        row = pd.DataFrame({"date": dates[d].strftime("%Y-%m-%d"), "serial_number": serial[alive], "model": [names[i] for i in mi[alive]],
                            "capacity_bytes": [int(MODELS[names[i]][1] * 1e12) for i in mi[alive]],
                            "failure": (d == fail_day[alive]).astype(int)})
        left = np.where(fail_day[alive] < 10**5, fail_day[alive] - d, 999)
        ramp = np.where(warn[alive] & (left < 25), (25 - left).clip(0), 0)
        age = age0[alive] + d - enter[alive] * 0
        has187 = np.array([MODELS[names[i]][3] for i in mi[alive]])
        raw = {1: rng.integers(0, 2**31, n).astype(float), 3: rng.integers(0, 9000, n).astype(float), 4: rng.integers(1, 80, n).astype(float),
               5: base5[alive] + (ramp * rng.integers(0, 6, n)) + 0.0, 7: rng.integers(0, 2**30, n).astype(float), 9: np.floor(age * 24),
               10: np.zeros(n), 12: np.floor(age / 12).clip(1), 187: np.where(has187, ramp * rng.integers(0, 3, n) + (rng.random(n) < .005), np.nan),
               188: np.where(has187, (rng.random(n) < .02) * rng.integers(1, 5, n), np.nan), 189: np.where(has187, 0, np.nan), 190: rng.integers(20, 40, n).astype(float),
               192: rng.integers(0, 30, n).astype(float), 193: rng.integers(100, 90000, n).astype(float), 194: rng.integers(20, 50, n).astype(float),
               197: (ramp * rng.integers(0, 3, n)) + (rng.random(n) < .004) * rng.integers(1, 5, n) + 0.0, 198: (ramp * rng.integers(0, 2, n)) + 0.0,
               199: (rng.random(n) < .01) * rng.integers(1, 4, n) + 0.0, 241: rng.integers(0, 10**9, n).astype(float), 242: rng.integers(0, 10**9, n).astype(float)}
        for k, v in raw.items():
            row[f"smart_{k}_raw"] = v
            row[f"smart_{k}_normalized"] = np.where(np.isnan(v), np.nan, np.clip(100 - np.log1p(v) * 2 + rng.normal(0, .5, n), 1, 253)).round()
        for c in seen_empty: row[c] = np.nan
        if d % 17 == 3 and n > 10: row.loc[row.index[:2], "capacity_bytes"] = -1     # junk code seen in the real files
        if d % 29 == 5: row = pd.concat([row, row.iloc[:3]])                       # a few duplicated lines
        row.to_csv(folder / f"{dates[d].strftime('%Y-%m-%d')}.csv", index=False)
    return folder
