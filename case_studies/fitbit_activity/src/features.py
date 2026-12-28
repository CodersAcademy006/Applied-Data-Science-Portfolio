"""Turn the daily table into forecast rows: stand at the end of day t, know everything up to t, predict steps on day t+1.
Every feature at row t uses days up to t only. A test shifts the future and checks that the features do not move."""
import numpy as np
import pandas as pd

POP = ["lag1", "lag2", "m3", "m7", "n7", "sw", "dow", "wkend", "sleep_h", "moving1"]     # what a population model may see: the last week, the weekday, last night
POP_NO_SLEEP = [c for c in POP if c != "sleep_h"]


def build_rows(daily, wear_filter=True):
    """One row per person and forecast day. wear_filter=False keeps zero days as real zeros (only used to measure what that does)."""
    col = "steps_w" if wear_filter else "steps_raw"
    out = []
    for p, g in daily.groupby("person"):
        g = g.set_index("date").sort_index()
        g = g.reindex(pd.date_range(g.index.min(), g.index.max(), freq="D"))
        s = g[col]
        r = pd.DataFrame(index=g.index)
        r["person"] = p
        r["lag1"], r["lag2"] = s, s.shift(1)
        r["m3"] = s.rolling(3, min_periods=1).mean()
        r["m7"] = s.rolling(7, min_periods=1).mean()
        r["n7"] = s.notna().astype(float).rolling(7, min_periods=1).sum()
        r["sw"] = s.shift(6)                                    # the day before the forecast day, one week back, i.e. same weekday as the forecast day
        r["sleep_h"] = g.sleep_h
        r["moving1"] = g.moving_minutes.where(g.steps.notna())
        r["y"] = s.shift(-1)
        r["worn_y"] = g.worn.shift(-1).astype(float)           # was the forecast day a worn day (needed when zero days are kept)
        r["date"] = r.index + pd.Timedelta(days=1)             # the day being forecast
        r["dow"] = r.date.dt.dayofweek
        r["wkend"] = (r.dow >= 5).astype(int)
        out.append(r[r.y.notna()])
    return pd.concat(out).reset_index(drop=True)
