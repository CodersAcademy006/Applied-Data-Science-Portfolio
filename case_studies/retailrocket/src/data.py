"""Load, audit and clean the Retailrocket events. Sessions, bots and the time split live here too."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("RR_SAMPLE") == "1"             # about 20,000 real event rows, for code checks only
EVENTS = DATA / ("events_sample.parquet" if SMOKE else "events.parquet")
ITEMCAT = DATA / ("item_category_sample.parquet" if SMOKE else "item_category.parquet")
CLEAN = DATA / ("clean_sample.parquet" if SMOKE else "clean.parquet")
TREE = DATA / "category_tree.csv"
EVNAME = {0: "view", 1: "addtocart", 2: "transaction"}
WEIGHTS = np.array([1.0, 3.0, 5.0])                    # how much a view, a cart add and a purchase say about interest
BOT_EVENTS = int(os.environ.get("RR_BOT_EVENTS", 500))                                     # visitors with at least this many events are treated as abnormal (see notebook 01)
GAP_MIN = 30                                           # a pause longer than this ends a session
WINDOW_DAYS = int(os.environ.get("RR_WINDOW_DAYS", 21))  # length of the validation window and of the exam window
EVAL_USERS = int(os.environ.get("RR_EVAL_USERS", 20000)) # cap on users scored per evaluation (speed)
BOOT = int(os.environ.get("RR_BOOT", 200))              # bootstrap redraws


def load_events(path=EVENTS):
    df = pd.read_parquet(path)
    return df.sort_values(["ts", "pos"], kind="stable").reset_index(drop=True)


def audit(df):
    """Counts of every data-quality issue we check for (df straight from the parquet, still in file order)."""
    srt = df.sort_values("pos")
    per_user = df.groupby("user").size()
    return {
        "rows": len(df),
        "exact duplicate rows (same visitor, time, action, item)": int(df.duplicated(["user", "ts", "ev", "item"]).sum()),
        "rows out of time order in the file": int((srt.ts.diff().dt.total_seconds() < 0).sum()),
        "transaction rows without a transaction id": int(((df.ev == 2) & (df.trans < 0)).sum()),
        "non-transaction rows with a transaction id": int(((df.ev != 2) & (df.trans >= 0)).sum()),
        f"rows of visitors with {BOT_EVENTS}+ events": int(df.user.map(per_user).ge(BOT_EVENTS).sum()),
        "visitors seen exactly once": int((per_user == 1).sum()),
    }


def user_stats(df):
    """One row per visitor: how many events of each kind, distinct items, active days and the typical pause between events."""
    d = df.sort_values(["user", "ts"], kind="stable")
    d = d.assign(gap=d.groupby("user").ts.diff().dt.total_seconds(), v=(d.ev == 0), c=(d.ev == 1), b=(d.ev == 2), day=d.ts.dt.normalize())
    s = d.groupby("user").agg(n=("ev", "size"), views=("v", "sum"), carts=("c", "sum"), buys=("b", "sum"), items=("item", "nunique"),
                              median_gap_s=("gap", "median"), first=("ts", "min"), last=("ts", "max"))
    s["days"] = d.drop_duplicates(["user", "day"]).groupby("user").size()
    return s


def session_stats(df):
    """One row per session (df needs the `sess` column)."""
    g = df.assign(v=(df.ev == 0), c=(df.ev == 1), b=(df.ev == 2)).groupby("sess")
    s = g.agg(user=("user", "first"), n=("ev", "size"), items=("item", "nunique"), start=("ts", "min"), end=("ts", "max"),
              views=("v", "sum"), carts=("c", "sum"), buys=("b", "sum"))
    s["minutes"] = (s.end - s.start).dt.total_seconds() / 60
    return s


def bot_users(df, max_events=BOT_EVENTS):
    """The rule: a visitor with at least `max_events` events is abnormal (a person rarely produces that many in 4.5 months)."""
    n = df.groupby("user").size()
    return set(n[n >= max_events].index)


def add_sessions(df, gap_min=GAP_MIN):
    """Add `sess`: a new session starts when the visitor changes or the pause since their previous event exceeds gap_min minutes."""
    d = df.sort_values(["user", "ts"], kind="stable").reset_index(drop=True)
    pause = d.groupby("user").ts.diff().dt.total_seconds()
    new = pause.isna() | (pause > gap_min * 60)
    d["sess"] = new.cumsum().astype("int64")
    return d.sort_values(["ts", "pos"], kind="stable").reset_index(drop=True)


def clean(df, max_events=BOT_EVENTS, gap_min=GAP_MIN):
    """Returns (events, bots, log). events = duplicates and abnormal visitors removed, with sessions. bots = the removed visitor rows.
    log = (rule, rows removed, transactions removed)."""
    log, out = [], df
    dup = out.duplicated(["user", "ts", "ev", "item"])
    log.append(("exact duplicate rows", int(dup.sum()), int((out.ev[dup] == 2).sum())))
    out = out[~dup]
    b = bot_users(out, max_events)
    m = out.user.isin(b)
    log.append((f"visitors with {max_events}+ events ({len(b)} visitors)", int(m.sum()), int((out.ev[m] == 2).sum())))
    bots = out[m]
    out = add_sessions(out[~m], gap_min)
    return out.reset_index(drop=True), bots.reset_index(drop=True), log


def load_clean():
    """Cached cleaned events (written by notebook 01 or built here on first use)."""
    if CLEAN.exists():
        return pd.read_parquet(CLEAN)
    ev, _, _ = clean(load_events())
    DATA.mkdir(exist_ok=True)
    ev.to_parquet(CLEAN)
    return ev


def split_times(df, window_days=WINDOW_DAYS):
    """Time cuts. train = before valid_start, validation window = [valid_start, exam_start), exam window = [exam_start, end]."""
    end = df.ts.max()
    exam_start = end - pd.Timedelta(days=window_days)
    valid_start = exam_start - pd.Timedelta(days=window_days)
    return {"start": df.ts.min(), "valid_start": valid_start, "exam_start": exam_start, "end": end}


def between(df, a, b):
    return df[(df.ts >= a) & (df.ts < b)]


def load_categories():
    """(item -> category id, category id -> parent id, item -> root category id)."""
    ic = pd.read_parquet(ITEMCAT).drop_duplicates("item").set_index("item").cat
    t = pd.read_csv(TREE)
    parent = t.set_index("categoryid").parentid
    def root(c):
        seen = 0
        while c in parent.index and pd.notna(parent[c]) and seen < 20:
            c, seen = int(parent[c]), seen + 1
        return c
    roots = {c: root(c) for c in ic.unique()}
    return ic, parent, ic.map(roots)


def category_depth(parent):
    """Depth of every category (root = 0), cycle-safe."""
    out = {}
    for c in parent.index:
        d, x = 0, c
        while pd.notna(parent.get(x, np.nan)) and d < 30:
            x, d = int(parent[x]), d + 1
        out[c] = d
    return pd.Series(out)
