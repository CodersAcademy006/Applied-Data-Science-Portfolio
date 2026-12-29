"""Get the Retailrocket files and cache them as parquet.

  python get_data.py                  full: events.csv + item properties (needs about 2 GB RAM, run on Kaggle)
  python get_data.py --sample [path]  smoke: keeps about 20,000 event rows (all rows of 1 in ~138 visitors, so the whole
                                      time span is covered); item categories are SYNTHETIC in this mode
Files are looked for in data/raw, in the path given, and under /kaggle/input (the dataset retailrocket/ecommerce-dataset).
"""
import os, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
EV = {"view": 0, "addtocart": 1, "transaction": 2}
EXPECT_ROWS = 2_756_101          # used only as a loose floor (at least half), never as an exact check
SAMPLE_ROWS = int(os.environ.get("RR_SAMPLE_ROWS", 20_000))


def find(name, extra=None):
    cands = [DATA / "raw" / name] + ([Path(extra) / name] if extra else [])
    for c in cands:
        if c.exists():
            return c
    for root in (Path("/kaggle/input"),):
        if root.exists():
            hit = sorted(root.rglob(name))
            if hit:
                return hit[0]
    subprocess.run(["kaggle", "datasets", "download", "retailrocket/ecommerce-dataset", "-p", str(DATA / "raw"), "--unzip"], check=True)
    return DATA / "raw" / name


def tidy(df):
    out = pd.DataFrame({
        "ts": pd.to_datetime(df.timestamp, unit="ms"),
        "user": df.visitorid.astype("int64"),
        "ev": df.event.map(EV).astype("int8"),
        "item": df.itemid.astype("int64"),
        "trans": df.transactionid.fillna(-1).astype("int32"),
        "pos": np.arange(len(df), dtype="int32"),       # row number in the original file (to check the file is not time-sorted)
    })
    assert out.ev.notna().all(), "unknown event type in events.csv"
    return out


def tree_to_data(extra=None):
    DATA.mkdir(exist_ok=True)
    t = pd.read_csv(find("category_tree.csv", extra))
    t.to_csv(DATA / "category_tree.csv", index=False)
    return t


def categories(chunk_rows=2_000_000, extra=None):
    """Latest 'categoryid' value per item from the two item-property files, plus how often each property name occurs."""
    best, names = [], {}
    for part in ("item_properties_part1.csv", "item_properties_part2.csv"):
        p = find(part, extra)
        for ch in pd.read_csv(p, chunksize=chunk_rows, dtype={"property": str, "value": str}):
            for k, v in ch.property.value_counts().items():
                names[k] = names.get(k, 0) + int(v)
            c = ch[ch.property == "categoryid"]
            best.append(pd.DataFrame({"item": c.itemid.astype("int64"), "ts": c.timestamp.astype("int64"), "cat": c.value.astype("int64")}))
        print("read", part, flush=True)
    b = pd.concat(best).sort_values("ts").drop_duplicates("item", keep="last")[["item", "cat"]].reset_index(drop=True)
    pd.Series(names, name="rows").sort_values(ascending=False).to_csv(DATA / "property_counts.csv")
    return b


def full(extra=None):
    DATA.mkdir(exist_ok=True)
    raw = pd.read_csv(find("events.csv", extra))
    print("events rows", len(raw))
    assert len(raw) > EXPECT_ROWS * 0.5, f"events.csv has only {len(raw)} rows, expected about {EXPECT_ROWS}"
    tidy(raw).to_parquet(DATA / "events.parquet")
    tree_to_data(extra)
    cat = categories(extra=extra)
    cat.to_parquet(DATA / "item_category.parquet")
    print("items with a category:", len(cat))


def sample(extra=None, keep_every=int(os.environ.get("RR_SAMPLE_EVERY", 138))):   # Kaggle smoke uses 1 in 18 (about 150k rows), so big-matrix code paths run too
    DATA.mkdir(exist_ok=True)
    raw = pd.read_csv(find("events.csv", extra))
    h = (raw.visitorid.astype("int64") * 2654435761 % 2**32) % keep_every      # deterministic visitor hash
    s = raw[h == 0]
    users = s.groupby("visitorid").size()
    if len(s) > SAMPLE_ROWS:                                                     # trim whole visitors, never part of one
        keep = users.sort_index().cumsum()
        s = s[s.visitorid.isin(keep[keep <= SAMPLE_ROWS].index)]
    s = tidy(s.sort_values("timestamp"))
    s["pos"] = np.arange(len(s), dtype="int32")
    s.to_parquet(DATA / "events_sample.parquet")
    tree = tree_to_data(extra)
    items = np.sort(s.item.unique())
    real = DATA / "item_category.parquet"
    if real.exists():                                                            # the full run already built the real categories: use them
        full_cat = pd.read_parquet(real)
        cat = full_cat[full_cat.item.isin(items)].reset_index(drop=True)
    else:                                                                        # no real file (Mac smoke): made-up categories, code check only
        ids = np.sort(tree.categoryid.unique())
        cat = pd.DataFrame({"item": items, "cat": ids[(items * 2654435761 % 2**32) % min(40, len(ids))]})
    cat.to_parquet(DATA / "item_category_sample.parquet")
    print(f"SAMPLE: {len(s)} event rows, {s.user.nunique()} visitors, {len(items)} items; item categories are {len(cat)} " + ("REAL" if real.exists() else "SYNTHETIC"))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:]]
    extra = next((a for a in args if not a.startswith("--")), None)
    sample(extra) if "--sample" in args else full(extra)
