"""Build the two tables the notebooks use from Backblaze Drive Stats (daily csv files, one row per drive per day).

  python get_data.py                 download the quarters named in BB_QUARTERS (default Q1_2025,Q2_2025), read every daily file
  python get_data.py --synthetic     same code on a tiny made-up frame (Mac smoke test, writes to /tmp/backblaze_smoke)
  python get_data.py --download-only just fetch the zip files
  python get_data.py --real-sample   Kaggle smoke: the real downloaded files, but only every 8th daily file and 1 healthy drive in 4
                                     (writes to /tmp/backblaze_smoke, so the full tables are not touched)

Pass 1 reads a few columns of EVERY row and keeps one line per drive: first day, last day, failed or not, power-on hours.
Pass 2 reads all columns again but keeps only (a) every row of every drive that failed and (b) every row of a random 1-in-K
sample of the healthy drives (K = BB_KEEP_EVERY, default 40). Each kept row gets weight = 1 / chance of being kept, so weighted
totals match the full fleet. Outputs: drives.parquet, driveday.parquet, columns.json.
Data: Backblaze Drive Stats, https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data (cite Backblaze; the data itself may not be resold).
"""
import io, json, os, subprocess, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from data import ROOT, DATA, SMOKE, healthy_sample_mask

URL = "https://f001.backblazeb2.com/file/Backblaze-Hard-Drive-Data/data_{q}.zip"
QUARTERS = os.environ.get("BB_QUARTERS", "Q1_2025,Q2_2025").split(",")
STRIDE = 8 if "--real-sample" in sys.argv else 1          # smoke on real files: read every 8th daily file only
KEEP_EVERY = int(os.environ.get("BB_KEEP_EVERY", "4" if SMOKE else "40"))
PASS1 = ["date", "serial_number", "model", "capacity_bytes", "failure", "smart_9_raw", "smart_5_raw", "smart_187_raw", "smart_197_raw", "smart_194_raw"]
META = ["date", "serial_number", "model", "capacity_bytes", "failure"]


def daily_files(source):
    """Yield (name, DataFrame reader function) for each daily csv in a zip file or a folder, sorted by date."""
    if Path(source).is_dir():
        for p in sorted(Path(source).glob("*.csv"))[::STRIDE]:
            yield p.name, lambda cols, p=p: pd.read_csv(p, usecols=cols, low_memory=False)
    else:
        z = zipfile.ZipFile(source)
        for n in sorted(x for x in z.namelist() if x.endswith(".csv") and "__MACOSX" not in x)[::STRIDE]:
            yield n, lambda cols, n=n: pd.read_csv(io.BytesIO(z.read(n)), usecols=cols, low_memory=False)


def wanted(cols):
    return lambda c: c in cols


def pass1(sources):
    """One line per drive, built by streaming through the files (never holds more than one day)."""
    st = None
    for src in sources:
        for name, rd in daily_files(src):
            df = rd(wanted(PASS1)).drop_duplicates("serial_number").set_index("serial_number")
            df["date"] = pd.to_datetime(df["date"])
            df["capacity_bytes"] = df["capacity_bytes"].astype("float64")
            if st is None:
                st = pd.DataFrame(index=pd.Index([], name="serial_number"))
            new = df.index.difference(st.index)
            if len(new):
                add = pd.DataFrame({"model": df.loc[new, "model"], "capacity_bytes": df.loc[new, "capacity_bytes"], "first_date": df.loc[new, "date"], "last_date": df.loc[new, "date"],
                                    "n_days": 1, "failed": df.loc[new, "failure"].fillna(0).astype(int), "first_h9": df.loc[new, "smart_9_raw"], "last_h9": df.loc[new, "smart_9_raw"],
                                    **{f"first_s{k}": df.loc[new, f"smart_{k}_raw"] for k in (5, 187, 197, 194)}}, index=new)
                st = add if len(st) == 0 else pd.concat([st, add])  # first day: everything is new
            old = df.index.intersection(st.index).difference(new)
            st.loc[old, "last_date"] = df.loc[old, "date"]; st.loc[old, "n_days"] += 1
            st.loc[old, "last_h9"] = df.loc[old, "smart_9_raw"]
            st.loc[old, "failed"] = np.maximum(st.loc[old, "failed"], df.loc[old, "failure"].fillna(0).astype(int))
            # the capacity column holds -1 on some days: keep the largest value seen
            st.loc[old, "capacity_bytes"] = np.maximum(st.loc[old, "capacity_bytes"], df.loc[old, "capacity_bytes"])
        print("pass 1 done:", src, len(st), "drives", flush=True)
    st = st.reset_index().rename(columns={"index": "serial_number"})
    st["first_date"], st["last_date"] = pd.to_datetime(st["first_date"]), pd.to_datetime(st["last_date"])
    return st


def pass2(sources, failed_serials):
    """Keep every row of failed drives and every row of the hashed 1-in-K healthy drives, plus weights."""
    parts, all_cols, seen, dups = [], None, {}, 0
    for src in sources:
        for name, rd in daily_files(src):
            df = rd(None)
            if all_cols is None: all_cols = list(df.columns)
            n0 = len(df); df = df.drop_duplicates(["serial_number"]); dups += n0 - len(df)
            isfail = df["serial_number"].isin(failed_serials)
            keep = isfail | healthy_sample_mask(df["serial_number"], KEEP_EVERY)
            df = df[keep].copy(); df["weight"] = np.where(isfail[keep], 1.0, float(KEEP_EVERY))
            sm = [c for c in df.columns if c.startswith("smart_")]
            df[sm] = df[sm].astype("float32")
            parts.append(df[META + ["weight"] + sm]); seen.update({c: None for c in sm})
        print("pass 2 done:", src, sum(len(p) for p in parts), "rows kept", flush=True)
    out = pd.concat(parts, ignore_index=True)
    out["date"] = pd.to_datetime(out["date"])
    sm = [c for c in out.columns if c.startswith("smart_")]
    nn = out[sm].notna().sum()
    empty = nn[nn == 0].index.tolist()
    out = out.drop(columns=empty)
    return out, {"all_columns": all_cols, "empty_in_kept_rows": empty, "rows_kept": len(out), "keep_every": KEEP_EVERY, "duplicate_lines_dropped": dups}


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / "downloads").mkdir(parents=True, exist_ok=True)
    work = ROOT / "data" / "downloads"; work.mkdir(parents=True, exist_ok=True)     # real zips always live here, also in smoke mode
    if "--synthetic" in sys.argv:
        from synth import write_daily_csvs
        sources = [write_daily_csvs(DATA / "downloads" / "synthetic_csv")]
    else:
        sources = []
        for q in QUARTERS:
            z = work / f"data_{q}.zip"
            if not z.exists():
                # curl uses the system certificate store; python's ssl fails on some Macs
                subprocess.run(["curl", "-sSL", "--retry", "3", "--max-time", "2400", "-o", str(z), URL.format(q=q)], check=True)
            print(q, z.stat().st_size // 10**6, "MB", flush=True)
            assert z.stat().st_size > 10**8, "download looks too small"
            sources.append(z)
    if "--download-only" in sys.argv:
        print("downloaded", [str(x) for x in sources]); return
    drives = pass1(sources)
    print(len(drives), "drives,", int(drives.failed.sum()), "failed", flush=True)
    assert drives.failed.sum() > 0, "no failures found"
    days, info = pass2(sources, set(drives.loc[drives.failed == 1, "serial_number"]))
    drives.to_parquet(DATA / "drives.parquet"); days.to_parquet(DATA / "driveday.parquet")
    info.update({"quarters": QUARTERS if "--synthetic" not in sys.argv else ["synthetic"], "stride": STRIDE, "drives": len(drives), "failed": int(drives.failed.sum())})
    (DATA / "columns.json").write_text(json.dumps(info, indent=1))
    print("wrote", DATA, {k: v for k, v in info.items() if k != "all_columns"})


if __name__ == "__main__":
    main()
