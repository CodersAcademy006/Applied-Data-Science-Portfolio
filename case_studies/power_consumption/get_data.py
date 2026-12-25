"""Download the UCI household power file and boil it down to small tables (the raw text is 133 MB and is never saved).

  python get_data.py            full: also keeps every minute row -> data/minutes.parquet (about 40 MB), run on Kaggle
  python get_data.py --sample   keeps only every 100th minute row (about 20,700 rows) -> data/minutes_sample.parquet

Both modes stream the zip in chunks and write the same small tables, built from ALL rows:
  data/hourly.parquet    one row per clock hour: sums of each reading and how many minutes had a real reading
  data/outages.parquet   every stretch of minutes that is '?' or has no row at all
  data/file_facts.json   row count, duplicate timestamps, '?' rows
  data/raw_examples.txt  the first lines of the file and the first lines holding a '?'
"""
import subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/235/individual+household+electric+power+consumption.zip"
DATA = Path(__file__).resolve().parent / "data"
ZIP, MEMBER = DATA / "p.zip", "household_power_consumption.txt"
EXPECT_ROWS = 2_075_259
NUM = ["Global_active_power", "Global_reactive_power", "Voltage", "Global_intensity", "Sub_metering_1", "Sub_metering_2", "Sub_metering_3"]
SHORT = dict(zip(NUM, ["gap", "grp", "volt", "gint", "sm1", "sm2", "sm3"]))


def download():
    DATA.mkdir(exist_ok=True)
    if ZIP.exists() and zipfile.is_zipfile(ZIP):
        return
    # curl uses the system certificate store (python's ssl fails on some Macs)
    subprocess.run(["curl", "-sSL", "--max-time", "900", "-o", str(ZIP), URL], check=True)
    print("zip", ZIP.stat().st_size // 1_000_000, "MB")


def examples(zf, k=6):
    head, qs = [], []
    with zf.open(MEMBER) as f:
        for i, line in enumerate(f):
            s = line.decode().rstrip()
            if i <= k:
                head.append(s)
            if ";?;" in s and len(qs) < k:
                qs.append(s)
            if i > k and len(qs) >= k:
                break
    (DATA / "raw_examples.txt").write_text("FIRST LINES\n" + "\n".join(head) + "\n\nFIRST LINES WITH A QUESTION MARK\n" + "\n".join(qs) + "\n")


def build(sample):
    zf = zipfile.ZipFile(ZIP)
    examples(zf)
    parts, minute_parts, stamps, rows_seen = [], [], [], 0
    with zf.open(MEMBER) as f:
        for ch in pd.read_csv(f, sep=";", na_values="?", chunksize=300_000, dtype={c: "float64" for c in NUM}):
            dt = pd.to_datetime(ch.Date + " " + ch.Time, format="%d/%m/%Y %H:%M:%S")
            ch = ch.drop(columns=["Date", "Time"]).rename(columns=SHORT)
            ch.insert(0, "dt", dt)
            ch["qm"] = ch.gap.isna()
            stamps.append(ch[["dt", "qm"]])
            if sample:
                minute_parts.append(ch.iloc[(-rows_seen) % 100::100].drop(columns="qm"))
            else:
                minute_parts.append(ch.drop(columns="qm").astype({c: "float32" for c in SHORT.values()}))
            rows_seen += len(ch)
            ch["hour"] = ch.dt.dt.floor("h")
            ch["zero"] = (ch.gap == 0).astype(int)
            g = ch.groupby("hour")
            part = g[list(SHORT.values()) + ["zero"]].sum(min_count=1).add_suffix("_sum")
            part["n_rows"] = g.size()
            part["n_obs"] = g.gap.count()
            part["gap_max"] = g.gap.max(); part["volt_min"] = g.volt.min(); part["volt_max"] = g.volt.max()
            parts.append(part)
    assert rows_seen == EXPECT_ROWS, f"row count {rows_seen} != {EXPECT_ROWS}"
    h = pd.concat(parts)
    agg = {c: "sum" for c in h.columns if c.endswith("_sum") or c in ("n_rows", "n_obs")}
    agg.update(gap_max="max", volt_min="min", volt_max="max")
    h = h.groupby(level=0).agg(agg).rename(columns={"zero_sum": "n_zero_gap"})
    h.to_parquet(DATA / "hourly.parquet")
    st = pd.concat(stamps, ignore_index=True)
    dups = int(st.dt.duplicated().sum())
    d = st.dt.diff().dt.total_seconds().div(60)
    q = st.qm.values.astype(int)                       # 1. stretches of consecutive '?' rows
    edges = np.flatnonzero(np.diff(np.r_[0, q, 0]))
    qs, qe = edges[::2], edges[1::2] - 1
    outq = pd.DataFrame({"kind": "question_marks", "start": st.dt.values[qs], "minutes": qe - qs + 1})
    gi = np.flatnonzero(d.values > 1)                  # 2. minutes with no row at all
    outa = pd.DataFrame({"kind": "no_row", "start": st.dt.values[gi - 1] + np.timedelta64(1, "m"), "minutes": d.values[gi].astype(int) - 1})
    out = pd.concat([outq, outa], ignore_index=True).sort_values("start").reset_index(drop=True)
    out.to_parquet(DATA / "outages.parquet")
    pd.Series({"rows": rows_seen, "duplicate_timestamps": dups, "question_mark_rows": int(st.qm.sum()),
               "backwards_steps": int((d < 0).sum())}).to_json(DATA / "file_facts.json")
    m = pd.concat(minute_parts, ignore_index=True)
    m.to_parquet(DATA / ("minutes_sample.parquet" if sample else "minutes.parquet"))
    print(f"rows {rows_seen:,}  hourly {len(h):,}  outages {len(out):,}  minutes kept {len(m):,}")


if __name__ == "__main__":
    download()
    build("--sample" in sys.argv)
