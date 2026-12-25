"""Get the NYC yellow taxi trips and the taxi zone files.

  python get_data.py            full (Kaggle): downloads NYC_MONTHS (default 2024-01,2024-02), keeps a random NYC_FRAC
                                (default 0.12) of the rows, writes data/raw_sample.parquet and data/meta.json
  python get_data.py --sample   small machine: reads two row groups of one month straight from the web with HTTP range
                                requests (nothing big touches the disk), keeps 20,000 rows -> data/sample.parquet

Zone files (lookup csv and the zone shapes) are small and always fetched into data/zones/.
curl does the downloading because python's ssl fails on some Macs."""
import io, json, os, subprocess, sys, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

BASE = "https://d37ci6vzurychx.cloudfront.net"
DATA = Path(__file__).resolve().parent / "data"
ZONES = DATA / "zones"
MONTHS = os.environ.get("NYC_MONTHS", "2024-01,2024-02").split(",")
FRAC = float(os.environ.get("NYC_FRAC", "0.12"))
KEEP = ["vendorid", "tpep_pickup_datetime", "tpep_dropoff_datetime", "passenger_count", "trip_distance", "ratecodeid",
        "store_and_fwd_flag", "pulocationid", "dolocationid", "payment_type", "fare_amount", "extra", "mta_tax",
        "tip_amount", "tolls_amount", "improvement_surcharge", "total_amount", "congestion_surcharge", "airport_fee"]


def curl(url, out, limit=900):
    subprocess.run(["curl", "-sSL", "--fail", "--max-time", str(limit), "-o", str(out), url], check=True)


def get_zones():
    ZONES.mkdir(parents=True, exist_ok=True)
    if not (ZONES / "taxi_zone_lookup.csv").exists():
        curl(f"{BASE}/misc/taxi_zone_lookup.csv", ZONES / "taxi_zone_lookup.csv", 120)
    if not (ZONES / "taxi_zones" / "taxi_zones.shp").exists():
        curl(f"{BASE}/misc/taxi_zones.zip", ZONES / "taxi_zones.zip", 300)
        zipfile.ZipFile(ZONES / "taxi_zones.zip").extractall(ZONES)
    print("zone files ok:", sorted(p.name for p in (ZONES / "taxi_zones").iterdir()))


def tidy(df):
    """Lower-case the column names (the airport fee column changes case between months) and keep a fixed set."""
    df.columns = [c.lower() for c in df.columns]
    for c in KEEP:
        if c not in df: df[c] = np.nan
    return df[KEEP]


class RangeFile(io.RawIOBase):
    """Read-only file that fetches byte ranges over HTTP with curl, so pyarrow can read single row groups."""
    def __init__(self, url, size): self.url, self.size, self.pos = url, size, 0
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, o, w=0):
        self.pos = o if w == 0 else self.pos + o if w == 1 else self.size + o
        return self.pos
    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n <= 0: return b""
        b = subprocess.run(["curl", "-sSL", "--fail", "--max-time", "300", "-r", f"{self.pos}-{self.pos + n - 1}", self.url],
                           capture_output=True, check=True).stdout
        self.pos += len(b); return b
    def readinto(self, buf):
        d = self.read(len(buf)); buf[:len(d)] = d; return len(d)


def remote_size(url):
    head = subprocess.run(["curl", "-sIL", "--max-time", "60", url], capture_output=True, text=True, check=True).stdout
    return int([l.split(":")[1] for l in head.splitlines() if l.lower().startswith("content-length")][-1])


def sample(month="2024-01", n=20_000):
    """Two row groups of one month (about the first and last third of the file), n rows in total, memory only."""
    url = f"{BASE}/trip-data/yellow_tripdata_{month}.parquet"
    f = pq.ParquetFile(RangeFile(url, remote_size(url)))
    ng = f.metadata.num_row_groups
    parts = []
    for g in sorted({0, ng - 1}):
        t = tidy(f.read_row_group(g).to_pandas())
        parts.append(t.sample(n // 2 if ng > 1 else n, random_state=g))
        print("row group", g, "of", ng, "->", len(parts[-1]), "rows")
    df = pd.concat(parts, ignore_index=True)
    df.to_parquet(DATA / "sample.parquet"); print("wrote sample.parquet", df.shape)


def full():
    DATA.mkdir(exist_ok=True)
    parts, meta = [], {"months": {}, "frac": FRAC}
    for m in MONTHS:
        raw = DATA / f"yellow_{m}.parquet"
        curl(f"{BASE}/trip-data/yellow_tripdata_{m}.parquet", raw)
        f = pq.ParquetFile(raw); total = f.metadata.num_rows
        for g in range(f.metadata.num_row_groups):
            t = tidy(f.read_row_group(g).to_pandas())
            parts.append(t.sample(frac=FRAC, random_state=g).assign(month=m))
        meta["months"][m] = {"rows_in_file": int(total), "mb": round(raw.stat().st_size / 1e6, 1)}
        raw.unlink(); print(m, total, "rows")
    df = pd.concat(parts, ignore_index=True)
    meta["rows_kept"] = len(df); meta["rows_in_files"] = sum(v["rows_in_file"] for v in meta["months"].values())
    df.to_parquet(DATA / "raw_sample.parquet"); (DATA / "meta.json").write_text(json.dumps(meta, indent=1))
    print(meta)


if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    get_zones()
    if "--sample" in sys.argv: sample()
    else: full()
