"""Get the Craigslist used-cars file (1.2 GB csv, 426,880 rows) and cache it as parquet.

  python get_data.py              full run (needs ~6 GB RAM, meant for Kaggle). Reads vehicles.csv from the attached
                                  Kaggle dataset, or data/, or downloads it with the kaggle CLI. Writes data/vehicles.parquet
                                  and data/sample.parquet (15,000 random REAL rows for the quick smoke run).
  python get_data.py --synthetic  small machine: writes data/sample.parquet from a made-up table with the same columns
                                  and the same kinds of junk. Nothing is downloaded.
"""
import subprocess, sys
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SLUG = "austinreese/craigslist-carstrucks-data"
SEARCH = [Path("/kaggle/input/craigslist-carstrucks-data/vehicles.csv"), DATA / "vehicles.csv"]
DROP = ["url", "region_url", "image_url", "description"]   # kept only as: description length, has image
EXPECT_ROWS = 250_000                                       # the older public copy has 426,880 rows, the copy attached on Kaggle had 295,451; anything far below means a broken read


def parse_dates(s):
    """'2021-05-04T12:31:18-0500' -> naive timestamp in UTC. Bad strings become NaT."""
    return pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601").dt.tz_localize(None)


def find_csv():
    for p in SEARCH:
        if p.exists():
            return p
    DATA.mkdir(exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", SLUG, "-p", str(DATA), "--unzip"], check=True)
    return DATA / "vehicles.csv"


def full():
    csv = find_csv()
    print("reading", csv, csv.stat().st_size // 1_000_000, "MB")
    df = pd.read_csv(csv, dtype={"VIN": "string", "county": "float64"})
    df["desc_len"] = df.description.fillna("").str.len()
    df["has_image"] = df.image_url.notna()
    df = df.drop(columns=DROP)
    df["posting_date"] = parse_dates(df.posting_date)
    for c in df.columns[df.dtypes.map(lambda t: t == object or str(t).startswith("str"))]:
        df[c] = df[c].astype("string")
    assert len(df) >= EXPECT_ROWS, f"only {len(df)} rows"
    DATA.mkdir(exist_ok=True)
    df.to_parquet(DATA / "vehicles.parquet")
    df.sample(15000, random_state=0).to_parquet(DATA / "sample.parquet")
    print("rows", len(df), "| columns", list(df.columns))


if __name__ == "__main__":
    if "--synthetic" in sys.argv:
        sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
        from synth import make
        DATA.mkdir(exist_ok=True)
        make().to_parquet(DATA / "sample.parquet")
        print("synthetic sample written")
    else:
        full()
