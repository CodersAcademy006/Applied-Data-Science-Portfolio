"""Download the UCI Covertype file (11 MB zip), check it and cache it as parquet.

  python get_data.py            full: 581,012 rows -> data/covtype.parquet
  python get_data.py --sample   20,000 random rows (original row number kept) -> data/sample.parquet, for quick code checks
"""
import gzip, io, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/31/covertype.zip"
DATA = Path(__file__).resolve().parent / "data"
ZIP, PQ, SAMPLE = DATA / "covertype.zip", DATA / "covtype.parquet", DATA / "sample.parquet"
EXPECT_ROWS = 581_012
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from data import NAMES


def download():
    DATA.mkdir(exist_ok=True)
    if ZIP.exists():
        return
    # curl uses the system certificate store (python's ssl fails on some Macs)
    subprocess.run(["curl", "-sSL", "--max-time", "600", "-o", str(ZIP), URL], check=True)
    print("zip", ZIP.stat().st_size // 1_000_000, "MB")


def read():
    raw = gzip.decompress(zipfile.ZipFile(ZIP).read("covtype.data.gz"))
    df = pd.read_csv(io.BytesIO(raw), header=None, names=NAMES, dtype="int32")
    assert len(df) == EXPECT_ROWS, f"row count {len(df)} != {EXPECT_ROWS}"
    assert df.isna().sum().sum() == 0 and df.Cover_Type.between(1, 7).all()
    df.insert(0, "row", range(len(df)))          # position in the original file, used to check the file order
    return df


if __name__ == "__main__":
    download()
    df = read()
    if "--sample" in sys.argv:
        df.sample(20_000, random_state=0).sort_values("row").to_parquet(SAMPLE)
        print("sample rows:", 20_000, "->", SAMPLE)
    else:
        df.to_parquet(PQ)
        print("rows in parquet:", len(df), "->", PQ)
