"""Download Online Retail II, check it, and cache it as parquet (reading the xlsx is slow).

  python get_data.py            full: both sheets -> data/online_retail_II.parquet (needs ~3 GB RAM, run on Kaggle)
  python get_data.py --sample   low-memory: streams the xlsx and keeps ~1 in 50 customers
                                (all of their rows) -> data/sample.parquet, for smoke runs on a small machine
"""
import hashlib, subprocess, sys, zipfile
from pathlib import Path
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DATA = Path(__file__).resolve().parent / "data"
XLSX, PQ, SAMPLE = DATA / "online_retail_II.xlsx", DATA / "online_retail_II.parquet", DATA / "sample.parquet"
EXPECT_ROWS, COLS = 1_067_371, ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]


def download():
    DATA.mkdir(exist_ok=True)
    if XLSX.exists():
        return
    zp = DATA / "online_retail_ii.zip"
    # curl uses the system certificate store (python's ssl fails on some Macs)
    subprocess.run(["curl", "-sSL", "--max-time", "900", "-o", str(zp), URL], check=True)
    XLSX.write_bytes(zipfile.ZipFile(zp).read("online_retail_II.xlsx"))
    zp.unlink()
    print("xlsx", XLSX.stat().st_size // 1_000_000, "MB")


def full():
    sheets = pd.read_excel(XLSX, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    print({k: len(v) for k, v in sheets.items()})
    df = pd.concat([v.assign(sheet=k) for k, v in sheets.items()], ignore_index=True)
    df["Customer ID"] = df["Customer ID"].astype("float64")
    for c in ("Invoice", "StockCode", "Description", "Country"):   # a few Description cells are numbers: parquet needs one type per column
        df[c] = df[c].astype("string")
    df.to_parquet(PQ)
    assert len(df) == EXPECT_ROWS, f"row count {len(df)} != {EXPECT_ROWS}"
    print("rows in parquet:", len(df))


def sample(keep_every=50):
    """Stream the xlsx row by row (constant memory). Keep a customer if its id hashes to 0 mod keep_every."""
    import openpyxl
    wb = openpyxl.load_workbook(XLSX, read_only=True)
    rows, seen = [], 0
    for ws in wb.worksheets:
        it = ws.iter_rows(values_only=True); next(it)
        for i, r in enumerate(it):
            seen += 1
            cid = r[6]
            k = (int(hashlib.md5(str(int(cid)).encode()).hexdigest(), 16) if cid is not None else i)
            if k % keep_every == 0:
                rows.append((*r[:8], ws.title))
    df = pd.DataFrame(rows, columns=COLS + ["sheet"])
    df["Invoice"] = df["Invoice"].astype(str); df["StockCode"] = df["StockCode"].astype(str)
    df["Customer ID"] = df["Customer ID"].astype("float64")
    df.to_parquet(SAMPLE)
    print(f"read {seen} rows, kept {len(df)} -> {SAMPLE.name}")


if __name__ == "__main__":
    download()
    if "--sample" in sys.argv:
        sample()
    elif not PQ.exists():
        full()
    else:
        print("parquet already cached:", len(pd.read_parquet(PQ, columns=["sheet"])), "rows")
