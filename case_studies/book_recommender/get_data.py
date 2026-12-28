"""Download Goodbooks-10k (Kaggle zygmunt/goodbooks-10k, about 12 MB zipped) with the official kaggle CLI,
unzip the csv files into data/raw and check them.

  python get_data.py
"""
import subprocess, zipfile
from pathlib import Path
import pandas as pd

RAW = Path(__file__).resolve().parent / "data" / "raw"
FILES = {"ratings.csv": 981_757, "books.csv": 10_001, "book_tags.csv": 999_913, "tags.csv": 34_253, "to_read.csv": 912_706}   # line counts incl. header


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    if not all((RAW / f).exists() for f in FILES):
        subprocess.run(["kaggle", "datasets", "download", "-d", "zygmunt/goodbooks-10k", "-p", str(RAW)], check=True)
        zipfile.ZipFile(RAW / "goodbooks-10k.zip").extractall(RAW)
    for f, n in FILES.items():
        with open(RAW / f, "rb") as fh:
            lines = sum(1 for _ in fh)
        assert lines == n, f"{f}: {lines} lines, expected {n}"
    r = pd.read_csv(RAW / "ratings.csv")
    assert list(r.columns) == ["book_id", "user_id", "rating"] and r.rating.between(1, 5).all()
    print("ok:", {f: n - 1 for f, n in FILES.items()}, "rows")


if __name__ == "__main__":
    main()
