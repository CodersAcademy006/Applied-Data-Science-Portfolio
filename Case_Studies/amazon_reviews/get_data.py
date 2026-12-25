"""Find or download Amazon Fine Food Reviews (Reviews.csv, about 300 MB) and cache it as parquet.

  python get_data.py            full file -> data/reviews.parquet (run on Kaggle; the Mac never downloads it)
  python get_data.py --sample   20,000 made-up rows with the same columns -> data/sample.parquet (smoke runs on a small machine)
Kaggle dataset: snap/amazon-fine-food-reviews. On Kaggle it is already mounted under /kaggle/input.
"""
import subprocess, sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"; PQ, SAMPLE = DATA / "reviews.parquet", DATA / "sample.parquet"
EXPECT = 568_454
RENAME = {"Id": "id", "ProductId": "item", "UserId": "user", "HelpfulnessNumerator": "h_num", "HelpfulnessDenominator": "h_den",
          "Score": "score", "Time": "time", "Summary": "summary", "Text": "text"}


def find_csv():
    for root in (Path("/kaggle/input"), DATA):
        if root.exists():
            hits = list(root.rglob("Reviews.csv"))
            if hits: return hits[0]
    DATA.mkdir(exist_ok=True)
    subprocess.run(["kaggle", "datasets", "download", "-d", "snap/amazon-fine-food-reviews", "-p", str(DATA), "--unzip"], check=True)
    return next(DATA.rglob("Reviews.csv"))


def full():
    f = find_csv(); print("reading", f, f.stat().st_size // 1_000_000, "MB")
    df = pd.read_csv(f, usecols=list(RENAME)).rename(columns=RENAME)
    for c in ("summary", "text", "item", "user"): df[c] = df[c].astype("string")
    print("rows read:", len(df), "| score values:", sorted(df.score.dropna().unique().tolist()))
    assert len(df) >= EXPECT * .5, f"only {len(df)} rows, expected about {EXPECT}"   # loose on purpose
    DATA.mkdir(exist_ok=True); df.to_parquet(PQ); print("wrote", PQ)


def sample():
    sys.path.insert(0, str(HERE / "src")); from synth import make
    DATA.mkdir(exist_ok=True); df = make(20000); df.to_parquet(SAMPLE); print("wrote made-up sample", SAMPLE, len(df), "rows")


if __name__ == "__main__":
    if "--sample" in sys.argv: sample()
    elif PQ.exists(): print("parquet already cached:", len(pd.read_parquet(PQ, columns=["id"])), "rows")
    else: full()
