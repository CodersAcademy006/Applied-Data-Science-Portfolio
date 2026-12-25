"""Get the Spotify Tracks Dataset (about 114,000 rows) as one parquet file.

  python get_data.py            full file -> data/spotify.parquet
  python get_data.py --sample   keeps about 1 in 8 artists (all of their rows) -> data/spotify_sample.parquet,
                                small enough for a smoke run on a laptop

On Kaggle the dataset is attached as /kaggle/input/*/dataset.csv and is used first. Anywhere else the
public parquet copy on Hugging Face is fetched with curl (python's ssl fails on some Macs).
The data is not committed to the repo (licence is ambiguous), only charts are published.
"""
import glob, subprocess, sys, zlib
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
FULL, SAMPLE = DATA / "spotify.parquet", DATA / "spotify_sample.parquet"
URL = "https://huggingface.co/api/datasets/maharshipandya/spotify-tracks-dataset/parquet/default/train/0.parquet"
EXPECT_ROWS = 114_000
KEEP_EVERY = 8


def fetch():
    DATA.mkdir(exist_ok=True)
    found = glob.glob("/kaggle/input/**/dataset.csv", recursive=True)
    if found:
        return pd.read_csv(found[0])
    tmp = DATA / "download.parquet"
    subprocess.run(["curl", "-sSL", "--max-time", "600", "-o", str(tmp), URL], check=True)
    df = pd.read_parquet(tmp)
    tmp.unlink()
    return df


def artist_bucket(artists: pd.Series) -> pd.Series:
    first = artists.fillna("").str.split(";").str[0].str.strip().str.lower()
    return first.map(lambda s: zlib.crc32(s.encode()))


if __name__ == "__main__":
    df = fetch()
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    assert len(df) == EXPECT_ROWS, f"row count {len(df)} != {EXPECT_ROWS}"
    if "--sample" in sys.argv:
        s = df[artist_bucket(df.artists) % KEEP_EVERY == 0].reset_index(drop=True)
        s.to_parquet(SAMPLE)
        print(f"kept {len(s)} of {len(df)} rows -> {SAMPLE.name}")
    else:
        df.to_parquet(FULL)
        print("rows:", len(df), "->", FULL.name)
