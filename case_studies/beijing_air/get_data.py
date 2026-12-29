"""Download the Beijing multi-site air quality table from OpenML (dataset 42933, a copy of UCI dataset 501) into data/raw.parquet (about 6 MB).
  python get_data.py
Needs curl. Checks the shape (420,768 rows, 18 columns) so a broken download stops here."""
import subprocess, json
from pathlib import Path
import pandas as pd

URL = "https://data.openml.org/datasets/0004/42933/dataset_42933.pq"
DATA = Path(__file__).resolve().parent / "data"
RAW = DATA / "raw.parquet"

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if not RAW.exists():
        # curl uses the system certificate store (python's ssl fails on some Macs)
        subprocess.run(["curl", "-sSL", "--max-time", "600", "-o", str(RAW), URL], check=True)
    d = pd.read_parquet(RAW)
    assert d.shape == (420_768, 18), d.shape
    (DATA / "file_facts.json").write_text(json.dumps({"rows": len(d), "columns": d.shape[1], "stations": int(d.station.nunique()), "bytes": RAW.stat().st_size}))
    print("ok", d.shape, RAW.stat().st_size // 1000, "KB")
