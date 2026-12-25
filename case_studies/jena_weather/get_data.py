"""Download the Weather Beutenberg table (Max Planck Institute for Biogeochemistry, Jena) from OpenML dataset 46219 into data/raw.parquet (about 41 MB).
  python get_data.py
Needs curl. Checks the shape (1,078,742 rows, 24 columns) so a broken download stops here, then writes the cleaned hourly table data/hourly.parquet."""
import subprocess, json, sys
from pathlib import Path
import pandas as pd

URL = "https://data.openml.org/datasets/0004/46219/dataset_46219.pq"
DATA = Path(__file__).resolve().parent / "data"
RAW = DATA / "raw.parquet"

if __name__ == "__main__":
    DATA.mkdir(exist_ok=True)
    if not RAW.exists():
        # curl uses the system certificate store (python's ssl fails on some Macs)
        subprocess.run(["curl", "-sSL", "--max-time", "900", "-o", str(RAW), URL], check=True)
    d = pd.read_parquet(RAW)
    assert d.shape == (1_078_742, 24), d.shape
    sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
    import jw
    H = jw.load(rebuild=True)
    (DATA / "file_facts.json").write_text(json.dumps({"rows": len(d), "columns": d.shape[1], "bytes": RAW.stat().st_size, "hourly_rows": len(H)}))
    print("ok", d.shape, RAW.stat().st_size // 1000, "KB; hourly", H.shape)
