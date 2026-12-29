"""Fetch the polling station table (OpenML data id 43661, licence listed as GPL 2) into data/ and check it."""
import hashlib, ssl, sys, urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
FILE = DATA / "elections.pq"
URL = "https://data.openml.org/datasets/0004/43661/dataset_43661.pq"
CA = "/etc/ssl/cert.pem"   # the python.org build on macOS ships without root certificates


def main():
    DATA.mkdir(exist_ok=True)
    if not FILE.exists():
        ctx = ssl.create_default_context(cafile=CA if Path(CA).exists() else None)
        with urllib.request.urlopen(URL, context=ctx, timeout=120) as r:
            FILE.write_bytes(r.read())
    import pandas as pd
    d = pd.read_parquet(FILE)
    print(f"{FILE.name}: {FILE.stat().st_size / 1e6:.1f} MB, {d.shape[0]} rows, {d.shape[1]} columns, "
          f"sha256 {hashlib.sha256(FILE.read_bytes()).hexdigest()[:16]}")
    assert {"region_name", "tik_name", "uik_name", "registered_voters", "valid_ballots", "invalid_ballots", "putin"} <= set(d.columns)


if __name__ == "__main__":
    sys.exit(main())
