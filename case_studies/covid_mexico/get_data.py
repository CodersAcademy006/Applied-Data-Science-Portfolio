"""Fetch the Mexico COVID-19 clinical data (OpenML data id 43428, licence CC0) into data/covid.parquet and check its shape.

Needs internet once. If Python complains about certificates on a Mac, point SSL_CERT_FILE at /etc/ssl/cert.pem.
"""
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "covid.parquet"


def main():
    DATA.mkdir(exist_ok=True)
    if not OUT.exists():
        from sklearn.datasets import fetch_openml
        d = fetch_openml(data_id=43428, as_frame=True, data_home=str(DATA / "openml"), parser="auto")
        d.frame.to_parquet(OUT)
    import pandas as pd
    df = pd.read_parquet(OUT)
    print(f"{OUT.name}: {OUT.stat().st_size/1e6:.1f} MB, {len(df)} rows, {df.shape[1]} columns")
    assert len(df) == 263007 and df.shape[1] == 41, "unexpected shape"


if __name__ == "__main__":
    sys.exit(main())
