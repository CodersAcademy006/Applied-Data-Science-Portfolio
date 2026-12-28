"""Fetch Historical Financials Data for 3000 stocks (OpenML data id 43834, licence CC0, SEC 10-Q/10-K XBRL values) into data/raw.parquet and check its shape.

Needs internet once. If Python complains about certificates on a Mac, point SSL_CERT_FILE at /etc/ssl/cert.pem.
"""
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "raw.parquet"


def main():
    DATA.mkdir(exist_ok=True)
    if not OUT.exists():
        from sklearn.datasets import fetch_openml
        d = fetch_openml(data_id=43834, as_frame=True, data_home=str(DATA / "openml"), parser="auto")
        d.frame.to_parquet(OUT)
    import pandas as pd
    df = pd.read_parquet(OUT)
    print(f"{OUT.name}: {OUT.stat().st_size/1e6:.1f} MB, {len(df)} rows, {df.shape[1]} columns")
    assert len(df) == 101787 and df.shape[1] == 45, "unexpected shape"
    assert df.stock.nunique() == 3189


if __name__ == "__main__":
    sys.exit(main())
