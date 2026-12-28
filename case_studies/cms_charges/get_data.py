"""Fetch the CMS Inpatient Utilization and Payment PUF (OpenML data id 42130, name medical_charges, public domain CC0) into data/cms.parquet and check its shape.

Needs internet once. If Python complains about certificates on a Mac, point SSL_CERT_FILE at /etc/ssl/cert.pem.
"""
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
OUT = DATA / "cms.parquet"


def main():
    DATA.mkdir(exist_ok=True)
    if not OUT.exists():
        from sklearn.datasets import fetch_openml
        d = fetch_openml(data_id=42130, as_frame=True, data_home=str(DATA / "openml"), parser="auto")
        d.frame.to_parquet(OUT)
    import pandas as pd
    df = pd.read_parquet(OUT)
    print(f"{OUT.name}: {OUT.stat().st_size/1e6:.1f} MB, {len(df)} rows, {df.shape[1]} columns")
    assert len(df) == 163065 and df.shape[1] == 12, "unexpected shape"
    assert df.average_covered_charges.min() > 0 and df.average_total_payments.min() > 0


if __name__ == "__main__":
    sys.exit(main())
