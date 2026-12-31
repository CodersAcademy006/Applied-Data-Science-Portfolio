"""Download the TED 2015 award notices (OpenML 42093, listed CC0) and keep the columns this study uses."""
import subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
import data as D

URL = "https://openml.org/data/v1/download/21578917/public_procurement.arff"

if __name__ == "__main__":
    D.DATA.mkdir(exist_ok=True)
    raw = D.DATA / "ted.arff"
    if not raw.exists():
        subprocess.run(["curl", "-sfL", "--retry", "3", "-o", str(raw), URL], check=True)
    d = D.read_arff(raw)
    assert len(d) > 500_000, f"only {len(d)} rows, download looks cut off"
    d.to_parquet(D.AWARDS)
    print("saved", len(d), "award rows")
