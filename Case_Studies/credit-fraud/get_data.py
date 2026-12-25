"""Download the ULB credit card fraud file with the Kaggle CLI and check it."""
import subprocess, sys
from pathlib import Path
D = Path(__file__).resolve().parent / "data"
F = D / "creditcard.csv"
if not F.exists():
    subprocess.run(["kaggle", "datasets", "download", "-d", "mlg-ulb/creditcardfraud", "-p", str(D), "--unzip"], check=True)
size = F.stat().st_size
with open(F) as fh:
    rows = sum(1 for _ in fh) - 1
print(f"{F.name}: {size/1e6:.1f} MB, {rows} rows")
assert rows == 284807 and 150e6 < size < 152e6, "unexpected file: re-download"
print("ok")
