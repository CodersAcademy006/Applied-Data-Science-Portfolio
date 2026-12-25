"""Download the Hotel Booking Demand file with the Kaggle CLI and check it."""
import subprocess, sys
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
F = DATA / "hotel_bookings.csv"

if not F.exists():
    subprocess.run(["kaggle", "datasets", "download", "-d", "jessemostipak/hotel-booking-demand", "-p", str(DATA), "--unzip"], check=True)
df = pd.read_csv(F)
size_mb = F.stat().st_size / 1e6
print(f"{F.name}: {size_mb:.1f} MB, {len(df):,} rows, {df.shape[1]} columns")
assert len(df) == 119390 and df.shape[1] == 32, "unexpected shape"
