"""Download the UCI Diabetes 130-US Hospitals zip into data/ and check it."""
import subprocess, sys, zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/296/diabetes+130-us+hospitals+for+years+1999-2008.zip"
DATA = Path(__file__).resolve().parent / "data"
EXPECT = {"diabetic_data.csv": (101766, 50), "IDS_mapping.csv": (None, None)}


def main():
    DATA.mkdir(exist_ok=True)
    if not (DATA / "diabetic_data.csv").exists():
        z = DATA / "d.zip"  # curl: this Python build lacks CA certs
        subprocess.run(["curl", "-fsSL", "--max-time", "180", "-o", str(z), URL], check=True)
        zipfile.ZipFile(z).extractall(DATA); z.unlink()
    p = DATA / "diabetic_data.csv"
    with open(p) as f:
        header = f.readline().strip().split(",")
        rows = sum(1 for _ in f)
    print(f"{p.name}: {p.stat().st_size/1e6:.1f} MB, {rows} rows, {len(header)} columns")
    assert rows == EXPECT["diabetic_data.csv"][0] and len(header) == EXPECT["diabetic_data.csv"][1], "unexpected shape"
    assert "readmitted" in header and "patient_nbr" in header


if __name__ == "__main__":
    sys.exit(main())
