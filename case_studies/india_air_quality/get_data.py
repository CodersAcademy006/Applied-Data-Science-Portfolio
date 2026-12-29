"""Fetch the Kaggle file rohanrao/air-quality-data-in-india (CPCB readings, CC0) into data/.

Uses the official Kaggle command line tool (needs ~/.kaggle credentials). The 220 MB hourly file is skipped.
"""
import subprocess, zipfile
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
SLUG = "rohanrao/air-quality-data-in-india"
FILES = {"city_day.csv": 29531, "station_day.csv": 108035, "stations.csv": 230}


def main():
    DATA.mkdir(exist_ok=True)
    for name, rows in FILES.items():
        path = DATA / name
        if not path.exists():
            subprocess.run(["kaggle", "datasets", "download", "-d", SLUG, "-f", name, "-p", str(DATA)], check=True)
            z = DATA / (name + ".zip")
            if z.exists():
                with zipfile.ZipFile(z) as zf:
                    zf.extract(name, DATA)
                z.unlink()
        with open(path) as f:
            n = sum(1 for _ in f) - 1
        print(f"{name}: {path.stat().st_size / 1e6:.1f} MB, {n} rows")
        assert n == rows, f"{name}: expected {rows} rows, got {n}"


if __name__ == "__main__":
    main()
