"""Fetch dataset_phishing.csv (Kaggle: shashwatwork/web-page-phishing-detection-dataset, CC BY 4.0) into data/ and check its shape.

On a Kaggle kernel the dataset is attached as an input and is copied from /kaggle/input.
Elsewhere the Kaggle command line tool is used (needs ~/.kaggle credentials).
"""
import subprocess, sys, zipfile, shutil
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
CSV = DATA / "dataset_phishing.csv"
SLUG = "shashwatwork/web-page-phishing-detection-dataset"


def main():
    DATA.mkdir(exist_ok=True)
    if not CSV.exists():
        hit = next(Path("/kaggle/input").rglob("dataset_phishing.csv"), None) if Path("/kaggle/input").exists() else None
        if hit:
            shutil.copy(hit, CSV)
        else:
            subprocess.run(["kaggle", "datasets", "download", "-d", SLUG, "-p", str(DATA)], check=True)
            z = DATA / "web-page-phishing-detection-dataset.zip"
            zipfile.ZipFile(z).extractall(DATA); z.unlink()
    with open(CSV) as f:
        header = f.readline().strip().split(","); rows = sum(1 for _ in f)
    print(f"{CSV.name}: {CSV.stat().st_size/1e6:.1f} MB, {rows} rows, {len(header)} columns")
    assert rows == 11430 and len(header) == 89, "unexpected shape"
    assert header[0] == "url" and header[-1] == "status"


if __name__ == "__main__":
    sys.exit(main())
