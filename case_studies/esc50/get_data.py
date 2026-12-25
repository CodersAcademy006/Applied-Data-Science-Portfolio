"""Download ESC-50 (2,000 five-second clips, CC BY-NC 3.0). No raw data is committed.
  python get_data.py            full: the GitHub zip (about 600 MB) -> data/ESC-50-master/
  python get_data.py --sample   100 clips (10 classes x 10 clips, 2 per official fold) -> data/sample/, for smoke runs on a small machine"""
import subprocess, sys, zipfile
from pathlib import Path
import pandas as pd

BASE = "https://raw.githubusercontent.com/karoldvl/ESC-50/master"
ZIP = "https://github.com/karoldvl/ESC-50/archive/master.zip"
DATA = Path(__file__).resolve().parent / "data"
SAMPLE_CLASSES = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]      # two classes from each of the five groups of the ESC-50 class list
PER_FOLD = 2


def curl(url, dest, limit=900):
    dest.parent.mkdir(parents=True, exist_ok=True)
    # curl uses the system certificate store (python's ssl fails on some Macs)
    subprocess.run(["curl", "-sSL", "--fail", "--retry", "3", "--max-time", str(limit), "-o", str(dest), url], check=True)


def full():
    root = DATA / "ESC-50-master"
    if (root / "meta" / "esc50.csv").exists() and len(list((root / "audio").glob("*.wav"))) >= 1000:
        print("already downloaded:", len(list((root / "audio").glob("*.wav"))), "clips"); return
    zp = DATA / "esc50.zip"; curl(ZIP, zp, 1800)
    zipfile.ZipFile(zp).extractall(DATA); zp.unlink()
    n = len(list((root / "audio").glob("*.wav")))
    print("clips:", n)
    assert n >= 1000, f"expected about 2000 clips, found {n}"          # loose on purpose: print the real count, do not trust memory


def sample():
    root = DATA / "sample"
    curl(f"{BASE}/meta/esc50.csv", root / "meta" / "esc50.csv")
    m = pd.read_csv(root / "meta" / "esc50.csv")
    pick = m[m.target.isin(SAMPLE_CLASSES)].groupby(["target", "fold"]).head(PER_FOLD)
    for fn in pick.filename:
        if not (root / "audio" / fn).exists(): curl(f"{BASE}/audio/{fn}", root / "audio" / fn, 120)
    print(f"sample: {len(pick)} clips, {pick.target.nunique()} classes, folds {sorted(pick.fold.unique())}")


if __name__ == "__main__":
    sample() if "--sample" in sys.argv else full()
