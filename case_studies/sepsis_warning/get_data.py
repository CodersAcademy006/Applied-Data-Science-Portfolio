"""Fetch the PhysioNet/CinC 2019 sepsis training data (CC BY 4.0) into data/ and check it.

Source: https://physionet.org/content/challenge-2019/1.0.0/
PhysioNet ships one small file per patient (40,336 files). The Kaggle copy salikhussaini49/prediction-of-sepsis packs
the same rows into one CSV, so I take that and spot-check a few patients against the PhysioNet files.
Patient ids below 100000 are hospital A (training_setA), the rest are hospital B (training_setB).
"""
import io, ssl, subprocess, sys, urllib.request, zipfile
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
SLUG = "salikhussaini49/prediction-of-sepsis"
OUT = DATA / "sepsis.parquet"
BASE = "https://physionet.org/files/challenge-2019/1.0.0/training"
CA = "/etc/ssl/cert.pem"   # the python.org build on macOS ships without root certificates
CHECK = [1, 17072, 100001, 110000, 120000]


def check(d):
    assert d.Patient_ID.nunique() == 40336 and len(d) == 1552210, "unexpected size"
    ctx = ssl.create_default_context(cafile=CA if Path(CA).exists() else None)
    for pid in CHECK:
        url = f"{BASE}/training_set{'B' if pid >= 100000 else 'A'}/p{pid:06d}.psv"
        try:
            raw = urllib.request.urlopen(url, context=ctx, timeout=60).read()
        except OSError as e:
            print("spot check skipped (no network):", e)
            return
        r = pd.read_csv(io.BytesIO(raw), sep="|")
        mine = d[d.Patient_ID == pid].sort_values("ICULOS")[r.columns]
        assert np.allclose(r.values.astype(float), mine.values.astype(float), equal_nan=True, rtol=1e-5), pid
    print(f"spot check: {len(CHECK)} patients match the PhysioNet files")


def main():
    DATA.mkdir(exist_ok=True)
    if OUT.exists():
        d = pd.read_parquet(OUT)
    else:
        csv = DATA / "Dataset.csv"
        if not csv.exists():
            subprocess.run(["kaggle", "datasets", "download", "-d", SLUG, "-p", str(DATA)], check=True)
            with zipfile.ZipFile(DATA / "prediction-of-sepsis.zip") as z:
                for name in ["Dataset.csv", "LICENSE.txt"]:
                    z.extract(name, DATA)
        d = pd.read_csv(csv, index_col=0)
        d = d.sort_values(["Patient_ID", "ICULOS"]).reset_index(drop=True)
        d = d.astype({c: "float32" for c in d.columns if c != "Patient_ID"})
        check(d)
        d.to_parquet(OUT)
    print(f"{OUT.name}: {OUT.stat().st_size / 1e6:.1f} MB, {len(d):,} patient-hours, {d.Patient_ID.nunique():,} patients, {d.shape[1]} columns")


if __name__ == "__main__":
    sys.exit(main())
