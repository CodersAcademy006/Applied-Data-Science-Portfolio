"""Build data/hospital_year.parquet from the Kaggle download (abrambeyer/us-hospital-customer-satisfaction-20162020, licence CC0).

The raw file is "long": one row per hospital, per survey question, per year (about 250,000 rows a year). This script
reads each year straight from the zip (nothing is unpacked, the Mac has little disk), keeps one number per question
and gives one row per hospital and year.

Download once (needs the official Kaggle CLI logged in):
  kaggle datasets download -d abrambeyer/us-hospital-customer-satisfaction-20162020 -p data/raw
"""
import sys, zipfile, subprocess
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RAW = HERE / "data" / "raw" / "us-hospital-customer-satisfaction-20162020.zip"
OUT = HERE / "data" / "hospital_year.parquet"
ID = ["Facility ID", "Facility Name", "City", "State", "ZIP Code", "County Name", "Year", "Start Date", "End Date",
      "Hospital Type", "Hospital Ownership", "Emergency Services", "Meets criteria for promoting interoperability of EHRs",
      "Number of Completed Surveys", "Survey Response Rate Percent"]
CMS = ["Hospital overall rating", "Mortality national comparison", "Safety of care national comparison",
       "Readmission national comparison", "Patient experience national comparison", "Effectiveness of care national comparison",
       "Timeliness of care national comparison", "Efficient use of medical imaging national comparison"]
VAL = ["HCAHPS Measure ID", "Patient Survey Star Rating", "HCAHPS Answer Percent", "HCAHPS Linear Mean Value"]


def one_year(zf, name):
    parts = []
    with zf.open(name) as fh:
        for ch in pd.read_csv(fh, usecols=ID + CMS + VAL, dtype=str, chunksize=100_000):
            parts.append(ch)
    d = pd.concat(parts)
    m = d["HCAHPS Measure ID"]
    star = m.str.endswith("STAR_RATING")
    lin = m.str.endswith("LINEAR_SCORE")
    d["v"] = np.where(star, d["Patient Survey Star Rating"], np.where(lin, d["HCAHPS Linear Mean Value"], d["HCAHPS Answer Percent"]))
    d["v"] = pd.to_numeric(d["v"], errors="coerce")  # "Not Available" and "Not Applicable" become NaN
    wide = d.pivot_table(index="Facility ID", columns="HCAHPS Measure ID", values="v", aggfunc="first")
    first = d.drop_duplicates("Facility ID").set_index("Facility ID")[[c for c in ID + CMS if c != "Facility ID"]]
    return first.join(wide).reset_index()


def main():
    if not RAW.exists():
        print("zip missing, downloading with the Kaggle CLI")
        subprocess.run(["kaggle", "datasets", "download", "-d", "abrambeyer/us-hospital-customer-satisfaction-20162020", "-p", str(RAW.parent)], check=True)
    if not OUT.exists():
        zf = zipfile.ZipFile(RAW)
        frames = [one_year(zf, n) for n in sorted(zf.namelist())]
        df = pd.concat(frames, ignore_index=True)
        for c in ["Year", "Number of Completed Surveys", "Survey Response Rate Percent"]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df["ZIP Code"] = df["ZIP Code"].str.zfill(5)
        df.to_parquet(OUT)
    df = pd.read_parquet(OUT)
    print(f"{OUT.name}: {OUT.stat().st_size/1e6:.1f} MB, {len(df)} hospital-years, {df['Facility ID'].nunique()} hospitals, {df.shape[1]} columns")
    print(df.groupby("Year").size().to_dict())
    assert df["Year"].nunique() == 5 and len(df) > 20000


if __name__ == "__main__":
    sys.exit(main())
