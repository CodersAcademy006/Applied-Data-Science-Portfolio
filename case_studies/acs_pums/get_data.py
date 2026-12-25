"""Download one state of the ACS PUMS person file from the Census Bureau and cache the columns we use as parquet.

  python get_data.py          full state file -> data/acs_<state>.parquet, plus data/sample.parquet (at most 10,000 rows)
  ACS_STATE=pa (default)      two-letter state code, ACS_YEAR=2024 (default)

The 1-Year person file for Pennsylvania is a 23 MB zip (94 MB csv). Other states work too (California is 70 MB zipped).
Nothing from the raw download is committed: data/ is gitignored.
"""
import os, subprocess, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd

STATE, YEAR = os.environ.get("ACS_STATE", "pa").lower(), os.environ.get("ACS_YEAR", "2024")
URL = f"https://www2.census.gov/programs-surveys/acs/data/pums/{YEAR}/1-Year/csv_p{STATE}.zip"
DATA = Path(__file__).resolve().parent / "data"
PQ, SAMPLE = DATA / f"acs_{STATE}_{YEAR}.parquet", DATA / "sample.parquet"
KEEP = ["SERIALNO", "SPORDER", "PUMA", "ADJINC", "PWGTP", "AGEP", "SEX", "RAC1P", "HISP", "NATIVITY", "CIT", "MAR", "SCHL", "DIS",
        "ENG", "POVPIP", "ESR", "COW", "WKHP", "WKWN", "WKL", "WAGP", "PERNP", "PINCP", "SEMP", "INTP", "OCCP", "INDP",
        "JWTRNS", "JWMNP", "JWRIP", "JWAP", "POWPUMA", "POWSP", "FWAGP", "FJWMNP", "FJWTRNSP", "FOCCP", "FWKHP", "FSCHLP"]
REPS = [f"PWGTP{i}" for i in range(1, 81)]
STR_COLS = {"SERIALNO": str, "OCCP": str, "INDP": str}


def download():
    DATA.mkdir(exist_ok=True)
    zp = DATA / f"csv_p{STATE}.zip"
    if not zp.exists():
        # curl uses the system certificate store (python's ssl fails on some Macs)
        subprocess.run(["curl", "-sSL", "--fail", "--max-time", "900", "-o", str(zp), URL], check=True)
    print("zip", zp.stat().st_size // 1_000_000, "MB")
    with zipfile.ZipFile(zp) as z:
        name = [n for n in z.namelist() if n.startswith("psam_p") and n.endswith(".csv")][0]
        with z.open(name) as f:
            df = pd.read_csv(f, usecols=KEEP + REPS, dtype=STR_COLS)
    zp.unlink()
    return df


def household_bucket(serialno, k):
    """Stable bucket 0..k-1 for each household id (same function is used for the exam split)."""
    return (pd.util.hash_array(serialno.astype(str).to_numpy()) % np.uint64(k)).astype(int)


def main():
    if PQ.exists():
        print("already cached:", PQ.name); df = pd.read_parquet(PQ, columns=["PWGTP"])
    else:
        df = download()
        # sanity checks: print real numbers, assert loosely
        assert len(df) > 1000 and all(c in df.columns for c in REPS), "unexpected file layout"
        assert df.ADJINC.nunique() == 1, "ADJINC should be one number for a 1-Year file"
        df[REPS] = df[REPS].astype("float32")
        df[[c for c in KEEP if c not in STR_COLS and c not in ("SEX",)]] = df[[c for c in KEEP if c not in STR_COLS and c not in ("SEX",)]].astype("float64")
        df.to_parquet(PQ)
        print(f"{STATE.upper()} {YEAR}: {len(df)} person rows, estimated population {df.PWGTP.sum():,.0f}, households {df.SERIALNO.nunique()}")
    full = pd.read_parquet(PQ)
    # smoke sample: whole households (about 1 in 7), at most 10,000 rows
    s = full[household_bucket(full.SERIALNO, 7) == 0].head(10_000)
    s.to_parquet(SAMPLE)
    print("sample rows:", len(s), "->", SAMPLE.name)


if __name__ == "__main__":
    main()
