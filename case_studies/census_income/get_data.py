"""Download Census-Income (KDD) from UCI, name the columns and cache train and test as parquet.

  python get_data.py            full: 199,523 train rows + 99,762 test rows -> data/train.parquet, data/test.parquet (run on Kaggle)
  python get_data.py --sample   20,000 train rows + 8,000 test rows (random) -> data/sample_train.parquet, data/sample_test.parquet,
                                for quick code checks on a small machine

The official file has no header row. The label is "- 50000." or "50000+." (trailing dot removed here).
"""
import subprocess, sys, tarfile, zipfile
from pathlib import Path
import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/117/census+income+kdd.zip"
DATA = Path(__file__).resolve().parent / "data"
EXPECT = {"train": 199_523, "test": 99_762}
# order taken from census-income.names: the instance weight is the 25th column (index 24), the label is last
COLS = ["age", "class_of_worker", "industry_code", "occupation_code", "education", "wage_per_hour", "enrolled_in_school",
        "marital_status", "major_industry", "major_occupation", "race", "hispanic_origin", "sex", "union_member",
        "unemployment_reason", "employment_status", "capital_gains", "capital_losses", "dividends", "tax_filer_status",
        "prev_region", "prev_state", "household_detail", "household_summary", "weight", "migration_msa", "migration_region",
        "migration_within_region", "same_house_1y", "migration_sunbelt", "num_employer", "family_under_18",
        "father_birth_country", "mother_birth_country", "own_birth_country", "citizenship", "own_business",
        "veterans_questionnaire", "veterans_benefits", "weeks_worked", "year", "label"]


def download():
    DATA.mkdir(exist_ok=True)
    tgz, zp = DATA / "census.tar.gz", DATA / "census.zip"
    if tgz.exists():
        return tgz
    # curl uses the system certificate store (python's ssl fails on some Macs)
    subprocess.run(["curl", "-fsSL", "--max-time", "600", "-o", str(zp), URL], check=True)
    tgz.write_bytes(zipfile.ZipFile(zp).read("census.tar.gz")); zp.unlink()
    return tgz


def read(tgz, member):
    with tarfile.open(tgz) as t:
        # keep_default_na=False: "NA" is a real answer in hispanic_origin and "?" is kept as text so the audit can count it
        df = pd.read_csv(t.extractfile(member), header=None, names=COLS, skipinitialspace=True, keep_default_na=False)
    df["label"] = df["label"].str.strip().str.rstrip(".")
    return df


def check(df, split):
    assert len(df) == EXPECT[split], f"{split}: {len(df)} rows, expected {EXPECT[split]}"
    assert set(df.label.unique()) == {"- 50000", "50000+"}, df.label.unique()
    assert df.weight.gt(0).all()


def main():
    tgz = download()
    sample = "--sample" in sys.argv
    for split, member in (("train", "census-income.data"), ("test", "census-income.test")):
        df = read(tgz, member)
        check(df, split)
        if sample:
            df = df.sample(20_000 if split == "train" else 8_000, random_state=0).reset_index(drop=True)
        out = DATA / (f"sample_{split}.parquet" if sample else f"{split}.parquet")
        df.to_parquet(out)
        print(f"{split}: {len(df):,} rows, {df.shape[1]} columns -> {out.name}")


if __name__ == "__main__":
    main()
