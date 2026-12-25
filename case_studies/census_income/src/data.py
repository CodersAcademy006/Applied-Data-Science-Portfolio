"""Load and clean Census-Income (KDD). Official train file = development data, official test file = the final exam."""
import os
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SMOKE = os.environ.get("CENSUS_SAMPLE") == "1"          # small real-data sample, only to check that the code runs
PREFIX = "sample_" if SMOKE else ""

# columns holding numbers (the rest are answer codes). own_business, veterans_benefits and year look numeric but are codes.
NUM_RAW = ["age", "wage_per_hour", "capital_gains", "capital_losses", "dividends", "num_employer", "weeks_worked"]
CODE_AS_TEXT = ["industry_code", "occupation_code", "own_business", "veterans_benefits", "year"]
# the three columns people are protected from being judged on; used for the fairness checks
SENSITIVE = ["sex", "race", "hispanic_origin"]
EDU_RANK = {"Children": 0, "Less than 1st grade": 1, "1st 2nd 3rd or 4th grade": 2, "5th or 6th grade": 3, "7th and 8th grade": 4,
            "9th grade": 5, "10th grade": 6, "11th grade": 7, "12th grade no diploma": 8, "High school graduate": 9,
            "Some college but no degree": 10, "Associates degree-occup /vocational": 11, "Associates degree-academic program": 11,
            "Bachelors degree(BA AB BS)": 12, "Masters degree(MA MS MEng MEd MSW MBA)": 13,
            "Prof school degree (MD DDS DVM LLB JD)": 14, "Doctorate degree(PhD EdD)": 14}
AGE_BINS = [-1, 14, 24, 34, 44, 54, 64, 120]
AGE_LABELS = ["0-14", "15-24", "25-34", "35-44", "45-54", "55-64", "65+"]


def load_raw(split):
    """split = 'train' or 'test'. Text answers are kept as they are ('?' is still a '?')."""
    return pd.read_parquet(DATA / f"{PREFIX}{split}.parquet")


def audit(df):
    """Counts of every data-quality issue the notebooks talk about."""
    text = df.select_dtypes(exclude="number").columns.drop("label")
    feats = df.columns.drop(["weight", "label"])
    return {
        "rows": len(df),
        "columns": df.shape[1],
        "cells equal to '?'": int((df[text] == "?").sum().sum()),
        "columns with any '?'": int(((df[text] == "?").sum() > 0).sum()),
        "rows identical to another row in every column but the weight": int(df.duplicated(subset=list(feats)).sum()),
        "rows identical in every column including the weight": int(df.duplicated().sum()),
        "age equal to the maximum": int((df.age == df.age.max()).sum()),
        "capital gains equal to 99999 (a top code)": int((df.capital_gains == 99999).sum()),
        "wage per hour above zero": int((df.wage_per_hour > 0).sum()),
    }


def clean(df):
    """Adds y (1 = income above 50k), turns '?' into a real missing value and adds a group id.
    The group id is the same for people whose answers are identical in every column except the weight.
    Cross-validation keeps each group in one fold, so a lookalike never sits in both train and validation."""
    out = df.copy()
    feats = [c for c in out.columns if c not in ("weight", "label")]
    out["group"] = pd.util.hash_pandas_object(out[feats].astype(str), index=False).values
    out["y"] = (out.label == "50000+").astype(int)
    for c in CODE_AS_TEXT:
        out[c] = out[c].astype(str)
    for c in out.select_dtypes(exclude="number").columns.drop("label"):
        out[c] = out[c].astype(object).where(out[c] != "?", np.nan)
    out["age_band"] = pd.cut(out.age, AGE_BINS, labels=AGE_LABELS).astype(str)
    out["edu_rank"] = out.education.map(EDU_RANK).astype(float)
    out["has_gain"] = (out.capital_gains > 0).astype(int)
    out["has_loss"] = (out.capital_losses > 0).astype(int)
    out["has_div"] = (out.dividends > 0).astype(int)
    out["full_year"] = (out.weeks_worked == 52).astype(int)
    return out


def load_all():
    """(train, test) cleaned. The test frame is the final exam: notebooks 00-02 never look at its labels."""
    return clean(load_raw("train")), clean(load_raw("test"))
