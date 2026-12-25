"""Features for the price model. Nothing here looks at the price, so it cannot leak the answer."""
import numpy as np
import pandas as pd
from data import POST_YEAR

COND = {"new": 5, "like new": 4, "excellent": 3, "good": 2, "fair": 1, "salvage": 0}
CAT_RAW = ["manufacturer", "fuel", "transmission", "drive", "type", "paint_color", "title_status", "size", "state", "condition"]
CATS = CAT_RAW + ["model_g"]
NUMS = ["age", "odometer", "miles_per_year", "cylinders_n", "cond_rank", "lat", "long", "desc_len", "has_vin", "has_image", "n_missing", "dow", "hour"]
OPTIONAL = ["condition", "cylinders", "drive", "size", "type", "paint_color", "fuel", "transmission", "title_status", "VIN", "manufacturer"]
GROUPS = {   # used by the ablation: what each group of columns tells the model
    "age": ["age"], "mileage": ["odometer", "miles_per_year"], "brand and model": ["manufacturer", "model_g"],
    "condition and title": ["condition", "cond_rank", "title_status"], "location": ["state", "lat", "long"],
    "body and engine": ["type", "drive", "fuel", "transmission", "cylinders_n", "size", "paint_color"],
    "listing habits": ["desc_len", "has_vin", "has_image", "n_missing", "dow", "hour"]}


def fit_vocab(dev, top=200):
    """The most common model names in the development rows. Everything rarer becomes 'other'."""
    return list(dev.model.value_counts().head(top).index)


def add_features(d, vocab):
    f = pd.DataFrame(index=d.index)
    f["age"] = (POST_YEAR - d.year).clip(lower=0)
    f["odometer"] = d.odometer
    f["miles_per_year"] = d.odometer / f.age.clip(lower=1)
    f["cylinders_n"] = d.cylinders.astype("string").str.extract(r"(\d+)", expand=False).astype(float)
    f["cond_rank"] = d.condition.astype("string").map(COND).astype(float)
    f["lat"], f["long"] = d.lat, d.long
    f["desc_len"] = d.desc_len
    f["has_vin"] = d.VIN.notna().astype(int)
    f["has_image"] = d.has_image.astype(int)
    f["n_missing"] = d[OPTIONAL].isna().sum(axis=1)
    f["dow"], f["hour"] = d.posting_date.dt.day_of_week, d.posting_date.dt.hour
    for c in CAT_RAW:
        f[c] = d[c].astype(object).where(d[c].notna(), np.nan)
    m = d.model.astype(object)
    f["model_g"] = m.where(m.isin(vocab), "other").where(d.model.notna(), np.nan)
    return f[CATS + NUMS]


def split_exam(df, frac=0.15):
    """Exam = the newest listings (last 15% by posting time). Dev = older listings, minus any car that also appears in the exam
    (same VIN or same make/model/year/mileage group), so the exam cars are really unseen."""
    cut = df.posting_date.quantile(1 - frac)
    exam = df[df.posting_date >= cut]
    dev = df[(df.posting_date < cut) & ~df.grp.isin(set(exam.grp))]
    return dev, exam, cut
