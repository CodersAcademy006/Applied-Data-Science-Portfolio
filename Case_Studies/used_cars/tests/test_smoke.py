import os, sys, pathlib
os.environ["USEDCARS_SAMPLE"] = "1"; os.environ["OMP_NUM_THREADS"] = "1"   # more threads hang on the dev Mac
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import numpy as np, pandas as pd
from data import load_raw, clean, audit, price_reason, odo_reason
from features import add_features, fit_vocab, split_exam, CATS, NUMS
from models import hgb, ridge, forest, MedianRule, BandRule, cv, score


def test_junk_rules():
    p = price_reason([0, 1, 123456789, 1234567890, 111111, 400, 800, 15000, 200000, np.nan])
    assert list(p) == ["zero", "1 to 499 (placeholder or fee)", "ladder digits (123456789)", "ladder digits (123456789)", "repeated digit (111111, 9999999)",
                       "1 to 499 (placeholder or fee)", "ok", "ok", "above 150,000 (not a real car price)", "missing"]


def test_real_looking_prices_survive():
    assert (price_reason([9999, 1111, 2345, 12345, 4500]) == "ok").all()


def test_date_parser():
    import get_data
    d = get_data.parse_dates(pd.Series(["2021-05-04T12:31:18-0500", "junk"]))
    assert d.iloc[0] == pd.Timestamp("2021-05-04 17:31:18") and pd.isna(d.iloc[1])


def test_pipeline():
    raw = load_raw(); df, log = clean(raw)
    assert df.price.between(500, 150000).all() and df.year.between(1990, 2022).all() and not df.duplicated(["price", "year", "manufacturer", "model", "odometer"]).any()
    dev, exam, cut = split_exam(df)
    assert dev.posting_date.max() < cut <= exam.posting_date.min() and not set(dev.grp) & set(exam.grp)
    v = fit_vocab(dev); X = add_features(dev, v); y = dev.y
    assert list(X.columns) == CATS + NUMS
    for m in (hgb(max_iter=30), ridge(), forest(n=10), MedianRule((("manufacturer",),)), BandRule((("manufacturer", "age_band"), ("manufacturer",)))):
        t = cv(m, X, y, dev.grp)
        assert len(t) == 3 and np.isfinite(t.mae).all()
    base = cv(MedianRule(), X, y, dev.grp).r2log.mean()
    assert cv(hgb(max_iter=60), X, y, dev.grp).r2log.mean() > base
