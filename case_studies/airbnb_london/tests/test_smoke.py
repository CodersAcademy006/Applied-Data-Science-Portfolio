import os, sys, pathlib
os.environ["AIRBNB_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from data import load_table, type_listings, clean, audit, parse_price, parse_bath, haversine_km
from features import build, split_exam, make_folds, ladder, GROUPS
from models import XY, gbm, GroupMedian, cv_table, scores


def table():
    c, log = clean(type_listings(load_table("listings")))
    d = build(c); d["split"], eb = split_exam(d)
    return d, eb


def test_parsers():
    assert parse_price(pd.Series(["$1,234.50", None])).iloc[0] == 1234.5
    n, sh, pr = parse_bath(pd.Series(["1.5 shared baths", "Half-bath", "2 baths"]))
    assert list(n) == [1.5, 0.5, 2.0] and list(sh) == [1, 0, 0]
    assert haversine_km(51.5074, -0.1278) < 0.01


def test_clean_and_features():
    d, _ = table()
    assert d["id"].is_unique and d["latitude"].between(51.2, 51.8).all()
    assert (d.loc[d["priced"], "price"] > 10).all()
    for g in ladder().values():
        assert all(c in d.columns for c in g)


def test_exam_is_sealed():
    d, eb = table()
    dev, ex = d[d["split"] == "dev"], d[d["split"] == "exam"]
    assert len(ex) > 0 and set(dev["neighbourhood_cleansed"]).isdisjoint(eb)
    assert set(dev["host_id"].dropna()).isdisjoint(set(ex["host_id"].dropna()))


def test_folds_hold_out_groups():
    d, _ = table(); dev = d[(d["split"] == "dev") & d["priced"]].reset_index(drop=True)
    for scheme, col in (("borough", "neighbourhood_cleansed"), ("host", "host_id")):
        for tr, va in make_folds(dev, scheme):
            assert set(dev[col].iloc[tr].dropna()).isdisjoint(set(dev[col].iloc[va].dropna()))


def test_model_beats_dumb_rule_on_borough_folds():
    d, _ = table(); dev = d[(d["split"] == "dev") & d["priced"]].reset_index(drop=True).head(3000)
    fo = make_folds(dev, "borough"); X, y = XY(dev, ladder()["location"])
    m = cv_table(gbm(n_estimators=60), X, y, fo)
    b = cv_table(GroupMedian(("room_type",)), dev[["room_type"]], y, fo)
    assert m.r2.mean() > b.r2.mean()
    s = scores(np.log([100, 200]), np.log([100, 200])); assert s["r2"] == 1 and s["mdape"] == 0
