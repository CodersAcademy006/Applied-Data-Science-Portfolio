import os, sys, pathlib
os.environ["NYC_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, pytest
import data as D, features as F, models as M, zones as Z
pytestmark = pytest.mark.skipif(not D.RAW.exists() or not (Z.ZONES / "taxi_zone_lookup.csv").exists(), reason="run: python get_data.py --sample")


def test_rules_waterfall_adds_up():
    raw = D.load_raw(); audit, mask = D.audit(raw); clean, log = D.clean(raw)
    assert len(audit) == len(D.rules(raw)) == 16
    assert len(clean) == len(raw) - log["removed here"].sum()
    assert (clean.dur_min >= 1).all() and (clean.dur_min <= 180).all() and (clean.trip_distance > 0).all() and (clean.fare_amount > 0).all()
    assert clean.pulocationid.between(1, 263).all() and not clean.duplicated().any()


def test_split_is_time_ordered():
    raw = D.load_raw(); clean, _ = D.clean(raw); sp = D.time_split(clean); t = clean.tpep_pickup_datetime
    assert t[sp == "train"].max() <= t[sp == "tune"].min() <= t[sp == "tune"].max() <= t[sp == "exam"].min()


def test_zones_and_features():
    zt, polys = Z.load_zones()
    assert len(polys) == 263 and zt[zt.id <= 263].cx.notna().all() and zt.cx.isna().sum() == 2
    d, _ = F.build(exam=False) if D.CLEAN.exists() else (None, None)
    if d is None:
        c, _ = D.clean(D.load_raw()); d = F.add_features(c, zt)
    assert "exam" not in set(d.get("split", []))
    assert d.dist_c.notna().mean() > .95 and (d.rush.isin([0, 1])).all() and np.isfinite(d.y_log).all()
    assert d.tip_share[d.payment_type == 2].dropna().lt(.01).mean() > .95            # cash tips are recorded as ~zero: the trap


def test_baselines_and_models_beat_nothing_silly():
    zt, _ = Z.load_zones(); c, _ = D.clean(D.load_raw()); d = F.add_features(c, zt)
    tr, te = d.iloc[: int(.7 * len(d))], d.iloc[int(.7 * len(d)):]
    b = M.baselines()["median by pickup zone"].fit(tr, tr.y_log.values); s0 = M.dur_scores(te.y_log.values, b.predict(te))
    same = M.baselines()["same guess for everyone (median)"].fit(tr, tr.y_log.values); s1 = M.dur_scores(te.y_log.values, same.predict(te))
    assert s0["MAE min"] <= s1["MAE min"] * 1.05
    m = M.lgbm(n_estimators=60).fit(F.as_model_frame(tr, F.BOOK), tr.y_log); p = m.predict(F.as_model_frame(te, F.BOOK))
    assert M.dur_scores(te.y_log.values, p)["MAE min"] < s1["MAE min"]
    X = F.as_model_frame(te, F.BOOK)
    pdp = M.partial_dependence(m, X, "hour", [3, 18]); assert len(pdp) == 2 and np.isfinite(pdp).all()
    pi = M.permutation_importance(m, X, te.y_log.values, {"geometry": ["dist_c", "dx", "dy"], "pax": ["pax"]}, lambda y, q: float(np.mean(np.abs(np.exp(q) - np.exp(y)))), n_rep=1)
    assert pi.feature.iloc[0] == "geometry"
    contrib = m.predict(X, pred_contrib=True); assert np.allclose(contrib.sum(axis=1), m.predict(X), atol=1e-3)


def test_folds_and_formula():
    c, _ = D.clean(D.load_raw()); c = c.sort_values("tpep_pickup_datetime").reset_index(drop=True)
    for tr, va in M.time_folds(c): assert c.tpep_pickup_datetime.iloc[tr].max() <= c.tpep_pickup_datetime.iloc[va].min()
    f = M.meter_formula(pd.DataFrame({"dur_min": [10., 5.], "trip_distance": [1., 5.]}))
    assert np.allclose(f, [3 + .7 * 10, 3 + .7 * 25])
    pt, lo, hi = M.bootstrap(lambda y: float(np.mean(y)), 100, 50, y=np.arange(100.)); assert lo <= pt <= hi
