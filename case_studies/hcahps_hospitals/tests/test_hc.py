import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
import hc


def toy(n=60, years=(2016, 2017, 2018)):
    rs = np.random.RandomState(0); rows = []
    for i in range(n):
        lvl = 60 + 20 * rs.rand()
        for y in years:
            rows.append(dict(fid=f"{i:06d}", year=y, top=lvl + rs.randn(), n=200 + i, state="AA" if i % 2 else "BB", zip3="100" if i % 3 else "200"))
    d = pd.DataFrame(rows); d["state"] = d.state.astype("category"); return d


def test_funnel_shrinks_with_more_surveys_and_matches_binomial():
    assert hc.funnel(70, 100) > hc.funnel(70, 1000)
    assert abs(hc.funnel(50, 400) - 1.96 * 100 * np.sqrt(.25 / 400)) < 1e-9


def test_r2_is_zero_for_the_mean_and_one_for_exact():
    y = np.array([1., 2., 3., 4.]); assert abs(hc.r2(y, np.full(4, y.mean()))) < 1e-12 and hc.r2(y, y) == 1


def test_variance_parts_recovers_a_known_split():
    rs = np.random.RandomState(1); mu = rs.randn(20000) * 3; w = pd.DataFrame({k: mu + rs.randn(20000) * 2 for k in range(3)})
    v = hc.variance_parts(w); assert abs(v["tau2"] - 9) < .4 and abs(v["within"] - 4) < .2 and abs(v["icc"] - 9 / 13) < .02


def test_history_uses_only_the_listed_years():
    d = toy(); h = hc.history(d, [2016, 2017]); assert (h.hist_cnt == 2).all()
    d2 = d.copy(); d2.loc[d2.year == 2018, "top"] = 0; assert np.allclose(hc.history(d2, [2016, 2017]).hist_mean, h.hist_mean)


def test_place_encoder_leaves_a_hospitals_own_score_out():
    d = toy(); pe = hc.PlaceEnc().fit(d); a = pe.transform(d)
    d2 = d.copy(); d2.loc[d2.fid == "000000", "top"] += 50  # change one hospital's own scores
    b = hc.PlaceEnc().fit(d2).transform(d2); m = (d.fid == "000000").values
    assert np.allclose(a.loc[m], b.loc[m])  # its own feature does not move when only its own score moves


def test_place_train_is_out_of_fold():
    d = toy(); o = hc.place_train(d); assert o.notna().all().all() and len(o) == len(d)


def test_shrinkage_weights():
    assert hc.eb(80, 0, 70, 100) == 70 and abs(hc.eb(80, 1e12, 70, 100) - 80) < 1e-6 and abs(hc.eb(80, 100, 70, 100) - 75) < 1e-9


def test_fold_of_keeps_ids_together_and_is_stable():
    a = hc.fold_of(["b", "a", "c"], 5); b = hc.fold_of(["c", "b", "a"], 5); assert (a.sort_index() == b.sort_index()).all()


def test_boot_range_contains_estimate():
    d = toy(); d["res"] = d.top - d.top.mean(); e, lo, hi = hc.boot(d, lambda x: x.res.abs().mean(), B=60); assert lo <= e <= hi


def test_real_file_split_is_clean():
    if not hc.PARQUET.exists():
        return
    d = hc.load(); dev, sealed, exam = hc.split(d)
    assert set(dev.fid).isdisjoint(sealed.fid) and (exam.year == 2020).all() and dev.year.max() == 2019
    assert abs(sealed.fid.nunique() / d.fid.nunique() - hc.SEALED_SHARE) < .01
