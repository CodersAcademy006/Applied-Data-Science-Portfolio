import os, sys, pathlib
os.environ["SO_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, pytest
import data, features, models

pytestmark = pytest.mark.skipif(not data.RAW.exists(), reason="run: python get_data.py --sample")


@pytest.fixture(scope="module")
def tab():
    raw, d = data.load_prepared()
    t, log = data.pay_table(d)
    return raw, d, t, log


def test_cleaning_log_only_shrinks(tab):
    _, d, t, log = tab
    assert log.rows_left.is_monotonic_decreasing and log.rows_left.iloc[0] == len(d)
    assert (t.usd.between(1000, 1_000_000)).all() and t.country.notna().all()


def test_multi_hot_unanswered_is_nan_not_zero():
    s = pd.Series(["a;b", None, "b"])
    h = data.multi_hot(s, "x")
    assert h.loc[1].isna().all() and h.loc[0].sum() == 2 and h.loc[2].sum() == 1


def test_org_size_and_age():
    assert data.org_size("Just me - I am a freelancer") == 1 and data.org_size("1,000 to 4,999 employees") > 1000
    assert data.parse_range_mid("35-44 years old")[0] == 39.5 and np.isnan(data.parse_range_mid("Prefer not to say")[0])


def test_split_disjoint_and_stable(tab):
    t = tab[2]; dev, ex = data.split(t); dev2, _ = data.split(t)
    assert not set(dev.resp) & set(ex.resp) and len(dev) + len(ex) == len(t) and (dev.resp.values == dev2.resp.values).all()


def test_shrinkage_limits():
    c = np.array(list("aaaabbbbc")); y = np.array([0.5, 1.5, 0.5, 1.5, 2.5, 3.5, 2.5, 3.5, 9.0])
    raw = models.Shrunk(0).fit(c, y); big = models.Shrunk(1e9).fit(c, y)
    assert raw.table["c"] == 9.0 and abs(big.table["c"] - y.mean()) < 1e-3
    eb = models.Shrunk("eb").fit(c, y); assert abs(eb.table["c"] - y.mean()) < abs(9.0 - y.mean())   # the 1-row country is pulled in


def test_oof_encoding_never_uses_own_label():
    rng = np.random.RandomState(0); c = rng.choice(list("abcdef"), 300); y = rng.randn(300)
    z = models.Shrunk(0).fit_oof(c, y)
    full = models.Shrunk(0).fit(c, y).transform(c)
    assert not np.allclose(z, full)


def test_pipeline_fits_and_beats_median(tab):
    _, d, t, _ = tab
    dev, ex = data.split(t); v = features.make_vocab(dev); X = features.build(dev, v); y = dev.ly.values
    f = models.folds_of(len(dev), 3)
    r, oof = models.cv_run(lambda: models.WithCountry(models.lgbm(n_estimators=60), "eb"), X, y, dev.country.values, f)
    base = np.mean(np.abs(y - np.median(y)))
    assert r.mae_log.mean() < base
    assert not np.isnan(oof).any()


def test_cqr_returns_wider_or_equal_band(tab):
    _, d, t, _ = tab
    dev, ex = data.split(t); v = features.make_vocab(dev); X = features.build(dev, v); y = dev.ly.values; c = dev.country.values
    i = np.arange(len(dev)); tr, cal, te = i[:2000], i[2000:3000], i[3000:3400]
    (lo, hi), (lo2, hi2), q = models.cqr(X.iloc[tr], y[tr], c[tr], X.iloc[cal], y[cal], c[cal], X.iloc[te], c[te])
    assert (hi >= lo - 1e-9).all() and (hi2 - lo2 >= hi - lo - 1e-9).all() or q < 0
