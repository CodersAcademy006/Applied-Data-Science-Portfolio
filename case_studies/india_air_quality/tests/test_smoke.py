import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from aq import runs, make_mask, features, rule_predictions, city_rules, lockdown_specs


def toy(days=800):
    idx = pd.date_range("2018-01-01", periods=days)
    r = np.random.default_rng(0)
    base = 50 + 20 * np.sin(np.arange(days) / 58)
    w = pd.DataFrame({s: base * f * np.exp(r.normal(0, .05, days)) for s, f in [("a", 1.0), ("b", 1.2), ("c", 0.8)]}, index=idx)
    alive = w.notna()
    city = pd.Series(["X", "X", "Y"], index=w.columns)
    return w, alive, city


def test_runs():
    start, n = runs([True, True, False, True])
    assert list(start) == [0, 3] and list(n) == [2, 1]


def test_mask_hides_only_observed_cells_inside_the_dates():
    w, _, _ = toy()
    w.iloc[10:20, 0] = np.nan
    h = make_mask(w, [1, 5, 30], w.index[0], w.index[399], frac=0.2)
    assert not h[10:20, 0].any() and not h[400:].any() and 0.15 < h[:400].mean() < 0.3


def test_a_hidden_value_cannot_leak_into_its_own_clues():
    w, alive, city = toy()
    h = make_mask(w, [3, 10], w.index[0], w.index[-1], frac=0.1)
    X1, m1 = features(w, alive, city, h)
    changed = w.mask(h, w * 100)
    X2, m2 = features(changed, alive, city, h)
    pd.testing.assert_frame_equal(X1, X2)
    assert not np.allclose(m1.y, m2.y)


def test_rules_always_give_a_number():
    w, alive, city = toy()
    X, _ = features(w, alive, city, make_mask(w, [3], w.index[0], w.index[-1]))
    assert all(np.isfinite(p).all() for p in rule_predictions(X).values())


def test_city_rules_and_lockdown_on_a_known_drop():
    w, alive, city = toy(912)
    w.loc["2020-03-25":"2020-05-31"] = w.loc["2019-03-25":"2019-05-31"].to_numpy() * 0.5
    cd = w.T.groupby(city).mean().T.stack().rename("PM2.5").reset_index()
    cd.columns = ["Date", "City", "PM2.5"]
    T = city_rules(w, alive, city, cd)
    assert T.loc["X", "all station-days"] > T.loc["Y", "all station-days"]
    spec = lockdown_specs(w, city, cd)
    plain = spec[~spec.baseline.str.contains("adjusted") & (spec.baseline == "2019")]
    assert np.allclose(plain.change, -50, atol=0.5)
