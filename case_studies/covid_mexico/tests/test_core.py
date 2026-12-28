import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
from data import censor_curve, y14
from nbutil import brier_skill, rate_ci


def mk(t, dead, fu=None):
    t = np.array(t); return pd.DataFrame({"t": t, "dead": np.array(dead, bool), "fu": t if fu is None else np.array(fu)})


def test_censor_curve_is_one_when_nobody_is_censored():
    d = mk([3, 5, 7, 9], [True] * 4); assert np.allclose(censor_curve(d), 1.0)


def test_censor_curve_drops_when_people_are_censored():
    d = mk([2, 4, 6, 8, 10, 12], [False, False, True, True, True, True]); G = censor_curve(d)
    assert G[1] == 1.0 and G[4] < 1.0 and np.all(np.diff(G) <= 1e-12)


def test_unlabelled_rows_get_zero_weight():
    d = mk([3, 20, 5], [False, False, True], fu=[3, 20, 5]); G = censor_curve(d); y, w = y14(d, G)
    assert w[0] == 0 and w[1] > 0 and w[2] > 0 and y[2] == 1 and y[1] == 0


def test_late_death_is_not_a_14_day_death():
    d = mk([20], [True]); y, w = y14(d, np.ones(61)); assert y[0] == 0 and w[0] > 0


def test_brier_skill_is_zero_for_the_base_rate_and_positive_for_a_good_score():
    rs = np.random.RandomState(0); p = rs.rand(5000); y = (rs.rand(5000) < p).astype(float)
    assert abs(brier_skill(y, np.full(5000, y.mean()))) < 1e-9 and brier_skill(y, p) > 0.1


def test_wilson_range_stays_in_zero_one():
    p, lo, hi = rate_ci([0, 5, 10], [10, 10, 10]); assert lo.min() >= 0 and hi.max() <= 1 and (lo <= p).all() and (p <= hi).all()
