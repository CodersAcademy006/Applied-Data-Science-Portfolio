import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from models import dev_rows, mean_dev, gini, lorenz, calib


def test_deviance_is_zero_when_prediction_is_exact():
    y = np.array([0., 1., 2.]); assert mean_dev(y, np.array([1e-12, 1., 2.])) < 1e-9


def test_deviance_prefers_right_total():
    y = np.array([0., 0., 1., 0., 1.])
    assert mean_dev(y, np.full(5, .4)) < mean_dev(y, np.full(5, .1))


def test_gini_is_zero_for_a_flat_ranking_and_positive_for_a_good_one():
    rs = np.random.RandomState(0); e = np.ones(2000); r = rs.rand(2000); y = (rs.rand(2000) < r * .3).astype(float)
    assert abs(gini(y, np.full(2000, .1), e)) < 0.1 and gini(y, r, e) > .2 and gini(y, -r, e) < -.2


def test_flat_prediction_has_exactly_zero_gini_even_if_claims_trend_with_row_order():
    e = np.ones(1000); y = (np.arange(1000) > 700).astype(float)
    assert abs(gini(y, np.full(1000, .1), e)) < 1e-12


def test_calibration_groups_cover_all_rows():
    rs = np.random.RandomState(1); e = rs.rand(1000) + .1; r = rs.rand(1000) + .05; y = rs.poisson(r * e).astype(float)
    c = calib(y, r, e); assert abs(c.e.sum() - e.sum()) < 1e-6 and len(c) == 10
