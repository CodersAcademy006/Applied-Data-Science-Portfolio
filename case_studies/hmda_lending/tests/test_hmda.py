import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import hmda


def test_matching_removes_a_gap_that_is_all_mix():
    # cell 0 is easy, cell 1 is hard; the group sits mostly in the hard cell but is treated the same inside each
    cell = np.array([0] * 10 + [1] * 10)
    is_g = np.zeros(20, bool)
    is_g[[0, 10, 11, 12, 13, 14]] = True
    y = np.array([0] * 10 + [1] * 10, float)
    rg, rr, gap, share = hmda.matched(cell, y, is_g, ~is_g)
    assert abs(gap) < 1e-12 and share == 1.0 and rg > y[~is_g].mean()


def test_member_without_a_match_is_dropped():
    rg, rr, gap, share = hmda.matched(np.array([0, 0, 1]), np.array([1.0, 0, 1]), np.array([True, False, True]), np.array([False, True, False]))
    assert share == 0.5 and gap == 1.0


def test_shuffle_null_centres_on_zero_and_flags_a_real_gap():
    cell = np.repeat(np.arange(200), 4)
    is_g = np.tile([True, False, False, False], 200)
    y = is_g.astype(float)  # only group members are denied
    null = hmda.shuffle_null(cell, y, is_g, ~is_g, draws=500)
    assert abs(null.mean()) < 0.03 and null.max() < hmda.matched(cell, y, is_g, ~is_g)[2]


def test_e_value():
    assert abs(hmda.e_value(2.0) - (2 + 2 ** 0.5)) < 1e-12
    assert hmda.e_value(0.5) == hmda.e_value(2.0)
