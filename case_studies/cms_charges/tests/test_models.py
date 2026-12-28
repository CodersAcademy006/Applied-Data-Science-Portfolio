import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from models import als, infer_u, geo_prior, make_cells, reveal_eval, boot_skill, sse_table, adj_r2_fixed_effects
import pandas as pd


def table(H=300, J=20, seed=0, noise=0.05):
    rs = np.random.RandomState(seed); u = rs.randn(H, 1); v = rs.rand(J, 1) + .5
    R = u @ v.T + noise * rs.randn(H, J); R[rs.rand(H, J) < .3] = np.nan
    return R, u, v


def test_als_recovers_a_one_habit_table():
    R, u, v = table(); U, V = als(R, 1, 0.1); full = U @ V.T; m = ~np.isnan(R)
    assert np.sqrt(np.nanmean((R - full) ** 2)) < .12


def test_new_hospital_is_guessed_better_with_more_shown_cells():
    R, u, v = table(); U, V = als(R[:250], 1, 0.1); Rh = R[250:]; cells = make_cells(Rh, seed=1); prior = np.zeros((len(Rh), 1))
    err = {k: ((lambda e: ((e.truth - e.pred) ** 2).mean())(reveal_eval(Rh, V, prior, 0.1, k, cells))) for k in (0, 3, 10)}
    assert err[10] < err[3] < err[0]


def test_hidden_cells_are_the_same_for_every_k():
    R, u, v = table(); cells = make_cells(R[:50], seed=2); U, V = als(R[:250], 1, .1)
    a = reveal_eval(R[:50], V, np.zeros((50, 1)), .1, 0, cells); b = reveal_eval(R[:50], V, np.zeros((50, 1)), .1, 8, cells)
    assert (a.h.values == b.h.values).all() and (a.j.values == b.j.values).all()


def test_shown_cells_never_include_hidden_cells():
    R, u, v = table(); cells = make_cells(R, seed=3)
    for i, test, pool in cells: assert not set(test) & set(pool)


def test_geo_prior_pulls_toward_the_bigger_area_when_the_small_one_is_empty():
    U = np.array([[1.0], [3.0], [5.0]]); g = [("A", "a1"), ("A", "a2"), ("B", "b1")]
    p = geo_prior(U, g, [("A", "new")], np.array([0.0]), m=1.0); assert abs(p[0, 0] - 4 / 3) < 1e-9


def test_boot_skill_is_zero_for_the_baseline_itself():
    s = sse_table(np.arange(10.), np.zeros(10), np.repeat(np.arange(5), 2)); assert abs(boot_skill(s, s, n=50)[0]) < 1e-12


def test_adjusted_r2_is_near_zero_for_a_useless_factor():
    rs = np.random.RandomState(0); y = rs.randn(5000); f = rs.randint(0, 50, 5000); assert abs(adj_r2_fixed_effects(y, [f])) < .02
