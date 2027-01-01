"""Checks of the geometry and transforms. No data files needed."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import marslib as M


def test_area_weights_sum_to_one_and_shrink_at_the_poles():
    w = M.cell_area_weights(180, 360)
    assert np.isclose(w.sum(), 1)
    assert w[0, 0] < .02 * w[90, 0]


def test_harmonics_round_trip():
    sh = M.SH(20, 90, 180)
    c = M.random_planet(np.r_[0, np.ones(20)], np.random.default_rng(0))
    assert np.allclose(sh.analyse(sh.synth(c)), c, atol=.02)


def test_random_planet_keeps_the_spectrum():
    p = np.arange(1., 12)
    assert np.allclose(M.degree_power(M.random_planet(p, np.random.default_rng(1))), p)


def test_cap_filter_leaves_a_constant_alone():
    assert np.isclose(M.cap_kernel_factors(5, 0, 20)[0], 1)


def test_distance_and_cap_area():
    assert np.isclose(M.dist_km(0, 0, 0, 180), np.pi * M.R_KM)
    assert np.isclose(M.cap_area_km2(np.pi * M.R_KM), M.AREA_KM2)


def test_ring_filter_finds_a_dug_bowl():
    sh = M.SH(60, 90, 180)
    lat, lon = M.centres(90, 180)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")
    x = M.dist_km(20, 100, LA, LO) / 1000
    bowl = np.where(x < 1, x**2 - 1, 0) * 3000
    out = M.ring_minus_disc(sh.analyse(bowl), sh, 1000)
    j, i = np.unravel_index(out.argmax(), out.shape)
    assert M.dist_km(20, 100, lat[j], lon[i]) < 300


def test_clear_of_drops_overlapping_crater_circles():
    import pandas as pd
    test = pd.DataFrame({"lat": [0.], "lon": [0.]})
    train = pd.DataFrame({"lat": [0., 0.], "lon": [9., 11.]})   # about 530 km and 650 km away
    assert list(M.clear_of(train, test).lon) == [11.]
