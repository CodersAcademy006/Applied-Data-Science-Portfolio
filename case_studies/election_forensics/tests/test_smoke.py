"""Small checks on the detectors and the tampering code, on made-up numbers (no download needed)."""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import pandas as pd
from lib import BENF2, NAMES, blocks, detect, hit, tamper, TAMPERS


def test_whole_percent_hits():
    assert hit(np.array([1]), np.array([20]))[0]          # 5%
    assert not hit(np.array([1]), np.array([30]))[0]      # 3.33%


def test_blocks_restart_with_numbering_and_join_abroad():
    d = pd.DataFrame({"region_name": ["99", "", "", "", "99"], "tik_name": ["1", "1", "2", "1", "2"]})
    assert list(blocks(d)[1]) == [0, 1, 1, 2, 0]


def test_benford_second_digit_sums_to_one():
    assert abs(BENF2.sum() - 1) < 1e-9


def test_tampering_keeps_counts_possible():
    rng = np.random.default_rng(0)
    reg = rng.integers(50, 2000, 500); b = rng.binomial(reg, .6); v = rng.binomial(b, .7)
    for kind in TAMPERS:
        nb, nv = tamper(rng, kind, reg, b, v, rng.random(500) < .5)
        assert (nv <= nb).all() and (nb <= reg).all() and (nv >= v).all() and (nb >= b).all()


def test_integer_check_reacts_to_round_targets():
    rng = np.random.default_rng(0)
    reg = rng.integers(500, 2000, 2000); b = rng.binomial(reg, .6); v = rng.binomial(b, .6)
    clean = detect(rng, reg, b, v)
    nb, nv = tamper(rng, "round", reg, b, v, rng.random(2000) < .2)
    dirty = detect(rng, reg, nb, nv)
    assert list(clean.columns) == NAMES
    assert clean.int_mc[0] < 3 < dirty.int_mc[0]
