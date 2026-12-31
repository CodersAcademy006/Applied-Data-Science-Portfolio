"""Checks that run without any download: the FITS reader, the search on a made up star, the planted planet model,
and that the search side never touches the sealed answers."""
import io, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from data import CADENCE, prepare, bin_series
from fits import read_table
from inject import model, R_SUN_IN_EARTH
from search import best_signal
from vet import features, reasons


def fake_star(seed=0, days=300):
    rng = np.random.default_rng(seed)
    t = np.arange(0, days, CADENCE)
    n = len(t)
    return {"t": t, "flux": rng.normal(0, 1e-4, n) + 3e-4 * np.sin(2 * np.pi * t / 17.0), "q": (t // 90).astype(int),
            "cx": rng.normal(100, 1e-4, n), "cy": rng.normal(200, 1e-4, n)}


def run(d):
    p = prepare(d)
    return p, best_signal(*bin_series(p["t"], p["y"], p["w"]))


def test_planted_planet_is_found_and_flipped_curve_is_not():
    d = fake_star()
    d["flux"] = d["flux"] + model(d["t"], 7.3, 2.0, 3.0, 0.3, 1.0, 1.0)
    p, s = run(d)
    assert abs(s["period"] / 7.3 - 1) < 0.002 and s["snr"] > 15
    f = features(p, d, s, {"radius": 1.0, "mass": 1.0})
    assert abs(f["rp_earth"] - 3.0) < 0.5 and not reasons({**f, "depth": s["depth"]}, ["second dip (eclipsing pair)", "odd and even dips differ", "too few transits"])
    flipped = prepare(d, invert=True)
    assert best_signal(*bin_series(flipped["t"], flipped["y"], flipped["w"]))["snr"] < 12


def test_two_star_eclipses_are_caught():
    d = fake_star(1)
    d["flux"] = d["flux"] + model(d["t"], 9.0, 1.0, 20.0, 0.1, 1.0, 1.0) + model(d["t"], 9.0, 5.5, 11.0, 0.1, 1.0, 1.0)
    p, s = run(d)
    f = features(p, d, s, {"radius": 1.0, "mass": 1.0})
    assert f["secondary_excess"] > 3 and f["secondary_sigma"] > 5


def test_model_depth_matches_disc_area():
    dip = model(np.array([0.0]), 10, 0, 10.0, 0.0, 1.0, 1.0, u1=0, u2=0)
    assert abs(-dip[0] / (10 / R_SUN_IN_EARTH) ** 2 - 1) < 0.02


def test_fits_reader():
    def block(cards):
        s = "".join(c.ljust(80) for c in cards + ["END"])
        return s.ljust(-(-len(s) // 2880) * 2880).encode()
    rows = np.array([(1.5, 2.5, 3), (4.5, 5.5, 6)], dtype=[("TIME", ">f8"), ("F", ">f4"), ("Q", ">i4")])
    raw = block(["SIMPLE  = T", "NAXIS   = 0"]) + block(["XTENSION= 'BINTABLE'", "NAXIS1  = 16", "NAXIS2  = 2", "TFIELDS = 3",
                 "TTYPE1  = 'TIME'", "TFORM1  = 'D'", "TTYPE2  = 'F'", "TFORM2  = 'E'", "TTYPE3  = 'Q'", "TFORM3  = 'J'"]) + rows.tobytes()
    got = read_table(raw, ["TIME", "Q"])
    assert list(got["TIME"]) == [1.5, 4.5] and list(got["Q"]) == [3, 6]


def test_search_side_never_reads_the_answers():
    for name in ["data", "search", "vet", "inject", "run"]:
        text = (ROOT / "src" / f"{name}.py").read_text()
        code = "\n".join(l for l in text.splitlines() if '"""' not in l and "sealed/" not in l)
        assert "sealed" not in code.lower() and "common" not in code, name
