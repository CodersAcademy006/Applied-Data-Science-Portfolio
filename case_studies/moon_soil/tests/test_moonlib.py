"""python3 tests/test_moonlib.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import moonlib as M

assert abs(M.dist_km(0, 0, 0, 90) - np.pi / 2 * M.R_KM) < 1e-6
E = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.]])
F = np.random.default_rng(0).dirichlet(np.ones(4), 200)
assert np.allclose(M.unmix(F @ E, E), F, atol=1e-3)
found = M.extremes(np.vstack([E, F @ E]))
assert np.isclose(M.volume(found), M.volume(E))
if (M.RAW / "lpgrs_high1_elem_abundance_2deg.tab").exists():
    d = M.load_lp()
    assert abs(d.w.sum() - 1) < 1e-9 and len(d) == 11306 and 0 < M.wmean(d.feo, d.w) < 20
    assert np.isfinite(M.raster(d, d.feo)).all()
    s = M.Sharp()
    assert np.isclose(s.blur([0.25], [0.25], 0)[0], s.v[100, 360])
print("ok")
