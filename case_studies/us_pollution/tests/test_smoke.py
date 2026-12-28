import sys, pathlib, re
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import pytest
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "site_month.parquet").exists(), reason="run get_data.py first")
from data import site_month, dev_exam, EXAM_START, POLS
from analysis import two_way, pelt, ar1_null, forecast_core, slopes_at, floors, logwide, DEV_START, rule_models


def test_site_month_is_unique_and_sane():
    t = site_month()
    assert not t.duplicated(["site", "pol", "month"]).any()
    assert t.days.between(1, 31).all() and set(t.pol) == set(POLS)


def test_like_for_like_ignores_a_monitor_opening():
    # monitor A is flat at 10; monitor B (level 2) opens halfway. A plain mean drops, the like-for-like index stays flat.
    L = np.full((40, 2), np.nan); L[:, 0] = np.log(10); L[20:, 1] = np.log(2)
    plain = np.log(np.nanmean(np.exp(L), axis=1)); b, _ = two_way(L)
    assert plain[-1] - plain[0] < -0.5 and abs(b[-1] - b[0]) < 1e-6


def test_pelt_finds_a_planted_break_and_not_noise():
    r = np.random.default_rng(0); x = r.standard_normal(168); x[90:] += 3; x = (x - x.mean()) / x.std()
    cuts = pelt(x, 6 * np.log(168), 18); assert len(cuts) == 1 and abs(cuts[0] - 90) <= 3
    assert sum(len(pelt(ar1_null(168, .4, r), 6 * np.log(168), 18)) > 0 for _ in range(60)) <= 6


def test_forecast_uses_only_the_past():
    t, _ = dev_exam(site_month()); FL = floors(t); T = pd.Timestamp("2009-12-01")
    t2 = t.copy(); t2.loc[t2.month > T, "v"] *= 5.0          # change the future only
    months = pd.date_range(DEV_START, T, freq="MS"); tg = list(pd.date_range("2010-01-01", periods=6, freq="MS"))
    a = slopes_at(t, T, FL); b = slopes_at(t2, T, FL)
    for k in ("raw", "adj", "own"):
        assert np.allclose(a[5][k]["SO2"].values, b[5][k]["SO2"].values, equal_nan=True)
    La = logwide(t[t.month <= T], "NO2", months, FL); Lb = logwide(t2[t2.month <= T], "NO2", months, FL)
    assert np.allclose(forecast_core(La, T, tg).values, forecast_core(Lb, T, tg).values, equal_nan=True)


def test_development_notebooks_never_open_the_exam():
    for nb in sorted((ROOT / "notebooks").glob("0[0-3]_*.py"))[1:]:       # notebook 00 only describes the file
        s = nb.read_text()
        assert "dev_exam(site_month())" in s and "tA" not in s, nb.name
    assert "tA = site_month()" in (ROOT / "notebooks" / "04_sealed_exam.py").read_text()
