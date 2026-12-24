import os, sys, pathlib
os.environ["POWER_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from data import load_hourly, daily_frame, split_dates, GAP, EXAM_DAYS
from features import daily_features, rules, hw_forecasts, groups, hourly_features
from models import folds, backtest, per_fold, hgb, conformal_halfwidth, coverage


def setup():
    d = daily_frame(load_hourly()); return d, split_dates(d)


def test_unknown_days_stay_unknown():
    d, _ = setup()
    assert d.kwh.isna().sum() > 0 and (d.kwh.dropna() > 0).all()          # no zero fill
    assert (d.coverage[d.kwh.notna()] >= 0.9).all() and (d.coverage[d.kwh.isna()] < 0.9).all()
    assert d.kwh.dropna().between(1, 120).all()


def test_features_and_rules_use_only_the_past():
    d, _ = setup(); t = d.index[800]
    for h in (1, 7):
        X0, _ = daily_features(d, h); R0 = rules(d, h)
        d2 = d.copy(); d2.loc[d2.index > t - pd.Timedelta(days=h), ["kwh", "sm1_kwh", "sm2_kwh", "sm3_kwh", "other_kwh", "volt"]] = 999.0
        X1, _ = daily_features(d2, h); R1 = rules(d2, h)
        a, b = X0.loc[t].drop(["prev_missing"], errors="ignore"), X1.loc[t].drop(["prev_missing"], errors="ignore")
        assert np.allclose(a.fillna(-1), b.fillna(-1)), (h, (a.fillna(-1) != b.fillna(-1)).sum())
        assert np.allclose(R0.loc[t].fillna(-1), R1.loc[t].fillna(-1))


def test_holt_winters_is_causal():
    d, _ = setup(); t = 900
    F0 = hw_forecasts(d.kwh, .3, .1, hmax=3); s2 = d.kwh.copy(); s2.iloc[t - 1:] = 500.0
    F1 = hw_forecasts(s2, .3, .1, hmax=3)
    assert np.allclose(F0[1].iloc[:t], F1[1].iloc[:t], equal_nan=True)


def test_folds_keep_a_gap_and_stay_out_of_the_exam():
    d, (es, last, dev_end) = setup(); fl = folds(dev_end)
    assert len(fl) == 3
    for te, vs, ve in fl:
        assert (vs - te).days == GAP + 1 and ve <= dev_end
    assert dev_end < es and (last - es).days == EXAM_DAYS - 1 and (es - dev_end).days == GAP + 1


def test_backtest_runs_and_beats_nothing_silly():
    d, (es, last, dev_end) = setup(); X, y = daily_features(d, 1); fl = folds(dev_end)
    bt = backtest(hgb(2, .1, iters=50), X, y, fl, [c for g in groups(1).values() for c in g])
    assert bt.index.max() <= dev_end and bt.y.notna().all() and per_fold(bt).mae.between(0.5, 15).all()


def test_conformal_interval_covers_its_level():
    r = np.abs(np.random.default_rng(0).normal(size=2000))
    hw = conformal_halfwidth(r, .9)
    assert abs(coverage(np.zeros(2000), -r * 0 - hw, r * 0 + hw) - 1) < 1e-9 and abs((r <= hw).mean() - .9) < .01


def test_hourly_features_do_not_see_the_target_day():
    from data import hourly_series
    d, _ = setup(); hs = hourly_series(load_hourly()).rename_axis(None); t = hs.index[20000]
    X0 = hourly_features(hs, d.kwh); hs2 = hs.copy(); hs2[hs2.index >= t.normalize()] = 999.0
    X1 = hourly_features(hs2, d.kwh.where(d.index < t.normalize()))
    assert np.allclose(X0.loc[t, ["lag24", "lag48", "lag168", "same_hour_mean7"]].fillna(-1), X1.loc[t, ["lag24", "lag48", "lag168", "same_hour_mean7"]].fillna(-1))
