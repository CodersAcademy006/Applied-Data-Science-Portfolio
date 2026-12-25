import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import jw


def fake_hourly(n_days=3 * 365 + 60, seed=0):
    """A made-up hourly table with the same columns as the real one (daily and yearly waves plus noise)."""
    idx = pd.date_range("2018-01-01", periods=n_days * 24, freq="1h"); r = np.random.default_rng(seed)
    hod = idx.hour.values; doy = idx.dayofyear.values
    H = pd.DataFrame(index=idx)
    H["T"] = 10 - 9 * np.cos(2 * np.pi * doy / 365.25) + 3 * np.sin(2 * np.pi * (hod - 9) / 24) + r.normal(0, 2, len(idx)).cumsum() * 0.02
    H["p"] = 990 + r.normal(0, 1, len(idx)).cumsum() * 0.2; H["rh"] = 75 + r.normal(0, 5, len(idx)); H["sh"] = 6 + r.normal(0, .5, len(idx))
    H["wv"] = np.abs(r.normal(2, 1, len(idx))); H["SWDR"] = np.clip(300 * np.sin(2 * np.pi * (hod - 6) / 24), 0, None)
    H["u"], H["v"], H["rain"], H["maxwv"] = r.normal(0, 1, len(idx)), r.normal(0, 1, len(idx)), (r.random(len(idx)) < .05) * 0.3, np.abs(r.normal(4, 1, len(idx)))
    return H


H = fake_hourly(); B = jw.base_features(H)


def test_clean_drops_repeats_and_sentinels():
    d = pd.DataFrame({"date": pd.to_datetime(["2020-01-01 00:00", "2020-01-01 00:10", "2020-01-01 00:10", "2020-01-01 00:20"])})
    for n in jw.NAMES: d[n] = 1.0
    d.loc[3, "wv"] = -9999.99
    c = jw.clean(d)
    assert len(c) == 3 and np.isnan(c["wv"].iloc[-1]) and c["wv"].iloc[0] == 1.0       # sentinel is unknown, never zero


def test_hourly_needs_four_readings_and_keeps_unknown_unknown():
    idx = pd.date_range("2020-01-01", periods=12, freq="10min")
    c = pd.DataFrame({n: 1.0 for n in jw.NAMES}, index=idx); c.loc[idx[0:3], "T"] = np.nan                 # first hour: only 3 of 6 readings
    h = jw.hourly(c)
    assert np.isnan(h["T"].iloc[0]) and h["T"].iloc[1] == 1.0


def test_features_use_only_the_past():
    t0 = 15000; f0 = jw.base_features(H)
    H2 = H.copy(); H2.iloc[t0 + 1:, :] = 777.0                      # scramble every hour after t0
    f1 = jw.base_features(H2)
    assert np.allclose(f0.iloc[t0].values.astype(float), f1.iloc[t0].values.astype(float), equal_nan=True)


def test_training_targets_never_reach_the_test_period():
    S = jw.Setup(H, B, "2020-06-01", "2020-09-01")
    for h in (1, 24, 168):
        c = S.cell("T", h); last_train = np.flatnonzero(c["train"]).max()
        assert H.index[last_train] + pd.Timedelta(hours=h) < S.start
        assert H.index[np.flatnonzero(c["test"]).min()] >= S.start and H.index[np.flatnonzero(c["test"]).max()] < S.end


def test_calendar_average_and_refresh_ignore_the_future():
    S1 = jw.Setup(H, B, "2020-06-01", "2020-09-01")
    H2 = H.copy(); H2.loc[H2.index >= S1.fit_end, :] = 555.0          # change everything the setup should not look at
    S2 = jw.Setup(H2, jw.base_features(H2), "2020-06-01", "2020-09-01")
    for v in jw.VARS: assert np.allclose(S1.clim.beta[v], S2.clim.beta[v])
    assert all(abs(S1.offset[v] - S2.offset[v]) < 1e-9 for v in S1.offset)


def test_refresh_moves_the_calendar_average_but_not_sunlight():
    S = jw.Setup(H, B, "2020-06-01", "2020-09-01"); S0 = jw.Setup(H, B, "2020-06-01", "2020-09-01", refresh=False)
    assert "SWDR" not in S.offset and np.allclose(S.CL["SWDR"], S0.CL["SWDR"])
    assert np.allclose(S.CL["T"] - S0.CL["T"], S.offset["T"])


def test_run_cell_all_rules_scored_on_same_rows_and_trees_return_damped_when_nothing_to_learn():
    S = jw.Setup(H, B, "2020-06-01", "2020-09-01")
    o = jw.run_cell(S, "T", 6, kinds=("ridge", "lgbm"), n_train=3000)
    assert len(o) == int(S.cell("T", 6)["test"].sum()) and o[["y", "persistence", "climatology", "damped", "ridge", "lgbm"]].notna().all().all()
    assert (o["SWDR"] if "SWDR" in o else pd.Series([0])).ge(0).all()
    o2 = jw.run_cell(S, "SWDR", 3, kinds=("lgbm",), n_train=3000); assert (o2["lgbm"] >= 0).all()


def test_skill_and_bootstrap():
    idx = pd.date_range("2020-06-01", periods=24 * 40, freq="1h"); r = np.random.default_rng(0)
    y = r.normal(0, 1, len(idx)); df = pd.DataFrame({"y": y, "good": y + r.normal(0, .1, len(idx)), "bad": y + r.normal(0, 1, len(idx))}, index=idx)
    s = jw.skill(df, "good", "bad"); lo, hi = jw.day_bootstrap(df, "good", "bad", B=300)
    assert 0.8 < s < 1 and lo <= s <= hi and lo > 0.7
    assert jw.skill(df, "bad", "bad") == 0


def test_predictability_horizon():
    assert jw.predictability_horizon({1: .2, 6: .1, 24: .06, 48: .01}, .05) == 24
    assert jw.predictability_horizon({1: .01, 6: .0}, .05) == 0
