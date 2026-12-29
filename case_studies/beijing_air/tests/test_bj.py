import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import bj

D = bj.load()


def test_shapes_and_unknowns_stay_unknown():
    assert D["PM2.5"].shape == (35064, 12) and len(D["t"]) == 35064
    assert np.isnan(D["PM2.5"]).sum() > 0 and (D["PM2.5"][np.isfinite(D["PM2.5"])] >= 0).all()   # no zero fill


def test_features_use_only_the_past():
    t0 = 20000
    f0 = bj.build_all(D)
    D2 = {k: (v.copy() if k != "t" else v) for k, v in D.items()}
    for k in D2:
        if k != "t": D2[k][t0 + 1:] = 777.0           # scramble every reading after hour t0
    f1 = bj.build_all(D2)
    rows = np.flatnonzero(f0.ti.values == t0)
    cols = [c for c in f0.columns if c not in ("ti", "si")]
    a, b = f0.loc[rows, cols].to_numpy(float), f1.loc[rows, cols].to_numpy(float)
    assert np.allclose(np.nan_to_num(a, nan=-1), np.nan_to_num(b, nan=-1), atol=1e-5)


def test_arrival_features_use_only_the_past():
    t0 = 20000
    a0 = bj.arrival_frame(D, 3)
    D2 = {k: (v.copy() if k != "t" else v) for k, v in D.items()}
    for k in D2:
        if k != "t": D2[k][t0 + 1:] = 777.0
    a1 = bj.arrival_frame(D2, 3)
    for k in a0: assert np.allclose(np.nan_to_num(a0[k][t0], nan=-1), np.nan_to_num(a1[k][t0], nan=-1), atol=1e-5)


def test_folds_keep_a_gap_and_stay_out_of_the_exam():
    df = bj.build_all(D); t = D["t"].values[df.ti.values]
    for h in (1, 24):
        for val in bj.FOLDS:
            tr, va = bj.masks(D, df, h, val)
            assert t[tr].max() + np.timedelta64(h, "h") <= np.datetime64(pd.Timestamp(val[0])) - np.timedelta64(6, "D")
            assert t[va].max() + np.timedelta64(h, "h") <= np.datetime64(pd.Timestamp(val[1]))
            assert t[va].max() < np.datetime64(pd.Timestamp(bj.EXAM[0]))
        tr, va = bj.masks(D, df, h, bj.EXAM)
        assert t[tr].max() < np.datetime64(pd.Timestamp(bj.EXAM[0])) - np.timedelta64(6, "D")


def test_wind_weights_point_upwind():
    # wind from the north (0 degrees): the neighbour to the north must outweigh the one to the south
    D3 = {"WD": np.zeros((2, 12), np.float32), "WSPM": np.full((2, 12), 3, np.float32)}
    w = bj.weights(D3, "up", 50.0)
    i = bj.STATIONS.index("Tiantan"); north = bj.STATIONS.index("Dingling"); south = bj.STATIONS.index("Wanshouxigong")
    assert w[0, i, north] > w[0, i, south] == 0 or w[0, i, north] > w[0, i, south]
    wd = bj.weights(D3, "down", 50.0)
    assert wd[0, i, south] >= wd[0, i, north]
    assert (w[:, np.arange(12), np.arange(12)] == 0).all()


def test_shuffle_has_no_fixed_points_and_is_a_permutation():
    assert sorted(bj.PERM) == list(range(12)) and (bj.PERM != np.arange(12)).all()


def test_day_bootstrap_is_centred():
    rng = np.random.default_rng(0); days = np.repeat(np.arange(200), 24); e = rng.random(len(days))
    b = bj.day_bootstrap(days, e, n=200)
    assert abs(b.mean() - e.mean()) < 0.01 and b.std() > 0


def test_surge_label_rules():
    P = np.full((20, 12), 10, np.float32); P[8, 0] = 200
    y = bj.surge_label({"PM2.5": P}, 6)
    assert y[5, 0] == 1 and y[0, 0] == 0 and np.isnan(y[8, 0]) and y[7, 1] == 0
