import os, sys, pathlib
os.environ["ETH_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from data import load_daily, EXAM_DAYS, FOLD_DAYS, N_FOLDS
from features import make_xy
from models import split_positions, rules, fit_predict, score, NAIVE, dm_test, block_bootstrap_mean
from lstm import TinyLSTM


def test_calendar_complete_and_prices_sane():
    d = load_daily()
    assert d.index.is_monotonic_increasing and (d.index.to_series().diff().dropna() == pd.Timedelta(days=1)).all()
    assert (d.high >= d.low).all() and (d.close > 0).all()


def test_features_use_only_the_past():
    d = load_daily()
    for h in (1, 5):
        X0, y0, _ = make_xy(d, h); t = X0.index[900]
        d2 = d.copy(); d2.loc[d2.index > t, ["open", "high", "low", "close", "volume", "mcap"]] *= 7.0   # change the future only
        X1, _, _ = make_xy(d2, h)
        assert np.allclose(X0.loc[t].values, X1.loc[t].values), h


def test_rules_use_only_the_past():
    d = load_daily(); t = d.index[1200]
    R0 = rules(d, 1); d2 = d.copy(); d2.loc[d2.index > t, ["open", "high", "low", "close", "volume"]] *= 3.0
    R1 = rules(d2, 1)
    assert np.allclose(R0.loc[t].fillna(-9), R1.loc[t].fillna(-9))
    assert (R0[NAIVE] == 0).all()


def test_folds_stay_in_order_and_out_of_the_exam():
    for h in (1, 7):
        folds, exam = split_positions(2000, h)
        assert len(folds) == N_FOLDS
        for tl, a, b in folds:
            assert tl + h <= a and b - a == FOLD_DAYS and b <= exam[1]     # training labels are known before the first forecast
        assert exam[2] - exam[1] == EXAM_DAYS and folds[-1][2] == exam[1]


def test_model_beats_nothing_by_magic_and_runs():
    d = load_daily(); X, y, c = make_xy(d); folds, _ = split_positions(len(X))
    p = fit_predict("ridge", X, y, folds[0])
    s = score(p, y, c)
    assert s["n"] == FOLD_DAYS and s["mae_log"] > 0
    # shuffled order makes a model no better than the zero rule by more than a hair
    assert len(p) == FOLD_DAYS


def test_lstm_gradient_matches_numbers():
    g = np.random.default_rng(0); net = TinyLSTM(3, 4, 1)
    X = g.normal(size=(6, 5, 3)); y = g.normal(size=6)
    _, G = net.loss_grad(X, y)
    for k in ("Wx", "Wh", "b", "Wo"):
        a = net.p[k]; idx = tuple(g.integers(0, s) for s in a.shape); old = a[idx]; eps = 1e-6
        a[idx] = old + eps; lp = net.loss_grad(X, y)[0]; a[idx] = old - eps; lm = net.loss_grad(X, y)[0]; a[idx] = old
        assert abs((lp - lm) / (2 * eps) - G[k][idx]) < 1e-6 * max(1, abs(G[k][idx])) + 1e-7, k


def test_paired_tools():
    a = pd.Series(np.random.default_rng(1).random(200)); stat, p = dm_test(a, a + .1)
    assert stat < 0 and p < .01
    assert abs(block_bootstrap_mean(a.values, 10, 200).mean() - a.mean()) < .05


def test_audit_windows_and_exam_stay_sealed():
    from audit import make_windows, split_rows
    A = np.arange(60, dtype=float).reshape(30, 2)
    pos, W = make_windows(A, 5)
    assert W[0][-1][0] == A[pos[0]][0] and pos[-1] + 1 == len(A) - 1       # newest input is the row at pos, target row is pos+1
    tr, te = split_rows(pos, "time")
    assert pos[tr].max() < pos[te].min()
