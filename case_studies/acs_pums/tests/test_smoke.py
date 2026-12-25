import os, sys, pathlib
os.environ["ACS_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import statsmodels.api as sm
from data import load_raw, split_exam, bucket
from features import prepare, wage_workers, FEATS_NUM, FEATS_CAT, FEATS_PROTECTED
from models import CellMean, WRidge, GBM, cv, fold_ids, wmetrics
import survey as S


def synth(n=3000, seed=0):
    r = np.random.default_rng(seed)
    X = np.c_[np.ones(n), r.normal(size=n), r.integers(0, 2, n)]
    y = X @ [1, .5, -.3] + r.normal(size=n) * .5
    W = r.uniform(.5, 3, size=(n, 81))
    return X, y, W


def test_weighted_helpers_match_references():
    X, y, W = synth()
    assert np.allclose(S.wmean_v(y, W)[0], np.average(y, weights=W[:, 0]))
    assert np.allclose(S.wols(X, y, W[:, 0]), sm.WLS(y, X, weights=W[:, 0]).fit().params)
    # weighted median: half of the weight sits on each side
    q = S.wquantile_v(y, W, .5)[0]; w0 = W[:, 0]
    assert abs(w0[y <= q].sum() / w0.sum() - .5) < 0.01
    # se is zero when every replicate equals the main estimate
    assert S.se(np.ones(81)) == 0


def test_replicate_se_matches_the_formula():
    v = np.r_[10., 10 + np.arange(80) * .01]
    assert np.isclose(S.se(v), np.sqrt(4 / 80 * np.sum((np.arange(80) * .01) ** 2)))


def test_oaxaca_parts_add_up():
    X, y, W = synth(); g = X[:, 2] == 1
    o = S.oaxaca_v(X, y, W[:, :3], g)
    assert np.allclose(o["explained"] + o["unexplained"], o["total"])


def test_cluster_bootstrap_runs_and_is_centred():
    X, y, W = synth(); hh = np.repeat(np.arange(1000), 3)
    b = S.cluster_bootstrap_mean(y, W[:, 0], hh, 100)
    assert abs(b.mean() - np.average(y, weights=W[:, 0])) < .1


def test_group_stat_skips_tiny_groups():
    X, y, W = synth(); lab = np.where(np.arange(len(y)) < 5, "tiny", "big")
    assert [r["group"] for r in S.group_stat(y, lab, W)] == ["big"]


def test_real_sample_pipeline():
    raw = load_raw()
    assert raw[[f"PWGTP{i}" for i in range(1, 81)]].notna().all().all()
    d = prepare(raw)
    w, n_in, n_cut = wage_workers(d)
    assert len(w) > 500 and w.hourly.between(4, 400).all() and np.isfinite(w.y).all()
    dev, exam = split_exam(w)
    assert len(set(dev.SERIALNO) & set(exam.SERIALNO)) == 0           # no household is on both sides
    assert 0.05 < len(exam) / len(w) < 0.4
    assert (bucket(w.SERIALNO) == 0).sum() == len(exam)
    feats = FEATS_NUM + FEATS_CAT
    X, y, wt = dev[feats], dev.y.to_numpy(), dev.PWGTP.to_numpy(float)
    fo = fold_ids(dev.SERIALNO)
    base, _ = cv(lambda: CellMean([]), X, y, wt, fo)
    rid, _ = cv(lambda: WRidge(FEATS_NUM, FEATS_CAT), X, y, wt, fo)
    gb, _ = cv(lambda: GBM(feats, n_estimators=60), X, y, wt, fo)
    assert rid.explained.mean() > base.explained.mean() + .05 and gb.explained.mean() > base.explained.mean() + .05
    # a leak canary: the same person's total income is known only after the wage, so it should score far too well
    Xl = X.assign(leak=np.log(dev.PERNP.clip(lower=1)))
    lk, _ = cv(lambda: GBM(feats + ["leak"], n_estimators=60), Xl, y, wt, fo)
    assert lk.explained.mean() > gb.explained.mean()
    m = wmetrics(y, y, wt); assert m["mae"] == 0 and np.isclose(m["explained"], 1)
