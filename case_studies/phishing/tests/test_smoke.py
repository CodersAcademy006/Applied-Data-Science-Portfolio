import os, sys, pathlib
os.environ["PHISH_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from data import load, load_raw, FEATS, FAMILIES, CHEAP, reg_domain, norm_url
from models import split_exam, folds, cost_per_1000, best_threshold, precision_at_prev, lgbm, oof


def test_families_cover_all_columns_once():
    cols = [c for c in load_raw().columns if c not in ("url", "status")]
    assert sorted(FEATS) == sorted(cols) and len(set(FEATS)) == 87
    assert set(CHEAP) <= set(FEATS)


def test_domain_and_url_rules():
    assert reg_domain("support-appleld.com.secureupdate.duilawyeryork.com") == "duilawyeryork.com"
    assert reg_domain("www.bbc.co.uk") == "bbc.co.uk" and reg_domain("192.168.0.1") == "192.168.0.1"
    assert norm_url("HTTPS://www.Example.com/a/") == norm_url("http://example.com/a")


def test_splits_never_share_a_domain():
    d = load(); dev, exam = split_exam(d)
    assert not set(d.domain.iloc[dev]) & set(d.domain.iloc[exam])
    dv = d.iloc[dev].reset_index(drop=True)
    for a, b in folds(dv, 3):
        assert not set(dv.domain.iloc[a]) & set(dv.domain.iloc[b])


def test_cost_arithmetic():
    y = np.array([1, 1, 0, 0]); p = np.array([.9, .2, .8, .1])
    # threshold .5: one miss (cost 10) and one false alarm (cost 1) out of 4 pages -> 11/4 * 1000
    assert abs(cost_per_1000(y, p, .5, c_fn=10, c_fp=1) - 2750) < 1e-9
    assert abs(precision_at_prev(1.0, 0.0, 0.01) - 1.0) < 1e-9
    assert 0 <= best_threshold(y, p)[0] <= 1


def test_model_learns_on_grouped_folds():
    d = load(); dv = d.iloc[split_exam(d)[0]].reset_index(drop=True)
    p, aucs = oof(lgbm(1, n_estimators=50), dv[FEATS], dv.y, folds(dv, 3))
    assert aucs.mean() > .9
