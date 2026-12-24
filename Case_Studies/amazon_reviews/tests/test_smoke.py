import os, sys, pathlib
os.environ["AMAZON_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
import numpy as np, pandas as pd
from synth import make
from data import audit, clean, pool, sentiment, dev_exam, make_splits
from features import hand_features, FEATS
from models import scores, rule_p, run_ladder, bootstrap, reliability, pdp, group_folds


def table():
    return make(6000, seed=1)


def test_clean_and_audit():
    raw = table(); a = audit(raw); d, log = clean(raw)
    assert a["same user + same second + same text (repeat copies)"] > 0                  # the quirk exists
    assert not d.duplicated(["user", "time", "text"]).any() and not d.text.str.contains("<br").any()
    assert len(raw) - len(d) == int(log.set_index("rule").rows["drop repeat copies of one review under other products"]) + int(log.set_index("rule").rows["drop empty text"])
    s = sentiment(d); assert set(s.y) == {0, 1} and (s.score != 3).all()


def test_splits_are_equal_and_disjoint():
    d = sentiment(clean(table())[0]); sp = make_splits(d)
    assert len({len(a) for a, _ in sp.values()}) == 1
    a, b = sp["user"]; assert not set(d.user.iloc[a]) & set(d.user.iloc[b])
    a, b = sp["product"]; assert not set(d["item"].iloc[a]) & set(d["item"].iloc[b])
    a, b = sp["time"]; assert d.time.iloc[a].max() <= d.time.iloc[b].min()
    dev, ex, cut = dev_exam(d); assert dev.date.max() < cut <= ex.date.min() and not set(dev.user) & set(ex.user)


def test_features_and_ladder():
    d = sentiment(clean(table())[0]); f = hand_features(d.text)
    assert list(f.columns) == FEATS and f.notna().all().all() and (f.caps_share.between(0, 1)).all()
    sp = make_splits(d); a, b = sp["random"]; tr, te = d.iloc[a], d.iloc[b]
    out = run_ladder(tr, te)
    assert out["Always positive"].min() > .5 and scores(te.y, out["Always positive"])["balanced_acc"] == .5
    assert scores(te.y, out["Logistic regression (tf-idf)"])["auc"] > .75
    assert scores(te.y, out["Boosted trees (hand features)"])["auc"] > .6


def test_tools():
    r = np.random.default_rng(0); y = r.integers(0, 2, 500); p = np.clip(y * .3 + r.random(500) * .7, 0, 1)
    m, lo, hi = bootstrap(y, p, lambda a, b: scores(a, b)["auc"], n=50); assert lo <= m <= hi
    mp, ra, n, ece = reliability(y, p); assert 0 <= ece <= 1 and n.sum() == 500
    X = pd.DataFrame({"a": r.random(50)}); g = pdp(lambda Z: Z.a.to_numpy() * 2, X, "a", [0, 1]); assert g[0] == 0 and g[1] == 2
    folds = group_folds(["u1", "u1", "u2", "u3", "u4", "u4"], 3)
    for tr, te in folds: assert not {["u1", "u1", "u2", "u3", "u4", "u4"][i] for i in tr} & {["u1", "u1", "u2", "u3", "u4", "u4"][i] for i in te}
    assert rule_p(pd.Series(["I love this great stuff", "terrible awful"]))[1].tolist() == [2, -2]


def test_tables_and_ladder_cv():
    from data import tables, add_dates
    from models import ladder_cv
    raw = add_dates(make(8000, seed=2)); t = tables(raw)
    assert not set(t.dev.user) & set(t.exam.user) and t.dev.date.max() < t.cut and len(t.tune) > 500
    assert t.hv_dev.helpful_share.between(0, 1).all()
    res, oof, folds = ladder_cv(t.tune.head(2500))
    assert res.fold.nunique() == 3 and set(res.rung) == set(oof)
    assert res[res.rung == "Logistic regression (tf-idf)"].auc.mean() > .75
