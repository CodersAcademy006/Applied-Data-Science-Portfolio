import os, sys, pathlib, re
os.environ["CRITEO_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
import get_data
from data import load_sample, dev, open_exam, audit, FEATS
from uplift import effect, qini, auuc, rank_order, decile_table, TLearner, SLearner, SLogit, ClassTransform, XLearner, boot_auuc, folds, oof_scores

if not get_data.SYN.exists():
    get_data.synthetic()


def test_split_is_disjoint_and_sealed():
    df = load_sample(); d = dev(df)
    e = open_exam(df)
    assert not (set(d.row_id) & set(e.row_id)) and len(d) + len(e) == len(df) and abs(len(d) - len(e)) <= 1
    for p in sorted((ROOT / "notebooks").glob("0[012]_*.py")):
        s = p.read_text(); assert len(s) > 500 and "open_exam" not in s, f"{p.name} must not touch the exam"
    assert "open_exam" in (next((ROOT / "notebooks").glob("03_*.py"))).read_text()


def test_audit_and_effect():
    a = audit(load_sample()); assert a["exposed but in control"] == 0 and a["missing cells"] == 0
    d = load_sample(); e = effect(d.visit, d.treatment); assert e["lo"] < e["diff"] < e["hi"]


def test_qini_random_score_is_flat_and_perfect_is_positive():
    rng = np.random.default_rng(0); n = 40000; t = (rng.random(n) < .5).astype(int); x = rng.normal(size=n)
    y = (rng.random(n) < .1 + .2 * t * (x > 0)).astype(int)
    a_rand = auuc(*qini(y, t, rank_order(rng.normal(size=n)))); a_true = auuc(*qini(y, t, rank_order(x)))
    assert a_true > 0.01 > abs(a_rand) and a_true > 10 * abs(a_rand)
    xx, g = qini(y, t, rank_order(x)); assert abs(g[-1] - effect(y, t)["diff"]) < 1e-9 and xx[0] == 0 and xx[-1] == 1


def test_learners_find_planted_effect():
    d = dev(load_sample()); X = d[FEATS].to_numpy(np.float32); y = d.visit.to_numpy(); t = d.treatment.to_numpy()
    tr = np.arange(len(d)) % 3 != 0; va = ~tr
    for L in (TLearner(), SLearner(), SLogit(), ClassTransform(), XLearner()):
        tau = L.fit(X[tr], y[tr], t[tr]).predict(X[va]); assert tau.shape == (va.sum(),) and np.isfinite(tau).all()
    best = max(auuc(*qini(y[va], t[va], rank_order(L.fit(X[tr], y[tr], t[tr]).predict(X[va])))) for L in (TLearner(), SLogit(), ClassTransform()))
    assert best > 0, "no learner beats random on the planted effect"


def test_bootstrap_and_deciles():
    d = dev(load_sample()); y = d.visit.to_numpy(); t = d.treatment.to_numpy(); s = d.f2.to_numpy()
    b = boot_auuc(y, t, {"f2": rank_order(s)}, B=5); assert len(b["f2"]) == 5
    tab = decile_table(y, t, s); assert len(tab) == 10 and tab.n.sum() == len(d)
    fl = folds(t, y, 3); tau, per = oof_scores(lambda: SLogit(), d[FEATS].to_numpy(np.float32), y, t, fl); assert len(per) == 3
