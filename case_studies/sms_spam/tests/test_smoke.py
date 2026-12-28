import os, re, sys, pathlib
os.environ["SMS_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pytest
if not (ROOT / "data" / "SMSSpamCollection").exists():
    pytest.skip("run get_data.py first", allow_module_level=True)
from data import load, load_raw, split_exam, folds, norm, prep
import models as M, attack as A, redteam as RT


def test_file_shape():
    r = load_raw(); assert len(r) == 5574 and r.y.sum() == 747


def test_splits_never_share_a_cluster():
    d = load(); dev, exam = split_exam(d); assert not set(d.cluster.iloc[dev]) & set(d.cluster.iloc[exam])
    dv = d.iloc[dev].reset_index(drop=True)
    for a, b in folds(dv, 3): assert not set(dv.cluster.iloc[a]) & set(dv.cluster.iloc[b])


def test_text_shapes():
    assert norm("Call 0906 NOW") == "call 0000 now"
    p = prep("Win £1,000 at www.x.com, call 09061701461 or text 83222")
    assert "moneytoken" in p and "urltoken" in p and "longnum" in p and "shortcode" in p


def test_cost_arithmetic():
    y = np.array([1, 1, 0, 0]); p = np.array([.9, .2, .8, .1])
    # threshold .5: one missed spam (cost 1) and one blocked real message (cost 10) out of 4 -> 11/4 * 1000
    assert abs(M.cost_per_1000(y, p, .5, c_block=10, c_miss=1) - 2750) < 1e-9
    t, c = M.best_threshold(y, p, 10, 1); assert abs(c - M.cost_per_1000(y, p, t, 10, 1)) < 1e-9
    assert abs(M.precision_at_share(1.0, 0.0, .01) - 1.0) < 1e-9


def test_block_budget_is_respected():
    rs = np.random.RandomState(0); y = rs.randint(0, 2, 1000); p = rs.rand(1000)
    c, b, t = M.catch_at_budget(y, p, .01); assert b <= .01


def test_attack_set_and_rewrites():
    h = A.handwritten(); assert sum(x[1] for x in h) == 48 and len(h) == 76
    assert A.spaced("call 09061701461 now") == "call 0 9 0 6 1 7 0 1 4 6 1 now" and "£" not in A.no_money("win £100 now")


def test_model_learns_on_grouped_folds():
    d = load(); dv = d.iloc[split_exam(d)[0]].reset_index(drop=True)
    p, aucs = M.oof(M.lr_words(), dv.text, dv.y, folds(dv, 3)); assert aucs.mean() > .95


def test_attacker_keeps_the_number_and_respects_budget():
    # a fake filter that likes short messages: the cheapest win is to delete words, but the phone number has to stay
    score = lambda xs: [min(1.0, len(x) / 40) for x in xs]
    out = RT.attack(["call 09061701461 now for your free gift please"], score, .6, ["lol"], max_edits=6, n_cand=300, seed=0)[0]
    assert out["n_edits"] <= 6 and re.search(r"(?:\d ?){11}", out["text"])


def test_random_edits_count():
    out = RT.random_edits(["free prize call now"], [3], ["lol"], seed=1); assert out[0] != "free prize call now"
