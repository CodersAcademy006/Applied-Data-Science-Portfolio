import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT.parents[1])]
import numpy as np
import pytest
pytest.importorskip("pandas")
from data import load, split_exam, near_dup_groups, guess_language, tokens
from models import lr, cv_oof, metrics, ece, boot, correct, SVDEmbed


def test_file_shape_and_label_source():
    d = load()
    assert len(d) == 944 and set(d.y) == {0, 1}
    assert (d.teacher_label == d.sentiment).all()          # label really is the raw model output
    assert d.score.max() < 1 and d.score.min() > .5        # `score` is a confidence, not a star rating


def test_exam_is_the_latest_slice_and_disjoint():
    d = load(); dev, exam = split_exam(d)
    assert not set(dev) & set(exam) and len(dev) + len(exam) == len(d)
    assert d.t.iloc[dev].max() < d.t.iloc[exam].min()
    assert abs(len(exam) / len(d) - .2) < .02


def test_near_copies_share_a_group():
    texts = ["I love this game so much", "I love this game so much!", "Terrible drop rates and lag everywhere"]
    g, _ = near_dup_groups(texts, 0.5)
    assert g[0] == g[1] != g[2]


def test_language_guess_and_tokens():
    assert guess_language(tokens("this is the best game that i have played"))[0] == "english"
    assert guess_language(tokens("el juego es muy bueno pero la historia es lo mejor"))[0] == "spanish"


def test_cv_never_shares_a_group_and_beats_chance():
    d = load(); dev, _ = split_exam(d); dv = d.iloc[dev].reset_index(drop=True)
    g, _ = near_dup_groups(dv.text, .5)
    P, _ = cv_oof(lambda: lr(1.0), dv.text, dv.y.values, g, seeds=(0,))
    assert metrics(dv.y, P[0])["acc"] > .7


def test_metrics_arithmetic():
    y = np.array([1, 1, 0, 0]); p = np.array([.9, .4, .2, .6])
    m = metrics(y, p); assert m["acc"] == .5
    assert ece(np.array([1, 0]), np.array([.9, .1])) == pytest.approx(.1)
    c = correct(p[None], y); assert c.tolist() == [1, 0, 1, 0]
    mean, lo, hi = boot(c); assert lo <= mean <= hi


def test_svd_embed_unit_length():
    from sklearn.feature_extraction.text import TfidfVectorizer
    X = TfidfVectorizer(token_pattern=r"\w+").fit_transform(["a b c", "b c d", "c d e", "e f g", "a g h"])
    Z = SVDEmbed(2).fit(X).transform(X); assert np.allclose(np.linalg.norm(Z, axis=1), 1)
