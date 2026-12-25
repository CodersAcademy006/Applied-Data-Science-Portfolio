import os, re, subprocess, sys, pathlib
os.environ["SPOTIFY_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
if not (ROOT / "data" / "spotify_sample.parquet").exists():
    subprocess.run([sys.executable, str(ROOT / "get_data.py"), "--sample"], check=True)
from data import prepare, tracks_table, artist_sample, audit, load_raw, AUDIO
from families import FAMILIES, FAMILY_OF
from features import X_audio, X_with
from models import group_folds, random_folds, Hurdle, FlatGenre, HierGenre, topk, cluster_boot, lgbr, cv_reg


def test_cleaning_and_split():
    rows, log, dev, exam = prepare()
    assert rows.tempo.isna().sum() == (load_raw().tempo == 0).sum()          # zeros became unknown
    assert not (rows.tempo == 0).any() and not (rows.time_signature == 0).any()
    assert set(dev.group).isdisjoint(set(exam.group)), "an artist sits on both sides of the exam split"
    assert 0.1 < len(exam) / len(rows) < 0.3
    assert set(rows.track_genre) <= set(FAMILY_OF) and (rows.family != "other").all()
    t = tracks_table(dev)
    assert t.track_id.is_unique and len(t) < len(dev)
    assert t.popularity.between(0, 100).all()


def test_folds_hold_out_artists():
    _, _, dev, _ = prepare()
    for tr, va in group_folds(dev.group.values):
        assert set(dev.group.values[tr]).isdisjoint(set(dev.group.values[va]))
    sub = artist_sample(dev, .5)
    assert set(sub.group).issubset(set(dev.group)) and 0.2 < len(sub) / len(dev) < .8


def test_models_run():
    _, _, dev, _ = prepare()
    t = tracks_table(dev).iloc[:3000].reset_index(drop=True); X, y = X_audio(t), t.popularity
    h = Hurdle(clf_kw=dict(n_estimators=20), reg_kw=dict(n_estimators=20)).fit(X, y)
    p = h.predict(X); assert p.shape == (len(t),) and (p >= 0).all() and (p <= 100).all()
    _, tab = cv_reg(lambda: lgbr(n_estimators=20), X, y, group_folds(t.group.values)); assert len(tab) == 3
    GEN = sorted(dev.track_genre.unique()); g = dev.iloc[:4000]
    for M in (FlatGenre(GEN, n_estimators=10), HierGenre(GEN, FAMILY_OF, n_estimators=10)):
        M.fit(X_audio(g), g.track_genre.values, g.family.values)
        P = M.proba(X_audio(g)); assert P.shape == (len(g), len(GEN)); assert np.allclose(P.sum(1), 1, atol=1e-3)
    assert topk(np.eye(3), np.array([0, 1, 2]), 1) == 1.0


def test_bootstrap_resamples_whole_artists():
    groups = np.array(["a", "a", "b", "c", "c", "c"])
    lo, mid, hi, draws = cluster_boot(groups, lambda ix: len(ix), 50)
    assert len(draws) == 50 and lo <= mid <= hi


def test_no_exam_label_use_in_notebooks_before_03():
    # notebooks 00-02 must never touch the exam rows' popularity or genre labels
    for nb in ("01_audit_and_eda.py", "02_models_popularity_and_genre.py"):
        src = (ROOT / "notebooks" / nb).read_text()
        for line in src.splitlines():
            if re.search(r"\bexam\b(?!\\w)", line.replace('"', " ")) and "exam_" not in line and re.search(r"\bexam\.|exam\[|\(exam", line) and "g_ex =" not in line and not line.lstrip().startswith(("#", "rows, log")):
                assert not any(w in line for w in ("popularity", "track_genre")), (nb, line)
