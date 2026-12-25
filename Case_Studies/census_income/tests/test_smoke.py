import os, sys, pathlib
os.environ["CENSUS_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from data import load_all, audit, load_raw
from models import make, cv_oof, score, ALL, ENCODINGS, best_thr, at_thr, group_table


def test_clean_and_split():
    tr, te = load_all()
    assert set(tr.y.unique()) == {0, 1} and tr.weight.gt(0).all()
    assert not (tr.select_dtypes(exclude="number") == "?").any().any()        # every '?' became a real missing value
    assert tr.migration_msa.isna().mean() > 0.2                                 # the migration columns are the '?' heavy ones
    assert audit(load_raw("train"))["cells equal to '?'"] > 0
    assert {"group", "y", "edu_rank"} <= set(te.columns)


def test_models_beat_the_dumb_rule():
    tr, te = load_all()
    d = tr.head(6000)
    aucs = {}
    for enc in ENCODINGS:
        oof, f = cv_oof(lambda: make("boosted", enc, n_trees=40), d, folds=3)
        aucs[enc] = f.auc.mean()
    assert min(aucs.values()) > 0.8, aucs
    oof, f = cv_oof(lambda: make("logit"), d, folds=3); assert f.auc.mean() > 0.8
    oof, f = cv_oof(lambda: make("prior"), d, folds=3); assert abs(f.auc.mean() - 0.5) < 0.05


def test_cv_keeps_groups_together_and_no_label_in_features():
    tr, _ = load_all()
    assert "y" not in ALL and "label" not in ALL and "weight" not in ALL
    d = tr.head(4000)
    from sklearn.model_selection import StratifiedGroupKFold
    for a, b in StratifiedGroupKFold(3, shuffle=True, random_state=0).split(d, d.y, d.group):
        assert not set(d.group.iloc[a]) & set(d.group.iloc[b])


def test_threshold_and_group_table():
    tr, _ = load_all()
    d = tr.head(5000)
    oof, _ = cv_oof(lambda: make("boosted", n_trees=40), d, folds=3)
    t = best_thr(d.y, oof); r = at_thr(d.y, oof, t)
    assert 0 < r["selected"] < 1 and r["tpr"] > 0
    g = group_table(d, oof, t, "sex"); assert set(g.index) == {"Female", "Male"}
