import sys, pathlib
import numpy as np, pandas as pd, pytest
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from data import load_raw, clean, icd_group, audit, DATA
from features import add_features, make_X
from models import split, scores, recall_at_precision, recall_at_topk, lgbm, cv_oof


def test_icd_groups():
    g = icd_group(["250.83", "414", "V57", "E909", "786", "?", "715", "999", "150"])
    assert list(g) == ["Diabetes", "Circulatory", "Supplementary (V/E codes)", "Supplementary (V/E codes)", "Respiratory", "Missing", "Musculoskeletal", "Injury", "Neoplasms"]


def test_metrics_on_toy():
    y = np.array([0, 0, 0, 0, 1, 1, 0, 1, 0, 0]); p = np.array([.1, .2, .1, .3, .9, .8, .2, .7, .1, .4])
    s = scores(y, p)
    assert s["roc_auc"] == 1.0 and s["pr_auc"] == 1.0
    assert recall_at_precision(y, p, .9) == 1.0 and recall_at_topk(y, p, .3) == 1.0


@pytest.mark.skipif(not DATA.exists(), reason="data/diabetic_data.csv not downloaded (run get_data.py)")
def test_pipeline_smoke():
    raw = load_raw(); pats = raw.patient_nbr.drop_duplicates().sample(frac=.15, random_state=0)
    raw = raw[raw.patient_nbr.isin(pats)].reset_index(drop=True)
    df, log = clean(raw); f = add_features(df)
    assert not df.discharge_disposition_id.isin([11, 13, 14, 19, 20, 21]).any(), "died or hospice stays left in"
    assert (df.race == "?").sum() == 0 and set(df.y) == {0, 1}
    assert audit(raw)["rows"] == len(raw)
    tr, te = split(f)
    assert not (set(f.patient_nbr.iloc[tr]) & set(f.patient_nbr.iloc[te])), "a patient is on both sides of the split"
    X = make_X(f); Xt, yt = X.iloc[tr].reset_index(drop=True), f.y.iloc[tr].reset_index(drop=True)
    folds, oof = cv_oof(lgbm(n_estimators=60, n_jobs=1), Xt, yt, f.patient_nbr.iloc[tr].reset_index(drop=True), k=3)
    assert folds.pr_auc.mean() > yt.mean(), "model should beat the base rate"


def test_same_order_checks_the_whole_ranking():
    from models import same_order
    t = pd.DataFrame({"PR-AUC": [.1, .2, .3], "a": [1, 2, 3], "b": [2, 1, 3]}, index=list("xyz"))     # b has the same winner only
    assert same_order(t, ["a", "b"]) == ["a"]
