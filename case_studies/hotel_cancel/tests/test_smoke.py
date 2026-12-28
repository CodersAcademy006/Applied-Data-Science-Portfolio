import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from data import load_raw, clean, audit, DEV_END
from features import add_features, NUM, CAT
from models import logit, cv_scores

def test_pipeline_smoke():
    df, _ = clean(load_raw()); f = add_features(df)
    assert (audit(df)["adr < 0"], audit(df)["adr > 1000"], audit(df)["no guests at all"]) == (0, 0, 0)
    dev = f[f.arrival_date <= DEV_END].sample(15000, random_state=0).sort_values("arrival_date").reset_index(drop=True)
    s = cv_scores(lambda: logit(), dev, NUM + CAT, k=2)
    assert s.auc.mean() > .7
