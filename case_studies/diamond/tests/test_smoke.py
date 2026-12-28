import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from data import load_raw, clean, audit
from features import add_features, BASE, ORD, ENG
from models import zoo, cv_table

def test_pipeline_smoke():
    df, _ = clean(load_raw()); f = add_features(df).sample(2000, random_state=0)
    assert audit(df)["zero x/y/z"] == 0 and audit(df)["exact duplicate rows"] == 0
    X, y = f[BASE + ORD + ENG], f.price
    s = cv_table(zoo()["Straight line on log price"], X, y, k=3)
    assert s["explained_pct"].mean() > 80
