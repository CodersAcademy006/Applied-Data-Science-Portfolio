import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from data import load_raw, clean, audit, time_split
from features import add_features, BASE
from models import zoo, cv, cost

def test_pipeline_smoke():
    df, _ = clean(load_raw()); assert audit(df)["exact duplicate rows"] == 0
    f = add_features(df)
    tr, te = time_split(f); assert tr.Time.max() <= te.Time.min()
    s = tr.sample(30000, random_state=0).sort_values("Time"); X, y = s[BASE], s.Class
    t, _ = cv(lambda: zoo()["Logistic regression"], X, y, k=3)
    assert t.pr_auc.mean() > .3
    assert cost([1, 0], [100, 50], [0, 1]) == 105
