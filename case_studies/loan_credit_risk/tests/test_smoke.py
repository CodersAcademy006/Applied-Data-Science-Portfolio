import os, sys, pathlib
os.environ["LCR_SMOKE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from lcr import load, design, lgbm, folds, oof, fold_auc, conformal_q, conf_sets, referral_profit, ks, ece, Scorecard, split_exam
from sklearn.metrics import roc_auc_score


def test_pipeline_smoke():
    if not (ROOT / "data" / "credit_risk.csv").exists():
        import subprocess; subprocess.run([sys.executable, str(ROOT / "get_data.py")], check=True)
    d, log, i_dev, i_ex = load()
    assert not (set(i_dev) & set(i_ex)) and len(i_dev) + len(i_ex) == len(d)
    assert d.age.max() <= 100 and not d.duplicated().any()
    X, y = design(d.iloc[i_dev]), d.iloc[i_dev].y.to_numpy()
    assert X.shape[0] == len(y) and np.isfinite(X.drop(columns=["rate", "emp"]).to_numpy()).all()
    fl = folds(y, 3)
    for tr, va in fl: assert not (set(tr) & set(va))
    assert fold_auc(lgbm(n_estimators=60), X, y, fl).mean() > .8
    assert roc_auc_score(y, oof(Scorecard(), X, y, fl)) > .7


def test_conformal_coverage():
    rng = np.random.default_rng(0); n = 6000; y = (rng.random(n) < .25).astype(int); p = np.clip(.15 + .5 * y + rng.normal(0, .2, n), 0.01, .99)
    cal, ev = np.arange(n) < n // 2, np.arange(n) >= n // 2
    q = conformal_q(p[cal], y[cal], .1); c = conf_sets(p[ev], q)
    cov1 = ((c == 1) | (c == 2))[y[ev] == 1].mean(); cov0 = ((c == 0) | (c == 2))[y[ev] == 0].mean()
    assert cov1 > .85 and cov0 > .85
    g = np.ones(n); assert referral_profit(y, p, g, g, .4, np.where(c := conf_sets(p, q), c, c), 0.0, 1.0).shape == (n,)
