import os, sys, pathlib
os.environ["RETAIL_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import pandas as pd
from data import load_raw, clean, audit
from features import build, DEV_CUTOFFS, FEATS
from models import zoo, cv_table, time_folds


def test_pipeline_smoke():
    sales, ret, anon, log = clean(load_raw())
    assert sales.cust.notna().all() and (sales.qty > 0).all() and (sales.price > 0).all()
    assert not sales.invoice.str.startswith("C").any()
    c = DEV_CUTOFFS[8]
    d = build(sales, ret, c)
    assert (d.recency >= 0).all() and d.y.isin([0, 1]).all()
    # no leakage: a customer whose first order is on/after the cutoff is never in the table
    first = sales.groupby("cust").date.min()
    assert (first.reindex(d.cust) < c).all()
    both = pd.concat([build(sales, ret, x) for x in DEV_CUTOFFS[4:12]], ignore_index=True)
    folds = time_folds(DEV_CUTOFFS[4:12], DEV_CUTOFFS[8:12])
    for tr, v in folds:
        assert max(tr) + pd.Timedelta(days=90) <= v
    r = cv_table(zoo()["Logistic regression"], both, FEATS, folds)
    assert len(r) > 0 and r.auc.mean() > 0.5
