import os, sys, pathlib
os.environ["PAYSIM_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import data as D
from features import add_model_cols, feats, LADDER
from models import zoo, cv, topk, to_real_prob, rule_table


def test_pipeline_smoke():
    full, s = D.build_all()
    assert full.step.is_monotonic_increasing and len(s) < len(full)
    # frauds only in the two scope types, and all of them survive sampling
    assert set(full[full.is_fraud == 1].type) <= set(D.SCOPE) and s.is_fraud.sum() == full[full.type.isin(D.SCOPE)].is_fraud.sum()
    # weights put the real mix back: weighted rows equal the in-scope row count (within sampling noise)
    n_scope = full.type.isin(D.SCOPE).sum()
    assert abs(s.w.sum() - n_scope) / n_scope < 0.05
    # past-only features: first sight of an account has zero history, and nothing counts same-hour rows
    first = full.groupby("dest_id").step.transform("min")
    assert (full.dest_n_past[full.step == first] == 0).all()
    one = full.groupby(["dest_id", "step"]).dest_id.transform("size")
    assert (full.dest_n_past + one <= full.groupby("dest_id").dest_id.transform("size")).all()
    # label lag: a fraud's own destination history never includes itself or frauds from the last LABEL_LAG hours
    f = full[full.is_fraud == 1]
    assert (f.dest_fraud_past <= full.groupby("dest_id").is_fraud.transform("sum").loc[f.index] - 1).all()
    s = add_model_cols(s); dev, exam = D.split(s)
    assert dev.step.max() <= D.DEV_END < exam.step.min()
    cols = feats(LADDER[-1][1])
    r = cv(zoo()["Boosted trees"], dev, cols)
    assert len(r) > 0 and r.pr.mean() > 0
    rec, prec = topk(dev.is_fraud, dev.amount, dev.w)
    assert 0 <= rec <= 1 and 0 <= prec <= 1
    assert 0 < to_real_prob(np.array([.5]), .05)[0] < .5
    tree = zoo()["Small tree (4 leaves)"].fit(dev[cols], dev.is_fraud)
    assert len(rule_table(tree, dev, cols)) == tree.get_n_leaves()
