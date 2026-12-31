import os, sys, pathlib
os.environ["COVER_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
from data import load_dev_exam, RAW_FEATS
from features import engineer, ALL_FEATS
from models import zoo, cv_table, proba_full, score


def test_pipeline_smoke():
    raw, df, ex, tries = load_dev_exam()
    assert len(raw) == 20000 and raw[RAW_FEATS].shape[1] == 54
    assert (raw[[c for c in raw if c.startswith("Wilderness")]].sum(axis=1) == 1).all()      # exactly one wilderness flag per row
    assert df.y.between(0, 6).all() and 0.1 < ex.mean() < 0.4
    # exam and dev share no block, so no area is seen on both sides
    assert not set(df.block[ex]) & set(df.block[~ex])
    X = engineer(raw[RAW_FEATS])[ALL_FEATS]
    assert np.isfinite(X.values).all()
    dev = np.where(~ex)[0][:3000]
    r = cv_table(zoo()["Random forest"], X.iloc[dev].reset_index(drop=True), df.y.values[dev], df.block.values[dev])
    assert len(r) == 3 and r.accuracy.mean() > 0.4


def test_cells_ratio_counts_one_tuning_fold():
    from models import cells_ratio
    assert cells_ratio(200_000, 25_000) == 12
