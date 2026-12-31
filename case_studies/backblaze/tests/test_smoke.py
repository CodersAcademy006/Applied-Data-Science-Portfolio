import os, sys, pathlib, subprocess
os.environ["BACKBLAZE_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import pytest
from data import DATA, load_drives, load_days, drive_table, clean_days, add_labels, dev_exam, split_dates, exam_drive_mask, healthy_sample_mask
import survival as sv
import pred


@pytest.fixture(scope="module")
def tables():
    if not (DATA / "drives.parquet").exists():
        subprocess.run([sys.executable, str(ROOT / "get_data.py"), "--synthetic"], check=True)
    d = drive_table(load_drives()); days, _ = clean_days(load_days())
    return d, days, add_labels(days, d)


def test_one_row_per_drive_and_weights(tables):
    d, days, lab = tables
    assert d.serial_number.is_unique and d.event.sum() > 20
    # weights: failed drives 1, healthy sample k; weighted drive count of kept rows approximates the fleet
    k = int(days.weight.max())
    est = days.groupby("serial_number").weight.first().sum()
    assert abs(est - len(d)) / len(d) < .15
    assert (d.age_out > d.age_in)[d.usable].all()


def test_labels_have_no_future(tables):
    d, days, lab = tables
    assert (lab[lab.y == 1].days_to_fail.between(1, 30)).all()
    assert (lab.days_to_fail.dropna() >= 1).all()                       # failure-day row removed
    healthy = lab[lab.days_to_fail.isna()]
    assert healthy.date.max() <= days.date.max() - pd.Timedelta(days=30)


def test_split_is_clean(tables):
    d, days, lab = tables
    dev, exam = dev_exam(lab)
    assert set(dev.serial_number).isdisjoint(set(exam.serial_number))
    dev_end, exam_start = split_dates(lab)
    assert dev.date.max() + pd.Timedelta(days=30) < exam.date.min()
    assert len(exam) > 0 and exam.y.sum() > 0 and dev.y.sum() > 0


def test_km_matches_hand_example():
    # 4 drives, no censoring, failing at ages 1,2,3,4 -> S = .75,.5,.25,0
    c = sv.km(np.zeros(4), np.array([1, 2, 3, 4.]), np.ones(4))
    assert np.allclose(c.S, [.75, .5, .25, 0])
    # delayed entry: a drive that enters at 2.5 is not in the risk set at age 1 or 2
    c2 = sv.km(np.array([0, 0, 0, 2.5]), np.array([1, 2, 3, 4.]), np.ones(4))
    assert np.allclose(c2.n_risk, [3, 2, 2, 1])


def test_poisson_and_afr():
    lo, hi = sv.poisson_ci(10, 100.0)
    assert lo < .1 < hi and abs(lo - .0479) < .002 and abs(hi - .1837) < .002
    assert sv.poisson_ci(0, 100.0)[0] == 0


def test_cox_recovers_effect():
    rng = np.random.default_rng(1); n = 4000
    x = rng.integers(0, 2, n).astype(float)
    t = rng.exponential(1 / (0.01 * np.exp(0.7 * x)))
    cens = rng.uniform(20, 150, n); exit_ = np.minimum(t, cens); ev = (t <= cens).astype(int)
    r = sv.cox_fit(x[:, None], np.zeros(n), exit_, ev)
    assert r["converged"] and abs(r["beta"][0] - .7) < .2
    chi, k, p = sv.logrank(np.zeros(n), exit_, ev, x)
    assert p < 1e-6


def test_prediction_end_to_end(tables):
    d, days, lab = tables
    lab = pred.add_features(lab)
    dev, exam = dev_exam(lab)
    cols = pred.feature_list(dev)
    m = pred.Boost(n_estimators=40, n_jobs=1).fit(dev[cols], dev.y, dev.weight)
    s = m.predict_proba(exam[cols])
    assert pred.w_auc(exam.y.to_numpy(), s, exam.weight.to_numpy()) > .55
    thr = pred.threshold_for_budget(s, exam.weight.to_numpy(), 5)
    g = pred.drive_alarms(exam, s, thr)
    assert pred.drive_level(g)["failures"] > 0
    bs = pred.cluster_bootstrap(exam, s, thr, n=20)
    assert len(bs) > 5
    c = pred.cost(g, 1000, 100)
    assert c["cost"] <= c["do_nothing"] + c["healthy_swapped"] * 100 + 1


def test_funnel_lower_edge_is_zero_when_no_failure_is_likely():
    lo, hi = sv.funnel_limits(0.0137, np.array([10.0, 1000.0]))     # 0.14 and 13.7 failures expected
    assert lo[0] == 0 and hi[0] > 0
    assert 0 < lo[1] < 0.0137 < hi[1]
