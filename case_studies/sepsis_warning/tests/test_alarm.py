"""Hand-checked cases for the alarm simulator and the causal features."""
import sys, pathlib
import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import sepsis as S


def toy():
    # patient 1: sepsis, onset hour 20. patient 2: no sepsis. 19 and 10 hours.
    pid = np.r_[np.ones(19), np.full(10, 2)]
    t = np.r_[np.arange(1, 20), np.arange(1, 11)]
    onset = np.r_[np.full(19, 20.0), np.full(10, np.nan)]
    return {"pid": pid, "t": t, "onset": onset}


def test_refractory_and_warning():
    m = toy()
    score = np.zeros(29)
    score[[2, 3, 10, 11, 20]] = 1          # hours 3, 4, 11, 12 for patient 1 and hour 2 for patient 2
    assert S.alarms(score, m, 0.5, refractory=8).tolist() == [2, 10, 20]
    w = S.Ward(m, horizon=12)
    warn, false = w.per_patient(score, 0.5, 8)
    assert warn.tolist() == [9, 0]         # first useful alarm at hour 11, onset 20
    assert false.tolist() == [1, 1]        # hour 3 is 17 hours early; hour 2 of the healthy patient
    assert w.bed_days == (29 - 12) / 24


def test_budget_is_respected():
    m = toy()
    score = np.random.default_rng(0).random(29)
    w = S.Ward(m)
    for b in [0.0, 1.0, 3.0]:
        assert w.budget(score, b)["false_per_bed_day"] <= b


def test_features_only_look_back():
    rng = np.random.default_rng(1)
    x = pd.DataFrame({c: np.where(rng.random(60) < 0.5, np.nan, rng.random(60)) for c in S.VITALS + S.LABS}, dtype="float32")
    x["Patient_ID"] = np.repeat([1, 2], 30)
    x["ICULOS"] = np.r_[np.arange(30), np.arange(30)].astype("float32")
    for c in ["HospAdmTime", "Unit1", "Unit2", "Age", "Gender"]:
        x[c] = 1.0
    full, _ = S.features(x)
    changed = x.copy()
    changed.loc[20:29, S.VITALS + S.LABS] = 99.0          # rewrite patient 1's future
    again, _ = S.features(changed)
    pd.testing.assert_frame_equal(full.iloc[:20], again.iloc[:20])
    pd.testing.assert_frame_equal(full.iloc[30:], again.iloc[30:])
