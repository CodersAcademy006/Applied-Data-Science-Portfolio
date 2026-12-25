"""Tests for the split and scoring code. Run: python -m pytest tests -q (needs data/pwt.parquet from get_data.py)."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pw

P = pw.build(); DEV, EXAM, HID = pw.split(P)


def test_hidden_countries_never_in_dev():
    assert not set(DEV.countrycode) & HID and EXAM.hidden.sum() > 0


def test_dev_windows_end_before_exam_windows_start():
    assert DEV.year.max() + pw.H < EXAM.year.min()


def test_buffer_leaves_no_overlapping_training_row():
    for tr, te in pw.random_folds(DEV, buffer=4):
        a = DEV.iloc[tr][["countrycode", "year"]]; b = DEV.iloc[te][["countrycode", "year"]]
        tset = {c: np.array(g.year) for c, g in a.groupby("countrycode")}
        for c, y in zip(b.countrycode.iloc[:300], b.year.iloc[:300]):
            assert c not in tset or np.abs(tset[c] - y).min() > 4


def test_group_folds_keep_countries_whole():
    for tr, te in pw.group_folds(DEV):
        assert not set(DEV.countrycode.iloc[tr]) & set(DEV.countrycode.iloc[te])


def test_forward_folds_train_only_on_finished_windows():
    for (a, b), (tr, te) in zip(pw.FWD_BLOCKS, pw.forward_folds(DEV)):
        assert DEV.year.iloc[tr].max() + pw.H < DEV.year.iloc[te].min()


def test_skill_of_the_mean_is_zero_and_target_matches_definition():
    y = np.array([0.01, 0.03, 0.05]); assert abs(pw.skill(y, np.full(3, y.mean()), y.mean())) < 1e-12
    r = P.iloc[0]; s = pw.long_panel().set_index(["countrycode", "year"]).ly
    assert abs(r.g5 - (s[(r.countrycode, r.year + 5)] - s[(r.countrycode, r.year)]) / 5) < 1e-12
