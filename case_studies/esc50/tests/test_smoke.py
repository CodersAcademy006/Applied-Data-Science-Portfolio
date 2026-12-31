import os, sys, pathlib
os.environ["ESC_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np
import pytest
from audio import SR, SECONDS, power_spec, logmel, mfcc_from_logmel, hand_features, mel_filterbank, add_noise, speed, frame_rms_db
from data import load_meta, build_cache, folds_dev, dev_idx, exam_idx, assert_dev_only
from models import zoo, cv_oof, cluster_bootstrap, partial_dependence


def sine(f, n=SR * SECONDS, a=0.5): return (a * np.sin(2 * np.pi * f * np.arange(n) / SR)).astype(np.float32)


def test_sine_lands_in_the_right_band():
    lm = logmel(sine(1000)); band = int(lm.mean(1).argmax()); fb = mel_filterbank()
    centre = (np.linspace(0, SR / 2, 513) * fb[band]).sum() / fb[band].sum()
    assert abs(centre - 1000) < 150


def test_full_scale_sine_has_unit_power_and_silence_is_flagged():
    assert 0.6 < power_spec(sine(1000, a=1.0)).max() <= 1.05     # between bins a Hann window loses up to 1.4 dB
    assert (frame_rms_db(np.zeros(SR * SECONDS, np.float32)) < -90).all()


def test_features_finite_and_silence_aware():
    x = sine(440); x[SR * 2:] = 0                                     # 2 s of tone then digital silence
    a, names, groups = hand_features(x, True); b, _, _ = hand_features(x, False)
    assert np.isfinite(a).all() and len(a) == len(names) == len(groups)
    assert a[names.index("t_loudness_mean_db")] > b[names.index("t_loudness_mean_db")] + 3    # silence pulls the plain average down
    assert hand_features(np.zeros(SR * SECONDS, np.float32))[0].shape == a.shape             # an all-silent clip does not crash


def test_augmentations_keep_length():
    rng = np.random.default_rng(0); x = sine(300)
    assert len(speed(x, rng)) == len(x) and len(add_noise(x, 10, rng)) == len(x)


def test_real_sample_pipeline_and_sealed_fold():
    m = load_meta(); assert len(m) >= 50, "run: python get_data.py --sample"
    c = build_cache(m); assert c["X_active"].shape[0] == len(m) and np.isfinite(c["X_active"]).all()
    folds = folds_dev(m)
    assert len(folds) == 4
    for tr, va in folds:
        assert set(m.fold.values[tr]).isdisjoint(m.fold.values[va]); assert_dev_only(np.r_[tr, va], m)
    with pytest.raises(AssertionError): assert_dev_only(exam_idx(m), m)
    y = m.target.values; X = c["X_active"]
    acc, _ = cv_oof(zoo(c["names"])["Logistic regression"], X, y, folds)
    assert acc.mean() > 1.5 / m.target.nunique()                         # clearly above chance on real clips
    mu, lo, hi = cluster_bootstrap(np.r_[np.ones(5), np.zeros(5)], np.repeat(np.arange(5), 2), n=50); assert lo <= mu <= hi
    g, pd_ = partial_dependence(zoo(c["names"])["Logistic regression"].fit(X, y), X[:20], 0, y[0], n_grid=5); assert len(g) == 5


def test_group_confusion_reads_the_group_from_the_predicted_class():
    from data import group_confusion
    g = group_confusion([0, 1, 10, 11], [1, 12, 13, 2])         # classes 0-9 are animals, 10-19 natural soundscapes
    assert g.loc["animals", "animals"] == .5 and g.loc["animals", "natural soundscapes"] == .5
    assert g.loc["natural soundscapes", "natural soundscapes"] == .5
