import os, sys, pathlib
os.environ["FLIGHTS_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
import data as D, synth
from features import prepare, FEATS, LATE_COLS, rule_fit, rule_apply
from models import cv_clf, wauc


def build(n_tails=12):
    raw = D.standardise(synth.make_raw(n_tails=n_tails, seed=3))
    df, junk = D.recover_codes(raw)
    return D.add_airport_state(D.add_cascade(D.add_clock(df))), junk, raw


def test_clock_and_time_zone():
    r = pd.DataFrame({"MONTH": [1], "DAY": [1], "SCHEDULED_DEPARTURE": [900], "SCHEDULED_ARRIVAL": [1730], "SCHEDULED_TIME": [330.0],
                      "DEPARTURE_DELAY": [20.0], "ARRIVAL_DELAY": [10.0]})        # LA to New York: 5.5 hours in the air, clock moves 8.5 hours
    out = D.add_clock(r)
    assert out.t_sd[0] == 9 * 60                              # 0900 is 540 minutes, not 900
    assert out.t_sa[0] == 9 * 60 + 330 + 180                  # 3 hour time zone gap recovered from the numbers themselves
    assert out.t_aa[0] == out.t_sa[0] + 10 and out.t_ad[0] == out.t_sd[0] + 20


def test_recover_numeric_codes():
    df, junk, raw = build()
    n_before = int(D._num_mask(raw.ORIGIN_AIRPORT).sum())
    assert n_before > 0
    assert D._num_mask(df.ORIGIN_AIRPORT).sum() == 0 and D._num_mask(df.DESTINATION_AIRPORT).sum() == 0
    assert junk.accepted.all()
    truth = raw.ORIGIN_AIRPORT.astype(str).map({str(10000 + 37 * i): a for i, a in enumerate(synth.AIRPORTS)}).dropna()
    assert (df.ORIGIN_AIRPORT.astype(str).loc[truth.index] == truth).all()            # every repaired code is the true airport


def test_chain_uses_only_the_past():
    df, _, _ = build()
    d = df.sort_values(["TAIL_NUMBER", "t_sd"]).reset_index(drop=True)
    same = d.TAIL_NUMBER.astype(str).eq(d.TAIL_NUMBER.astype(str).shift(1))
    prev_aa = d.t_aa.shift(1); prev_ad = d.t_ad.shift(1)
    has_arr = d.prev_arr_delay.notna(); has_dep = d.prev_dep_delay.notna()
    assert has_arr.any() and has_dep.any()
    assert (same[has_arr] & (prev_aa[has_arr] <= d.t_sd[has_arr] - D.LEAD)).all()      # landed before T-2h
    assert (same[has_dep] & (prev_ad[has_dep] <= d.t_sd[has_dep] - D.LEAD)).all()      # left before T-2h
    assert (d.prev_arr_delay[has_arr] == d.ARRIVAL_DELAY.shift(1)[has_arr]).all()
    assert (d.slack.dropna() >= 0).all()


def test_airport_state_matches_brute_force():
    df, _, _ = build()
    rng = np.random.default_rng(0)
    for i in rng.choice(len(df), 25, replace=False):
        r = df.iloc[i]; h0 = int(np.floor((r.t_sd - D.LEAD) / 60))
        same = df[(df.ORIGIN_AIRPORT == r.ORIGIN_AIRPORT) & df.DEPARTURE_DELAY.notna()]
        hb = np.floor(same.t_ad / 60)
        m = same[(hb == h0 - 1) | (hb == h0 - 2)]
        assert (m.t_ad < r.t_sd - D.LEAD + 1e-9).all()                       # everything counted had happened before T-2h
        exp = m.DEPARTURE_DELAY.mean() if len(m) else np.nan
        assert (np.isnan(exp) and np.isnan(r.origin_delay_2h)) or abs(exp - r.origin_delay_2h) < 1e-3


def test_sample_weights_recover_totals():
    df, _, _ = build(n_tails=30)
    s = D.to_sample(df, rate=0.3)
    assert abs(s.w.sum() / len(df) - 1) < 0.1
    assert (s.w[s.ORIGIN_AIRPORT.astype(str).isin(D.HUBS)] == 1).all()


def test_no_leak_columns_in_features_and_splits():
    assert not set(FEATS) & set(LATE_COLS) and "ARRIVAL_DELAY" not in FEATS and "y15" not in FEATS
    df = prepare(build()[0])
    assert df[df.split == "train"].MONTH.max() <= 9 and df[df.split == "tune"].MONTH.unique().tolist() == [10]
    assert df[df.split == "exam"].MONTH.min() >= 11


def test_rule_and_model_beat_chance():
    df = prepare(build(n_tails=20)[0]); df["w"] = 1.0
    tr, va = df[(df.split == "train") & df.valid], df[(df.split == "tune") & df.valid]
    t, g0 = rule_fit(tr, ["airline", "hour"]); assert wauc(va.y15, rule_apply(va, t, g0, ["airline", "hour"])) > 0.5
    r = cv_clf(df, FEATS); assert len(r) == 3 and r.auc.mean() > 0.5
