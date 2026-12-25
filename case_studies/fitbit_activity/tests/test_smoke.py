"""Checks on the study's own code: unknown stays unknown, features see only the past, the sealed exam stays sealed, a person never trains their own forecast."""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT / "src")]
import numpy as np, pandas as pd
from data import load_daily, dev_daily, EXAM_START, V_START, V_END, KS
from features import build_rows, POP_NO_SLEEP
from models import window_table, shrink_pred, unlog

D = load_daily(); ROWS = build_rows(dev_daily())


def test_not_worn_days_are_unknown_not_zero():
    assert D.steps_w[~D.worn].isna().all() and (D.steps_w.dropna() > 0).all()
    assert (D[D.worn].n_minutes == 1440).all() and (D[D.worn].moving_minutes >= 30).all()


def test_dev_data_has_no_exam_days():
    assert dev_daily().date.max() < EXAM_START and ROWS.date.max() < EXAM_START


def test_target_is_the_next_day():
    p = D.person.iloc[0]; g = D[D.person == p].set_index("date").steps_w
    r = ROWS[ROWS.person == p].set_index("date")
    t = r.index[5]; assert r.loc[t, "y"] == g.loc[t]            # row dated t forecasts day t (origin is t-1)
    assert r.loc[t, "lag1"] == g.get(t - pd.Timedelta(days=1), np.nan) or np.isnan(r.loc[t, "lag1"])


def test_features_use_only_the_past():
    full = D.copy(); t0 = pd.Timestamp("2016-04-10")
    changed = full.copy(); m = changed.date > t0; changed.loc[m, ["steps_w", "steps", "moving_minutes", "sleep_h"]] = 99999.0
    a, b = build_rows(full[full.date < EXAM_START]).set_index(["person", "date"]), build_rows(changed[changed.date < EXAM_START]).set_index(["person", "date"])
    idx = [i for i in a.index if i[1] <= t0 and i in b.index]
    cols = POP_NO_SLEEP
    assert np.allclose(a.loc[idx, cols].fillna(-1).values, b.loc[idx, cols].fillna(-1).values)


def test_person_never_trains_their_own_forecast():
    p = ROWS.person.value_counts().index[0]
    base = window_table(ROWS, V_START, V_END, KS, POP_NO_SLEEP, only=[p])
    if base.empty: return
    r2 = ROWS.copy(); r2.loc[r2.person == p, "y"] *= 10
    r2.loc[r2.person == p, ["lag1", "lag2", "m3", "m7", "sw"]] *= 1          # features stay; targets of this person changed
    again = window_table(r2, V_START, V_END, KS, POP_NO_SLEEP, only=[p])
    assert np.allclose(base.popf.values, again.popf.values)                  # population forecast cannot depend on the person's own targets


def test_zero_history_means_no_shift_and_full_trust_in_the_limit():
    t = window_table(ROWS, V_START, V_END, KS, POP_NO_SLEEP).head(30)
    assert np.allclose(shrink_pred(t, 0, 5.0), unlog(t.popf))
    assert np.allclose(shrink_pred(t, 21, 1e-9), unlog(t.popf + t["off_21"]), rtol=1e-6)
