import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
import numpy as np, pandas as pd
import data, models as M


def frame():
    """Two companies, five filings each, newest first as in the real file."""
    rows = []
    for st, nis in [("AAA", [5, -1, 3, 2, 4]), ("BBB", [-2, -3, 1, -1, 2])]:
        for i, ni in enumerate(nis):
            rows.append(dict(stock=st, fd=pd.Timestamp("2018-12-01") - pd.Timedelta(days=91 * i), netincomeloss=float(ni) * 1e6,
                             liabilitiesandstockholdersequity=1e8, filing_date="x", **{"Unnamed:_0": len(rows)}))
    df = pd.DataFrame(rows)
    for c in ["commonstocksharesissued", "assetscurrent", "accountspayablecurrent", "commonstockvalue", "liabilities", "stockholdersequity", "earningspersharebasic",
              "revenues", "grossprofit", "operatingexpenses", "cash", "depreciation", "dividends", "operatingcycle"]:
        df[c] = np.nan
    return df


def test_label_comes_from_next_filing_and_lag_from_earlier():
    df = frame(); df["file_order"] = np.arange(len(df)); d = data.build(df.sort_values(["stock", "fd"]).reset_index(drop=True))
    a = d[d.stock == "AAA"].reset_index(drop=True)          # oldest first: 4, 2, 3, -1, 5
    assert list(a.y[:4]) == [1, 1, 0, 1] and np.isnan(a.y.iloc[4])
    assert a.lag_ni_pos.iloc[3] == 1 and np.isnan(a.lag_ni_pos.iloc[0]) and a.lag_ni_pos.iloc[4] == 0


def test_split_purges_rows_whose_label_is_known_only_after_the_exam_starts():
    df = frame(); d = data.build(df.sort_values(["stock", "fd"]).reset_index(drop=True))
    dev, exam, purged = data.split(d, start=pd.Timestamp("2018-09-01"))
    assert (dev.next_fd < pd.Timestamp("2018-09-01")).all() and (exam.fd >= pd.Timestamp("2018-09-01")).all()
    assert len(purged) >= 1 and (purged.next_fd >= pd.Timestamp("2018-09-01")).all()
    assert not set(map(tuple, dev[["stock", "fd"]].values)) & set(map(tuple, exam[["stock", "fd"]].values))


def test_file_order_shift_returns_the_next_filing():
    df = frame(); df["file_order"] = np.arange(len(df)); d = data.build(df.sort_values(["stock", "fd"]).reset_index(drop=True)).sort_values("file_order")
    bug = d.groupby("stock", sort=False).ni_pos.shift(1)
    ok = bug.notna() & d.y.notna()
    assert (bug[ok] == d.y[ok]).all()


def test_persistence_uses_training_switch_rates():
    tr = pd.DataFrame(dict(ni_pos=[1, 1, 1, 1, 0, 0], y=[1, 1, 1, 0, 0, 1])); te = pd.DataFrame(dict(ni_pos=[1, 0, np.nan]))
    p = M.persistence(tr, te); assert np.allclose(p[:2], [.75, .5]) and abs(p[2] - 4 / 6) < 1e-9


def test_cluster_bootstrap_range_contains_the_point_estimate_and_flat_scores_give_half():
    rs = np.random.RandomState(0); y = (rs.rand(600) < .5).astype(int); g = np.repeat(np.arange(100), 6); p = y * .3 + rs.rand(600) * .6
    lo, hi = M.cluster_boot(y, p, g, M.auc_fn, 100); assert lo < M.scores(y, p)["auc"] < hi
    assert abs(M.scores(y, np.full(600, .3))["auc"] - .5) < 1e-9


def test_rolling_windows_never_train_on_a_label_known_after_the_window_starts():
    d = pd.DataFrame(dict(fd=pd.to_datetime(["2014-05-01", "2014-12-20", "2015-03-01", "2016-02-01"]), next_fd=pd.to_datetime(["2014-08-01", "2015-02-01", "2015-06-01", "2016-05-01"])))
    (y, tr, va), = M.rolling_windows(d, (2015,)); assert list(tr) == [0] and list(va) == [2]
