import os, sys, pathlib
os.environ["RR_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd, pytest
import data as D, recs as R, evalrec as E


def toy():
    """Two clear groups: visitors who look at items 1,2,3 together and visitors who look at 7,8,9 together."""
    rows, t = [], pd.Timestamp("2015-06-01")
    for u in range(60):
        items = [1, 2, 3] if u % 2 == 0 else [7, 8, 9]
        for i, it in enumerate(items):
            rows.append((t + pd.Timedelta(minutes=5 * i, days=u % 5), 1000 + u, 0, it, -1, len(rows)))
    return pd.DataFrame(rows, columns=["ts", "user", "ev", "item", "trans", "pos"])


def test_sessions_split_on_gap():
    d = pd.DataFrame({"ts": pd.to_datetime(["2015-06-01 10:00", "2015-06-01 10:10", "2015-06-01 11:00", "2015-06-01 10:00"]), "user": [1, 1, 1, 2],
                      "ev": 0, "item": [1, 2, 3, 4], "trans": -1, "pos": range(4)})
    s = D.add_sessions(d, 30).sort_values("pos")
    assert s.groupby("user").sess.nunique().to_dict() == {1: 2, 2: 1}


def test_bot_rule_and_clean():
    d = toy(); big = pd.DataFrame({"ts": pd.Timestamp("2015-07-01") + pd.to_timedelta(np.arange(600), "s"), "user": 5, "ev": 0, "item": 1, "trans": -1, "pos": 10_000 + np.arange(600)})
    ev, bots, log = D.clean(pd.concat([d, big], ignore_index=True), max_events=500)
    assert set(bots.user) == {5} and 5 not in set(ev.user) and "sess" in ev


def test_metrics_by_hand():
    import scipy.sparse as sp
    Rm = sp.csr_matrix(np.array([[0, 1, 0, 1], [1, 0, 0, 0]], float))
    rec = np.array([[2, 1, 3, 0], [0, 1, 2, 3]])
    pu, hit = E.per_user(rec, Rm, ks=(1, 2, 4))
    assert pu["first"].tolist() == [2, 1] and pu["hit1"].tolist() == [0, 1] and pu["hit2"].tolist() == [1, 1]
    assert pu["recall4"].tolist() == [1.0, 1.0] and pu["recall2"].tolist() == [.5, 1.0] and np.allclose(pu["rr"], [.5, 1.0])


def test_models_find_planted_structure_without_leakage():
    ev = D.add_sessions(toy())
    cut = pd.Timestamp("2015-06-04")
    tr = ev[ev.ts < cut]; ctx = R.Ctx(tr, cut)
    H, Seen = R.histories(tr, np.array([1000, 1001]), ctx.vocab)   # visitor 1000 saw 1,2,3; visitor 1001 saw 7,8,9
    assert tr.ts.max() < cut
    for m in (R.CoVisit(), R.ItemCosine(shrink=0), R.NextItem(last_n=3)):
        m.fit(ctx)
        # remove item 3 from the history of visitor 1000 and ask: should get 3 back from items 1,2
        hist = R.to_csr(R.pair_table(tr[(tr.user == 1000) & (tr.item != 3)], ctx.vocab), np.array([1000]), ctx.n_items)
        rec = m.recommend(hist, 3)
        assert ctx.vocab.items[rec[0][0]] == 3, m.name


def test_pipeline_on_sample():
    if not D.EVENTS.exists():
        pytest.skip("run get_data.py --sample first")
    ev = D.load_clean(); sp_ = D.split_times(ev)
    tr = ev[ev.ts < sp_["valid_start"]]; va = D.between(ev, sp_["valid_start"], sp_["exam_start"])
    assert tr.ts.max() < sp_["valid_start"] <= va.ts.min()
    ctx = R.Ctx(tr, sp_["valid_start"])
    es = E.build_eval(ctx, va, "view")
    first_future = tr.groupby("user").ts.max()
    assert (first_future.reindex(es.keys).dropna() < sp_["valid_start"]).all()     # histories only use the past
    for m in (R.Popular(), R.CoVisit(), R.ItemCosine(), R.SVDRec(4), R.NextItem()):
        r = E.score_model(m.fit(ctx), es, ctx)
        assert r["rec"].shape == (len(es.keys), 20) and r["rec"].max() < ctx.n_items
        assert 0 <= r["pu"]["hit10"].mean() <= 1
    # seen items are never recommended when excluded
    rec = R.CoVisit().fit(ctx).recommend(es.H, 10, es.Seen)
    assert not any(es.Seen[i, rec[i]].sum() for i in range(min(50, len(rec))))


def test_prune_topn_leaves_the_input_alone():
    """Pruning a neighbour list must not change the raw counts it was built from (a past bug on the full data)."""
    import scipy.sparse as sp
    C = sp.random(200, 200, density=.3, format="csr", dtype=np.float32, random_state=1)
    before = (C.nnz, C.data.copy(), C.indices.copy())
    M = R.prune_topn(sp.csr_matrix(C, dtype=np.float32), 10)
    assert M.getnnz(1).max() <= 10
    assert C.nnz == before[0] and (C.data == before[1]).all() and (C.indices == before[2]).all()
    C.multiply(1.0 / np.arange(1, 201))        # still a valid matrix
