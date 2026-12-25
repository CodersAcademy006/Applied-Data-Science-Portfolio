"""Checks on the pipeline with a 1-in-12 sample of readers (BOOK_SAMPLE=1). Needs data/raw from get_data.py."""
import os, sys, pathlib
os.environ["BOOK_SAMPLE"] = "1"
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
import numpy as np, scipy.sparse as sp
import data as D, recs as R, evalrec as E


def setup():
    r, b, info = D.load_clean(); r, cold = D.split(r)
    T, _ = D.tag_matrix(b)
    return r, b, T, cold


def test_split_has_no_leak():
    r, b, T, cold = setup()
    assert not r.duplicated(["u", "i"]).any()                       # one row per (reader, book)
    assert set(r.part.unique()) == {"train", "light", "val", "exam", "cold_val", "cold_exam"}
    assert r[r.part.isin(["cold_val", "cold_exam"])].i.isin(cold).all() and not r[~r.part.isin(["cold_val", "cold_exam"])].i.isin(cold).any()
    n = r[~r.i.isin(cold)].groupby("u").size()
    light = r[r.part == "light"].u.unique()
    assert (n[light] < D.MIN_EVAL).all()                            # light readers are exactly the short ones
    tested = r[r.part == "exam"].u.unique()
    assert (n[tested] >= D.MIN_EVAL).all() and (r[r.part == "train"].groupby("u").size().reindex(tested).fillna(0) >= 1).all()   # every tested reader keeps some training ratings


def test_metrics_by_hand():
    # 3 readers, 6 books. The model lists books by score; reader 0 liked book 2 (rank 1), reader 1 liked book 5 (rank 3), reader 2 liked book 0 (not in the top 2).
    class Fix:
        name = "fix"
        def fit(self, c): return self
        def score(self, H):
            S = np.zeros((3, 6), np.float32); S[0, [2, 1, 0]] = [9, 8, 7]; S[1, [4, 3, 5]] = [9, 8, 7]; S[2, [1, 2, 3]] = [9, 8, 7]; return S
    H = sp.csr_matrix((3, 6), dtype=np.float32)
    Rel = sp.csr_matrix(([1, 1, 1], ([0, 1, 2], [2, 5, 0])), shape=(3, 6))
    o = E.run(Fix(), H, Rel, kmax=5)
    assert list(o["hit5"]) == [1, 1, 0] and abs(o["ndcg5"][0] - 1.0) < 1e-6 and abs(o["ndcg5"][1] - 0.5) < 1e-6   # rank 3 -> 1/log2(4) = 0.5


def test_seen_books_are_never_recommended_and_models_beat_random():
    r, b, T, cold = setup()
    tr = r[r.part.isin(["train", "light"])]; nu = int(r.u.max()) + 1
    ctx = R.Ctx(D.csr(tr, nu, 10000, "rating"), b, T, cold)
    users = D.pick_eval_users(r, "val", 300)
    H = E.hist_matrix(r, ["train", "light"], users, 10000); Rel = E.rel_matrix(r, "val", users, 10000)
    assert H.multiply(Rel).nnz == 0
    knn = R.ItemKNN(30, 10).fit(ctx); o = E.run(knn, H, Rel)
    Hd = H.toarray(); assert not np.take_along_axis(Hd, o["top"], 1).any()
    rnd = E.run(R.Random().fit(ctx), H, Rel)
    assert o["hit10"].mean() > 5 * rnd["hit10"].mean()
    assert E.reveal(H, 2).getnnz(1).max() <= 2
