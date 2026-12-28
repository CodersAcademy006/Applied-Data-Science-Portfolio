"""Evaluation: who is asked, what counts as a hit, per-user metrics and bootstrap ranges."""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from data import LIKE, BOOT, csr

KS = (5, 10, 20)
CH = 500


def rel_matrix(r, part, users, n_items, like=LIKE):
    f = r[(r.part == part) & (r.rating >= like)]
    f = f[f.u.isin(users)]
    return csr(f.assign(rating=1), r.u.max() + 1, n_items, "one")[users]


def hist_matrix(r, parts, users, n_items):
    f = r[r.part.isin(parts) & r.u.isin(users)]
    return csr(f, r.u.max() + 1, n_items, "rating")[users]


def run(model, H, Rel, allowed=None, kmax=20):
    """Top-kmax list for every row of H (never lists a book the user already rated) and per-user metrics.
    Returns dict with arrays hit/recall/ndcg per k plus the top lists."""
    n, m = H.shape
    top = np.zeros((n, kmax), np.int32)
    for a in range(0, n, CH):
        b = min(a + CH, n)
        S = np.asarray(model.score(H[a:b]), dtype=np.float32).copy()
        S[H[a:b].toarray() > 0] = -1e9
        if allowed is not None: S[:, ~allowed] = -1e9
        # ties (e.g. zero scores) are broken by a tiny deterministic jitter so that no model wins by item order
        S += np.random.default_rng(a).random(S.shape, dtype=np.float32) * 1e-6
        idx = np.argpartition(-S, kmax, axis=1)[:, :kmax]
        o = np.argsort(-np.take_along_axis(S, idx, 1), axis=1)
        top[a:b] = np.take_along_axis(idx, o, 1)
    relc = Rel.tocsr(); nrel = np.asarray(relc.sum(1)).ravel().astype(int)
    hitmat = np.zeros((n, kmax), bool)
    for a in range(0, n, CH):
        b = min(a + CH, n)
        hitmat[a:b] = np.take_along_axis(relc[a:b].toarray() > 0, top[a:b], 1)
    out = {"top": top, "nrel": nrel}
    disc = 1 / np.log2(np.arange(2, kmax + 2))
    for k in KS:
        h = hitmat[:, :k]
        out[f"hit{k}"] = h.any(1).astype(float)
        out[f"recall{k}"] = h.sum(1) / np.maximum(nrel, 1)
        dcg = (h * disc[:k]).sum(1); ideal = np.cumsum(disc[:k])[np.minimum(nrel, k) - 1]
        out[f"ndcg{k}"] = dcg / np.maximum(ideal, 1e-9)
    return out


def boot(x, n=BOOT, seed=0, idx=None):
    """Mean and 95% bootstrap range of a per-user vector. idx can be reused so that two models are resampled the same way."""
    x = np.asarray(x, float); rng = np.random.default_rng(seed)
    if idx is None: idx = rng.integers(0, len(x), (n, len(x)))
    m = x[idx].mean(1)
    return float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_idx(n_users, n=BOOT, seed=0):
    return np.random.default_rng(seed).integers(0, n_users, (n, n_users))


def paired(a, b, idx):
    d = np.asarray(a, float) - np.asarray(b, float)
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def beyond(top, k, pop_pct, n_items, share, allowed=None):
    """Coverage = share of books that appear in anyone's top k. Popularity percentile = how high up the popularity ranking the listed books sit
    (1.0 = the most popular book). Novelty = average -log2 of the book's share of all Goodreads ratings (higher = rarer books). Gini = how unequal the number of times each book is listed is (0 = all equal, 1 = one book gets everything)."""
    t = top[:, :k]
    cnt = np.bincount(t.ravel(), minlength=n_items).astype(float)
    pool = n_items if allowed is None else int(allowed.sum())
    s = np.sort(cnt); cs = np.cumsum(s)
    gini = float((n_items + 1 - 2 * (cs / cs[-1]).sum()) / n_items) if cs[-1] > 0 else np.nan
    p = cnt / cnt.sum()
    return {"coverage": float((cnt > 0).sum() / pool), "pop_pct": float(pop_pct[t].mean()), "gini": gini,
            "novelty": float(-np.log2(share[t]).mean())}


def rating_metrics(model, pairs, H_by_user=None):
    p = model.predict(pairs.u.values, pairs.i.values)
    err = p - pairs.rating.values
    return {"rmse": float(np.sqrt((err ** 2).mean())), "mae": float(np.abs(err).mean())}, p


def reveal(H, k, seed=0):
    """Keep only k randomly chosen ratings of every row of H (k = 0 gives a reader we know nothing about)."""
    H = H.tocoo(); key = np.random.default_rng(seed).random(H.nnz)
    o = np.lexsort((key, H.row)); row, col, dat = H.row[o], H.col[o], H.data[o]
    if len(row) == 0: return H.tocsr()
    start = np.r_[0, np.flatnonzero(np.diff(row)) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(row)]))
    keep = (np.arange(len(row)) - first) < k
    return sp.csr_matrix((dat[keep], (row[keep], col[keep])), shape=H.shape)


# ---------- the popularity trap: would the reader have found it anyway? ----------
TOP_POP = 200       # a book among the 200 most popular on Goodreads is easy to find


def easy_setup(H, A, author_id, gr, like=LIKE):
    """Returns what is needed to call a book 'easy to find' for each reader: P[u, author] > 0 means the reader already liked a book by that author,
    pop[i] is True for the TOP_POP most popular books."""
    P = ((H >= like).astype(np.float32) @ A).tocsr()
    pop = np.zeros(len(gr), bool); pop[np.argsort(-gr)[:TOP_POP]] = True
    return P, pop, author_id


def easy_pairs(Rel, es):
    P, pop, aid = es; Rc = Rel.tocoo()
    known = np.asarray(P[Rc.row, aid[Rc.col]]).ravel() > 0
    return Rc.row, Rc.col, known | pop[Rc.col]


def trap_scores(top, Rel, es, k=10):
    """hard_hit: per reader, 1 if a held-out like that is NOT easy to find is in the top k. easy_share: share of all hits that were easy.
    easy_slots: share of the top-k slots that are easy for that reader (same author as a liked book, or a top-popular book)."""
    P, pop, aid = es; ru, ri, easy = easy_pairs(Rel, es); n = Rel.shape[0]
    hit = (top[ru, :k] == ri[:, None]).any(1)
    hard_hit = np.bincount(ru[hit & ~easy], minlength=n) > 0
    t = top[:, :k]; rows = np.repeat(np.arange(n), k)
    slot_easy = (np.asarray(P[rows, aid[t.ravel()]]).ravel() > 0) | pop[t.ravel()]
    return {"hard_hit": hard_hit.astype(float), "easy_share": float((hit & easy).sum() / max(hit.sum(), 1)), "easy_slots": float(slot_easy.mean()),
            "n_hits": int(hit.sum()), "easy_pairs_share": float(easy.mean())}
