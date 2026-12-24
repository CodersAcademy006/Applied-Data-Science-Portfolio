"""Recommenders written by hand on scipy sparse matrices. No recommender library.

Every model answers one question: given what a visitor looked at recently (a row of the history matrix H, items weighted by
action and recency), which items should come next? Models are fitted on events before a cutoff time only.
"""
import copy
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from data import WEIGHTS

N_LAST, DECAY = 20, 0.9           # history = the visitor's last 20 distinct items, each older item counts 0.9x the next newer one


class Vocab:
    """The catalogue a model can recommend from: every item seen in the training events."""
    def __init__(self, items):
        self.items = np.sort(np.unique(items))
        self._ix = pd.Index(self.items)

    def __len__(self):
        return len(self.items)

    def index(self, item_ids):
        return self._ix.get_indexer(np.asarray(item_ids))     # -1 for an item the training data never saw


def pair_table(ev, vocab, weights=WEIGHTS, max_items=None, key="user"):
    """One row per (key, item): strongest action weight, last time, and rank (0 = most recent). Items outside the vocab are dropped."""
    j = vocab.index(ev.item.values)
    m = j >= 0
    t = pd.DataFrame({"k": ev[key].values[m], "j": j[m], "w": np.asarray(weights)[ev.ev.values[m]], "ts": ev.ts.values[m]})
    t = t.groupby(["k", "j"], sort=False).agg(w=("w", "max"), ts=("ts", "max")).reset_index()
    t = t.sort_values(["k", "ts"], ascending=[True, False], kind="stable")
    t["rank"] = t.groupby("k").cumcount()
    return t[t["rank"] < max_items] if max_items else t


def to_csr(t, keys, n_items, decay=1.0):
    """Pair table -> sparse matrix with one row per entry of `keys` (rows for keys with no events stay empty)."""
    row = pd.Index(keys).get_indexer(t.k.values)
    m = row >= 0
    val = t.w.values[m] * decay ** t["rank"].values[m]
    return sp.csr_matrix((val, (row[m], t.j.values[m])), shape=(len(keys), n_items), dtype=np.float32)


def histories(ev, keys, vocab, key="user", n_last=N_LAST, decay=DECAY, weights=WEIGHTS):
    """(H, Seen): H = recency-weighted last items, Seen = every item the key touched (0/1), both with one row per key."""
    ev = ev[ev[key].isin(keys)]
    H = to_csr(pair_table(ev, vocab, weights, n_last, key), keys, len(vocab), decay)
    S = to_csr(pair_table(ev, vocab, np.ones(3), None, key), keys, len(vocab))
    return H, S


class Ctx:
    """Everything the models share for one cutoff: the training events, the catalogue and how popular each item was."""
    def __init__(self, train_ev, cutoff, weights=WEIGHTS):
        self.ev, self.cutoff, self.weights = train_ev, cutoff, np.asarray(weights)
        self.vocab = Vocab(train_ev.item.values)
        self.n_items = len(self.vocab)
        j = self.vocab.index(train_ev.item.values)
        self.pop = np.bincount(j, weights=self.weights[train_ev.ev.values], minlength=self.n_items)
        self.order = np.argsort(-self.pop, kind="stable")                 # item indices, most popular first
        rank = np.empty(self.n_items); rank[self.order] = np.arange(self.n_items)
        self.pop_pct = 1 - rank / max(self.n_items - 1, 1)                # 1.0 = the most popular item, 0.0 = the least

    def user_item(self, weights=None, max_items=50, min_items=2):
        """Training matrix: one row per visitor with at least min_items distinct items, strongest action weight per item."""
        t = pair_table(self.ev, self.vocab, self.weights if weights is None else weights, max_items)
        n = t.groupby("k").size()
        t = t[t.k.isin(n[n >= min_items].index)]
        keys = np.sort(t.k.unique())
        return to_csr(t, keys, self.n_items), keys


def prune_topn(M, n):
    """Keep only the n largest entries in each row (a neighbour list per item)."""
    M = sp.csr_matrix(M, copy=True)          # a copy: the caller keeps its raw counts (zeroing entries in place once corrupted them)
    big = np.where(np.diff(M.indptr) > n)[0]
    for r in big:
        a, b = M.indptr[r], M.indptr[r + 1]
        M.data[a + np.argpartition(M.data[a:b], -n)[:-n]] = 0
    M.eliminate_zeros()
    return M


def keep_last(H, n):
    """Zero all but the n heaviest (= most recent) entries of every row."""
    H = sp.csr_matrix(H, copy=True)
    for r in range(H.shape[0]):
        a, b = H.indptr[r], H.indptr[r + 1]
        if b - a > n:
            H.data[a + np.argpartition(H.data[a:b], -n)[:-n]] = 0
    H.eliminate_zeros()
    return H


class Rec:
    """Base class: subclasses give scores(H); recommend() turns them into top-k lists and fills gaps with popular items."""
    name = "rec"

    def fit(self, ctx):
        self.ctx = ctx
        return self

    def scores(self, H):
        raise NotImplementedError

    def recommend(self, H, k=20, seen=None, batch=200):
        """(n, k) item indices. `seen` (0/1 matrix) items are never recommended. A visitor with an empty history gets the popular list."""
        n, out, fb = H.shape[0], np.empty((H.shape[0], k), np.int32), self.ctx.order
        for s in range(0, n, batch):
            Hb = sp.csr_matrix(H[s:s + batch])
            Sc = self.scores(Hb) if Hb.nnz else None
            for i in range(Hb.shape[0]):
                r = s + i
                ban = set(seen.indices[seen.indptr[r]:seen.indptr[r + 1]]) if seen is not None else set()
                a, b = Hb.indptr[i], Hb.indptr[i + 1]
                got = []
                if b > a:
                    got = self._top(Sc, i, k, ban)
                if len(got) < k:                                    # fill with popular items
                    have = set(got) | ban
                    for it in fb[: k + len(have) + 5]:
                        if it not in have:
                            got.append(int(it)); have.add(it)
                            if len(got) == k:
                                break
                out[r] = got[:k]
        return out

    @staticmethod
    def _top(Sc, i, k, ban):
        if sp.issparse(Sc):
            a, b = Sc.indptr[i], Sc.indptr[i + 1]
            idx, val = Sc.indices[a:b], Sc.data[a:b]
            if ban:
                m = ~np.isin(idx, list(ban)); idx, val = idx[m], val[m]
            m = val > 0
            idx, val = idx[m], val[m]
        else:
            row = Sc[i].copy()
            if ban:
                row[list(ban)] = -np.inf
            kk = min(k, len(row))
            idx = np.argpartition(row, -kk)[-kk:]
            val = row[idx]
            m = np.isfinite(val)
            idx, val = idx[m], val[m]
        if len(idx) > k:
            top = np.argpartition(val, -k)[-k:]; idx, val = idx[top], val[top]
        return [int(x) for x in idx[np.argsort(-val, kind="stable")]]


class Popular(Rec):
    """Everyone gets the items with the most (weighted) events in the last `days` days before the cutoff; days=None means all time."""
    def __init__(self, days=None):
        self.days = days
        self.name = "Most popular" if days is None else f"Popular last {days} day{'s' if days != 1 else ''}"

    def fit(self, ctx):
        super().fit(ctx)
        if self.days is None:
            self.order = ctx.order
        else:
            ev = ctx.ev[ctx.ev.ts >= ctx.cutoff - pd.Timedelta(days=self.days)]
            j = ctx.vocab.index(ev.item.values)
            self.pop = np.bincount(j, weights=ctx.weights[ev.ev.values], minlength=ctx.n_items)
            self.order = np.argsort(-self.pop, kind="stable")
            self.order = self.order[self.pop[self.order] > 0]
        return self

    def recommend(self, H, k=20, seen=None, batch=200):
        n, out = H.shape[0], np.empty((H.shape[0], k), np.int32)
        for r in range(n):
            ban = set(seen.indices[seen.indptr[r]:seen.indptr[r + 1]]) if seen is not None else set()
            top = [int(x) for x in self.order[: k + len(ban)] if x not in ban][:k]
            if len(top) < k:
                top += [int(x) for x in self.ctx.order[: 3 * k + len(ban)] if x not in ban and x not in top][: k - len(top)]
            out[r] = top
        return out


class RandomItems(Rec):
    name = "Random items"

    def __init__(self, seed=0):
        self.rng = np.random.default_rng(seed)

    def recommend(self, H, k=20, seen=None, batch=200):
        return self.rng.integers(0, self.ctx.n_items, size=(H.shape[0], k)).astype(np.int32)


class OwnHistory(Rec):
    """Reminder: recommend what the visitor looked at most recently. Only meaningful when seen items are allowed."""
    name = "Own recent items"

    def scores(self, H):
        return H


class LinearItemRec(Rec):
    """score(item j) = sum over history items h of weight(h) * M[h, j]. M is an item-to-item matrix."""
    M = None

    def scores(self, H):
        return (H @ self.M).tocsr()

    def history_for(self, H):
        return H


class CoVisit(LinearItemRec):
    """People who viewed this also viewed: how many sessions contain both items. alpha > 0 divides by item popularity ** alpha."""
    def __init__(self, alpha=0.0, topn=100, max_session_items=30):
        self.alpha, self.topn, self.msi = alpha, topn, max_session_items
        self.name = "Co-visit (also viewed)" + (f" a={alpha}" if alpha else "")

    def fit(self, ctx):
        super().fit(ctx)
        t = pair_table(ctx.ev, ctx.vocab, np.ones(3), self.msi, key="sess")
        n = t.groupby("k").size()
        t = t[t.k.isin(n[n >= 2].index)]
        keys = np.sort(t.k.unique())
        B = to_csr(t, keys, ctx.n_items)
        self.B_nsess = np.asarray(B.sum(0)).ravel()                     # sessions containing each item
        C = (B.T @ B).tocsr(); C.setdiag(0); C.eliminate_zeros()
        self.C = C                                                      # raw counts, kept for explanations
        self.M = self._make_M()
        return self

    def _make_M(self):
        D = self.C.multiply(1.0 / np.maximum(self.B_nsess, 1) ** self.alpha) if self.alpha else self.C
        return prune_topn(sp.csr_matrix(D, dtype=np.float32), self.topn)

    def with_alpha(self, alpha):
        """Same counts, different popularity dampening (no refit needed)."""
        m = copy.copy(self); m.alpha = alpha
        m.name = "Co-visit (also viewed)" + (f" a={alpha}" if alpha else "")
        m.M = m._make_M()
        return m


class ItemCosine(LinearItemRec):
    """Item-item cosine similarity on the visitor x item matrix. `shrink` pulls similarity down for pairs with little support."""
    def __init__(self, shrink=10.0, topn=50, weights=None):
        self.shrink, self.topn, self.w = shrink, topn, weights
        self.name = "Item-item cosine" + ("" if weights is None else " (" + "/".join(f"{x:g}" for x in weights) + ")")

    def fit(self, ctx):
        super().fit(ctx)
        X, _ = ctx.user_item(self.w)
        norm = np.sqrt(np.asarray(X.multiply(X).sum(0)).ravel())
        D = (X.T @ X).tocoo()
        m = D.row != D.col
        self.r, self.c, self.d0, self.norm, self.shape = D.row[m], D.col[m], D.data[m], norm, D.shape
        self.dot = sp.csr_matrix((self.d0, (self.r, self.c)), shape=D.shape)   # raw dot products, kept for explanations
        self.M = self._make_M()
        return self

    def _make_M(self):
        val = self.d0 / (self.norm[self.r] * self.norm[self.c] + self.shrink)
        return prune_topn(sp.csr_matrix((val.astype(np.float32), (self.r, self.c)), shape=self.shape), self.topn)

    def with_shrink(self, shrink):
        """Same dot products, different shrinkage (no refit needed)."""
        m = copy.copy(self); m.shrink = shrink
        m.M = m._make_M()
        return m


class SVDRec(Rec):
    """Matrix factorisation by truncated SVD of the visitor x item matrix (a quick stand-in for alternating least squares).
    A visitor is folded in: score = (H V^T) V, V = item factors."""
    def __init__(self, factors=32, weights=None, seed=42):
        self.k, self.w, self.seed = factors, weights, seed
        self.name = f"SVD factors ({factors})" + ("" if weights is None else " (" + "/".join(f"{x:g}" for x in weights) + ")")

    def fit(self, ctx):
        super().fit(ctx)
        X, _ = ctx.user_item(self.w)
        svd = TruncatedSVD(self.k, n_iter=4, random_state=self.seed).fit(X)
        self.V = svd.components_.astype(np.float32)
        self.explained = float(svd.explained_variance_ratio_.sum())
        return self

    def scores(self, H):
        return (H @ self.V.T) @ self.V


class NextItem(LinearItemRec):
    """Session-based: count how often item b follows item a inside a session; score by the last item(s) the visitor looked at."""
    def __init__(self, last_n=1, topn=100):
        self.last_n, self.topn = last_n, topn
        self.name = "Next item (session)" + ("" if last_n == 1 else f" last {last_n}")

    def fit(self, ctx):
        super().fit(ctx)
        ev = ctx.ev
        j = ctx.vocab.index(ev.item.values)
        d = pd.DataFrame({"s": ev.sess.values, "j": j, "ts": ev.ts.values})
        d = d[d.j >= 0].sort_values(["s", "ts"], kind="stable")
        d = d[~((d.s == d.s.shift()) & (d.j == d.j.shift()))]           # collapse a repeated view of the same item
        nxt_ok = (d.s.values[:-1] == d.s.values[1:])
        a, b = d.j.values[:-1][nxt_ok], d.j.values[1:][nxt_ok]
        T = sp.csr_matrix((np.ones(len(a), np.float32), (a, b)), shape=(ctx.n_items, ctx.n_items))
        T.setdiag(0); T.eliminate_zeros()
        self.T = T                                                       # raw transition counts, kept for explanations
        self.M = prune_topn(T, self.topn)
        return self

    def scores(self, H):
        return (keep_last(H, self.last_n) @ self.M).tocsr()


def contributions(model, h_row, j):
    """For a linear model: how much each history item adds to the score of item j. Returns {history item index: contribution}."""
    h = sp.csr_matrix(h_row)
    idx, w = h.indices, h.data
    col = model.M[:, j].toarray().ravel()
    return {int(i): float(x * col[i]) for i, x in zip(idx, w) if col[i] != 0}
