"""Recommenders written by hand on sparse matrices. Every model has fit(ctx) and score(H) -> dense (users x items).
H is a sparse (users x items) matrix of the ratings a user has already given (0 = not rated). Models never see anything else about the user."""
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import svds
from data import LIKE


@dataclass
class Ctx:
    R: sp.csr_matrix          # train ratings (users x items), 1..5
    books: object             # books table, one row per item
    T: sp.csr_matrix          # item by tag matrix (rows have unit length)
    cold: np.ndarray          # item numbers hidden from training

    def __post_init__(self):
        self.n_users, self.n_items = self.R.shape
        self.B = (self.R > 0).astype(np.float32).tocsr()
        self.L = (self.R >= LIKE).astype(np.float32).tocsr()
        self.cnt = np.asarray(self.B.sum(0)).ravel()
        self.sum = np.asarray(self.R.sum(0)).ravel()
        self.mu = self.sum.sum() / max(self.cnt.sum(), 1)
        self.gr = np.log1p(self.books.ratings_count.values.astype(float))          # Goodreads' own rating counts (all ratings ever), see notebook 1 for the caveat
        self.author_id = self.books.author1.astype("category").cat.codes.values
        self.A = sp.csr_matrix((np.ones(self.n_items, np.float32), (np.arange(self.n_items), self.author_id)))


def zrow(S):
    return (S - S.mean(1, keepdims=True)) / (S.std(1, keepdims=True) + 1e-9)


class Random:
    name = "Random"
    def __init__(self, seed=0): self.seed = seed
    def fit(self, c): self.n = c.n_items; return self
    def score(self, H): return np.random.default_rng(self.seed).random((H.shape[0], self.n), dtype=np.float32)


class PopFile:
    name = "Most rated in this file"
    def fit(self, c): self.s = c.cnt.astype(np.float32); return self
    def score(self, H): return np.tile(self.s, (H.shape[0], 1))


class PopGR:
    name = "Most popular on Goodreads"
    def fit(self, c): self.s = c.gr.astype(np.float32); return self
    def score(self, H): return np.tile(self.s, (H.shape[0], 1))


class TopRated:
    """Average rating shrunk towards the overall mean: with m=20, a book needs about 20 ratings before its own mean counts as much as the prior."""
    name = "Highest average rating"
    def __init__(self, m=20): self.m = m
    def fit(self, c): self.s = ((c.sum + self.m * c.mu) / (c.cnt + self.m)).astype(np.float32); return self
    def score(self, H): return np.tile(self.s, (H.shape[0], 1))


def _topk_rows(S, k):
    """Keep the k biggest entries of every row of a dense block, as a sparse matrix."""
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    rows = np.repeat(np.arange(S.shape[0]), k)
    v = S[np.arange(S.shape[0])[:, None], idx].ravel()
    return rows, idx.ravel(), v


def item_sim(X, k=50, shrink=10.0, blk=1000):
    """Cosine similarity between item columns of X, damped by co-rating count (pairs seen by few people are pulled to 0), top k neighbours per item."""
    X = X.tocsr().astype(np.float32); Xb = (X != 0).astype(np.float32).tocsr()
    nrm = np.sqrt(np.asarray(X.multiply(X).sum(0)).ravel()) + 1e-9
    XT, XbT = X.T.tocsr(), Xb.T.tocsr()
    R_, C_, V_ = [], [], []
    for a in range(0, X.shape[1], blk):
        b = min(a + blk, X.shape[1])
        dot = (XT[a:b] @ X).toarray(); co = (XbT[a:b] @ Xb).toarray()
        S = dot / (nrm[a:b, None] * nrm[None, :]) * (co / (co + shrink))
        S[np.arange(b - a), np.arange(a, b)] = 0
        S[S < 0] = 0
        r, c, v = _topk_rows(S, k); R_.append(r + a); C_.append(c); V_.append(v)
    return sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=(X.shape[1], X.shape[1]))


class ItemKNN:
    """Score of book j for a user = sum over the user's books i of sim(i, j). Neighbours come from users who rated both."""
    def __init__(self, k=50, shrink=10.0, kind="binary", hist="rated"):
        self.k, self.shrink, self.kind, self.hist = k, shrink, kind, hist
        self.name = f"Item-item cosine ({kind})"
    def fit(self, c):
        if self.kind == "binary":
            X = c.B
        else:   # centered: subtract each user's own mean rating, so a 4 from a harsh rater counts more than a 4 from a generous one
            um = np.asarray(c.R.sum(1)).ravel() / np.maximum(np.asarray(c.B.sum(1)).ravel(), 1)
            X = c.R - sp.diags(um) @ c.B
        self.S = item_sim(X, self.k, self.shrink); return self
    def score(self, H):
        Hh = (H >= LIKE).astype(np.float32) if self.hist == "liked" else (H > 0).astype(np.float32)
        return np.asarray((Hh @ self.S).todense()) if sp.issparse(Hh @ self.S) else Hh @ self.S


class SVD:
    """Truncated SVD of the user by book table. A user's score for a book is their history projected onto the k strongest taste directions and back."""
    def __init__(self, k=32, hist="rated"): self.k, self.hist = k, hist; self.name = f"SVD ({k} factors)"
    def fit(self, c):
        X = c.B.astype(np.float64)
        u, s, vt = svds(X, k=self.k, v0=np.ones(min(X.shape)))
        self.V = vt.T.astype(np.float32); self.s = s; return self
    def score(self, H):
        Hh = (H > 0).astype(np.float32) if self.hist == "rated" else (H >= LIKE).astype(np.float32)
        return (Hh @ self.V) @ self.V.T


class SameAuthor:
    """Rule: a book scores higher the more books by the same first author the user liked. A tiny Goodreads-popularity term breaks the ties."""
    name = "Same author as liked books"
    def fit(self, c): self.A, self.gr = c.A, c.gr.astype(np.float32); return self
    def score(self, H):
        L = (H >= LIKE).astype(np.float32)
        return np.asarray(((L @ self.A) @ self.A.T).todense()) + 1e-3 * self.gr[None, :]


class Content:
    """Tag similarity: the user profile is the sum of the tag vectors of the books they liked; books are ranked by cosine to it. Works for books nobody has rated."""
    name = "Content (tags)"
    def fit(self, c): self.T = c.T; return self
    def score(self, H):
        L = (H >= LIKE).astype(np.float32)
        P = L @ self.T
        n = np.sqrt(np.asarray(P.multiply(P).sum(1)).ravel()) + 1e-9
        return np.asarray((P @ self.T.T).todense()) / n[:, None]


class Hybrid:
    """Weighted sum of row-standardised scores of other fitted models."""
    def __init__(self, parts, weights, name="Hybrid"):
        self.parts, self.w, self.name = parts, weights, name
    def fit(self, c): return self
    def score(self, H):
        out = 0
        for m, w in zip(self.parts, self.w):
            if w: out = out + w * zrow(np.asarray(m.score(H), dtype=np.float32))
        return out


class PopPenalty:
    """Take any model and subtract lam * (log popularity in z-scores) from its row-standardised score: a dial between accuracy and variety."""
    def __init__(self, base, lam, gr): self.base, self.lam, self.gr = base, lam, (gr - gr.mean()) / gr.std(); self.name = f"{base.name} - {lam:g} x popularity"
    def fit(self, c): return self
    def score(self, H): return zrow(np.asarray(self.base.score(H), dtype=np.float32)) - self.lam * self.gr[None, :].astype(np.float32)


# ---------- rating prediction ----------
class BiasModel:
    """pred = overall mean + user offset + book offset, offsets fitted by alternating averages with shrinkage lam."""
    name = "Mean + user + book offsets"
    def __init__(self, lam_u=5.0, lam_i=10.0, it=8): self.lu, self.li, self.it = lam_u, lam_i, it
    def fit(self, c):
        R = c.R.tocoo(); self.mu = R.data.mean(); bu = np.zeros(c.n_users); bi = np.zeros(c.n_items)
        for _ in range(self.it):
            res = R.data - self.mu - bi[R.col]; bu = np.bincount(R.row, res, c.n_users) / (np.bincount(R.row, minlength=c.n_users) + self.lu)
            res = R.data - self.mu - bu[R.row]; bi = np.bincount(R.col, res, c.n_items) / (np.bincount(R.col, minlength=c.n_items) + self.li)
        self.bu, self.bi = bu, bi; return self
    def predict(self, u, i, H=None):
        bu = self.bu[u] if u.max() < len(self.bu) else 0
        return np.clip(self.mu + bu + self.bi[i], 1, 5)


class ItemMean:
    name = "Book average rating"
    def __init__(self, m=5): self.m = m
    def fit(self, c): self.mu = c.mu; self.s = (c.sum + self.m * c.mu) / (c.cnt + self.m); return self
    def predict(self, u, i, H=None): return self.s[i]


class Fixed:
    """Wraps a precomputed score matrix so that weight searches do not recompute components. run() reads it chunk by chunk, in order."""
    def __init__(self, S, name="cached"): self.S, self.name, self.p = S, name, 0
    def fit(self, c): return self
    def score(self, H):
        n = H.shape[0]; out = self.S[self.p:self.p + n]; self.p = (self.p + n) % len(self.S); return out


class KnnRating:
    """Rating prediction: the bias model plus a weighted average of the user's own residuals on neighbouring books.
    residual = star rating minus what the bias model predicted for that (reader, book)."""
    name = "Offsets + neighbours' residuals"
    def __init__(self, bias, S, lam=2.0): self.bias, self.S, self.lam = bias, S, lam
    def fit(self, c):
        Rc = c.R.tocoo()
        res = Rc.data - (self.bias.mu + self.bias.bu[Rc.row] + self.bias.bi[Rc.col])
        self.E = sp.csr_matrix((res.astype(np.float32), (Rc.row, Rc.col)), shape=c.R.shape)
        self.I = (self.E != 0).astype(np.float32).tocsr(); self.absS = abs(self.S)
        return self
    def predict(self, u, i):
        out = self.bias.predict(u, i).astype(float)
        uu = np.unique(u)
        for a in range(0, len(uu), 400):
            chunk = uu[a:a + 400]; pos = {x: k for k, x in enumerate(chunk)}
            m = np.isin(u, chunk); rows = np.array([pos[x] for x in u[m]])
            N = np.asarray((self.E[chunk] @ self.S).todense()); D = np.asarray((self.I[chunk] @ self.absS).todense())
            out[m] += N[rows, i[m]] / (D[rows, i[m]] + self.lam)
        return np.clip(out, 1, 5)


def trim(S, k):
    """Keep only the k biggest entries of every row of a sparse similarity table."""
    S = S.tocsr(); R_, C_, V_ = [], [], []
    for a in range(S.shape[0]):
        lo, hi = S.indptr[a], S.indptr[a + 1]; d = S.data[lo:hi]; c = S.indices[lo:hi]
        if len(d) > k: o = np.argpartition(-d, k)[:k]; d, c = d[o], c[o]
        R_.append(np.full(len(d), a)); C_.append(c); V_.append(d)
    return sp.csr_matrix((np.concatenate(V_), (np.concatenate(R_), np.concatenate(C_))), shape=S.shape)


class Lazy:
    """Scores readers from a different history matrix than the one used for masking (used to shuffle or thin out histories).
    run() reads chunks in order, so a running position says which rows of the replacement history belong to the chunk."""
    def __init__(self, base, Hfull, name="lazy"): self.base, self.Hfull, self.name, self.p = base, Hfull.tocsr(), name, 0
    def fit(self, c): return self
    def score(self, H):
        n = H.shape[0]; out = self.base.score(self.Hfull[self.p:self.p + n]); self.p = (self.p + n) % self.Hfull.shape[0]; return out


class EasyPenalty:
    """Re-ranker: row-standardised base score, minus lam_pop x popularity (z-score of log Goodreads count),
    minus lam_auth if the book is by an author the reader already liked. Both penalties push towards books the reader would not find on their own."""
    def __init__(self, base, lam_pop, lam_auth, gr, A):
        self.base, self.lp, self.la, self.A = base, lam_pop, lam_auth, A
        self.gr = ((gr - gr.mean()) / gr.std()).astype(np.float32); self.name = f"{base.name} (pop {lam_pop:g}, author {lam_auth:g})"
    def fit(self, c): return self
    def score(self, H):
        S = zrow(np.asarray(self.base.score(H), dtype=np.float32)) - self.lp * self.gr[None, :]
        if self.la:
            known = ((H >= LIKE).astype(np.float32) @ self.A) @ self.A.T
            S = S - self.la * (np.asarray(known.todense()) > 0)
        return S
