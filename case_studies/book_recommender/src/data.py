"""Loading, cleaning and the per-user split for Goodbooks-10k.

The file has no timestamps, so a time split is impossible. I use a per-user random holdout instead:
every user with enough ratings gives away a random 20% of their ratings as the sealed exam and another 20% as validation.
"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
SMOKE = os.environ.get("BOOK_SAMPLE") == "1"          # smoke runs keep about 1 user in 12
BOOT = 100 if SMOKE else 400                          # bootstrap repeats
EVAL_USERS = 800 if SMOKE else 6000                   # users asked for recommendations in each evaluation
MIN_EVAL = 5                                          # users with fewer ratings only feed the training data
LIKE = 4                                              # a rating of 4 or 5 counts as "liked"
COLD_BOOKS = 500                                      # books whose ratings are all hidden from training
SEED = 7
JUNK_TAGS = {"to-read", "currently-reading", "favorites", "favourites", "books-i-own", "owned", "owned-books", "kindle", "library",
             "default", "my-books", "to-buy", "wish-list", "audiobook", "audiobooks", "ebook", "e-book", "ebooks", "book-club", "i-own",
             "my-library", "to-read-fiction", "currently-reading-", "re-read", "reread", "read-in-2014", "read-in-2015", "read-in-2013",
             "read-in-2012", "read-2014", "read-2015", "read-2013", "2014-reads", "2015-reads", "2013-reads", "2012-reads", "adult", "abandoned", "dnf"}


def load_raw():
    r = pd.read_csv(RAW / "ratings.csv")
    b = pd.read_csv(RAW / "books.csv")
    return r, b


def load_tags():
    return pd.read_csv(RAW / "book_tags.csv"), pd.read_csv(RAW / "tags.csv")


def clean_ratings(r):
    """Drop repeated (user, book) pairs (keep the last row) and count what was dropped."""
    n0 = len(r)
    d = r.drop_duplicates(["user_id", "book_id"], keep="last").reset_index(drop=True)
    return d, {"rows_before": n0, "duplicate_pairs_dropped": n0 - len(d)}


def first_author(s):
    return str(s).split(",")[0].strip()


def load_clean():
    """Returns ratings (columns u, i, rating), books (index = item number), and a few counts. Item i = books.id - 1."""
    r, b = load_raw()
    r, info = clean_ratings(r)
    if SMOKE:
        keep = r.user_id[(r.user_id * 2654435761 % 2**32) % 12 == 0].unique()
        r = r[r.user_id.isin(keep)]
    users = np.sort(r.user_id.unique())
    r = pd.DataFrame({"u": np.searchsorted(users, r.user_id.values).astype(np.int32), "i": (r.book_id.values - 1).astype(np.int32),
                      "rating": r.rating.values.astype(np.int8), "user_id": r.user_id.values})
    b = b.assign(item=b.id - 1).sort_values("item").reset_index(drop=True)
    b["author1"] = b.authors.map(first_author)
    info["users"] = int(len(users)); info["ratings"] = int(len(r))
    return r, b, info


def split(r, n_items=10000, seed=SEED):
    """Adds a column `part` with train / val / exam / cold_val / cold_exam / light.

    * COLD_BOOKS random books are hidden: all their ratings go to cold_val or cold_exam (random halves). No model trains on them.
    * Users with fewer than MIN_EVAL remaining ratings are 'light': always in train, never asked for recommendations.
    * Every other user gives ceil(20%) of their remaining ratings to exam, then ceil(20%) of what is left to val.
    """
    rng = np.random.default_rng(seed)
    cold = np.sort(rng.choice(n_items, COLD_BOOKS, replace=False))
    r = r.copy(); r["part"] = "train"
    iscold = r.i.isin(cold).values
    r.loc[iscold, "part"] = np.where(rng.random(iscold.sum()) < .5, "cold_val", "cold_exam")
    warm = r[~iscold]
    n = warm.groupby("u").size()
    light = n.index[n < MIN_EVAL]
    r.loc[r.index.isin(warm.index[warm.u.isin(light)]), "part"] = "light"
    rest = r[r.part == "train"]
    order = rest.assign(k=rng.random(len(rest))).sort_values(["u", "k"])
    pos = order.groupby("u").cumcount().values
    cnt = order.groupby("u").u.transform("size").values
    n_exam = np.ceil(.2 * cnt).astype(int); n_val = np.ceil(.2 * (cnt - n_exam)).astype(int)
    part = np.where(pos < n_exam, "exam", np.where(pos < n_exam + n_val, "val", "train"))
    r.loc[order.index, "part"] = part
    return r, cold


def csr(frame, n_users, n_items, values="one", like_only=False):
    f = frame[frame.rating >= LIKE] if like_only else frame
    v = np.ones(len(f), np.float32) if values == "one" else f.rating.values.astype(np.float32)
    return sp.csr_matrix((v, (f.u.values, f.i.values)), shape=(n_users, n_items))


def pick_eval_users(r, part, n=EVAL_USERS, seed=0):
    """Users with at least one held-out rating of `part` that is a like. Random sample of at most n."""
    f = r[(r.part == part) & (r.rating >= LIKE)]
    u = np.sort(f.u.unique())
    if len(u) > n:
        u = np.sort(np.random.default_rng(seed).choice(u, n, replace=False))
    return u


def tag_matrix(books, top=30):
    """TF-IDF-like item by tag matrix from the 30 biggest non-junk tags per book (the shelf tags 'to-read', 'owned', ... say nothing about the content)."""
    bt, t = load_tags()
    bt = bt.merge(t, on="tag_id")
    bt = bt[~bt.tag_name.isin(JUNK_TAGS)]
    gid = dict(zip(books.book_id, books.item))
    bt["item"] = bt.goodreads_book_id.map(gid)
    bt = bt.dropna(subset=["item"]).sort_values(["item", "count"], ascending=[True, False]).groupby("item").head(top)
    vocab = bt.groupby("tag_name")["count"].sum().sort_values(ascending=False)
    vocab = vocab[vocab.index.isin(bt.groupby("tag_name").item.nunique().loc[lambda s: s >= 5].index)].index
    ix = {t_: k for k, t_ in enumerate(vocab)}
    bt = bt[bt.tag_name.isin(ix)]
    M = sp.csr_matrix((np.log1p(bt["count"].values), (bt.item.values.astype(int), bt.tag_name.map(ix).values)), shape=(len(books), len(vocab)))
    df = np.asarray((M > 0).sum(0)).ravel(); idf = np.log((M.shape[0] + 1) / (df + 1)) + 1
    M = M.multiply(idf).tocsr()
    nrm = np.sqrt(np.asarray(M.multiply(M).sum(1)).ravel()); nrm[nrm == 0] = 1
    return sp.diags(1 / nrm) @ M, list(vocab)
