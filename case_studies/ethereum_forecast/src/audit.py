"""The leak audit: rebuild the usual public notebook (scale all prices, cut windows, predict the next scaled close) with each shortcut switched on or off.
Windows hold the last T days of open, high, low, close, volume. The target is the next close. Scores: R-squared in scaled units (what public notebooks print)
and the dollar miss relative to 'tomorrow equals today' on the same rows."""
import numpy as np
import pandas as pd
from data import SEED, knob
from models import make_model
from lstm import TinyLSTM

COLS = ["open", "high", "low", "close", "volume"]
LEVEL_KW = {"ridge": dict(alpha=.01), "boosting": dict(leaves=15, n=300, lr=.1, min_child=5)}   # price levels need a nearly unshrunk model


def make_windows(A, T):
    pos = np.arange(T - 1, len(A) - 1)
    return pos, np.stack([A[p - T + 1:p + 1] for p in pos])


def split_rows(pos, kind, test_frac=.25, seed=SEED):
    n = len(pos); k = int(n * test_frac)
    if kind == "random":
        perm = np.random.default_rng(seed).permutation(n); return np.sort(perm[k:]), np.sort(perm[:k])
    return np.arange(n - k), np.arange(n - k, n)          # time order: last quarter is the test


def run_variant(A, split_kind, scaler_on, T=10, seed=0):
    """A: raw (n, 5) array. scaler_on: 'all' fits min and max on every row, 'train' fits on rows that appear in training windows only.
    Returns per model: (R2 scaled, mae usd, naive mae usd, naive R2 scaled) and diagnostics."""
    pos, Wraw = make_windows(A, T)
    tr, te = split_rows(pos, split_kind)
    if scaler_on == "all":
        lo, hi = A.min(0), A.max(0)
    else:
        used = np.unique(np.concatenate([np.arange(pos[i] - T + 1, pos[i] + 2) for i in tr]))      # rows seen in train windows or train targets
        lo, hi = A[used].min(0), A[used].max(0)
    S = (A - lo) / (hi - lo)
    _, W = make_windows(S, T); ys = S[pos + 1, 3]
    cur_s = S[pos, 3]; cur, tgt = A[pos, 3], A[pos + 1, 3]
    rng = hi[3] - lo[3]
    out = {}
    def record(name, pred_s):
        pu = pred_s * rng + lo[3]
        r2 = 1 - ((ys[te] - pred_s) ** 2).sum() / ((ys[te] - ys[te].mean()) ** 2).sum()
        r2n = 1 - ((ys[te] - cur_s[te]) ** 2).sum() / ((ys[te] - ys[te].mean()) ** 2).sum()
        out[name] = dict(r2=float(r2), mae=float(np.abs(pu - tgt[te]).mean()), naive_mae=float(np.abs(cur[te] - tgt[te]).mean()), naive_r2=float(r2n))
    for nm, kind in (("ridge", "ridge"), ("boosting", "lgbm")):
        m = make_model(kind, **LEVEL_KW[nm]).fit(W[tr].reshape(len(tr), -1), ys[tr]); record(nm, m.predict(W[te].reshape(len(te), -1)))
    # LSTM: hold back part of the training rows (random rows for a random split, the latest rows for a time split)
    nv = int(.15 * len(tr)); g = np.random.default_rng(seed)
    vi = g.choice(len(tr), nv, replace=False) if split_kind == "random" else np.arange(len(tr) - nv, len(tr))
    fi = np.setdiff1d(np.arange(len(tr)), vi)
    mu, sd = ys[tr].mean(), ys[tr].std()
    preds = []
    for s in range(knob(2, 1)):
        net = TinyLSTM(5, 8, seed + s)
        net.fit(W[tr][fi], (ys[tr][fi] - mu) / sd, W[tr][vi], (ys[tr][vi] - mu) / sd, epochs=knob(60, 3), lr=.01, seed=s)
        preds.append(net.predict(W[te]) * sd + mu)
    record("LSTM", np.mean(preds, axis=0))
    diag = dict(n_train=len(tr), n_test=len(te), share_test_targets_outside_train_range=float(((ys[te] > 1) | (ys[te] < 0)).mean()),
                te_pos=pos[te], tr_pos=pos[tr])
    return out, diag
