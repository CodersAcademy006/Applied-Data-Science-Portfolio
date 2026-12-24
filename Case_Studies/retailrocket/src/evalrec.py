"""Evaluation of recommenders: who is asked, what counts as a hit, per-visitor metrics and bootstrap ranges."""
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import scipy.sparse as sp
from data import EVAL_USERS, BOOT
from recs import histories, to_csr, N_LAST, DECAY

KS = (5, 10, 20)
KIND = {"view": 0, "cart": 1, "buy": 2}


@dataclass
class EvalSet:
    keys: np.ndarray            # visitor ids (or session ids)
    H: sp.csr_matrix            # history rows
    Seen: sp.csr_matrix         # everything the key touched before the window
    R: sp.csr_matrix            # relevant items (0/1)
    warm: np.ndarray            # has any in-catalogue history
    stats: dict = field(default_factory=dict)


def relevance(window_ev, kind, vocab, key="user"):
    """Distinct (key, item) pairs in the window for one kind of action, restricted to the catalogue. Also counts what the catalogue misses."""
    w = window_ev[window_ev.ev == KIND[kind]] if kind in KIND else window_ev
    pairs = w[[key, "item"]].drop_duplicates()
    j = vocab.index(pairs.item.values)
    st = {"pairs_total": len(pairs), "pairs_in_catalogue": int((j >= 0).sum()), "users_total": int(pairs[key].nunique()),
          "items_new_to_catalogue": int(pairs.item[j < 0].nunique())}
    return pairs[j >= 0].assign(j=j[j >= 0]), st


def build_eval(ctx, window_ev, kind, exclude_seen=True, max_users=EVAL_USERS, seed=0, key="user", hist_ev=None, n_last=N_LAST, decay=DECAY):
    """Everyone who did `kind` in the window gets asked for recommendations, using only events before the cutoff.
    hist_ev defaults to the training events of ctx. key='sess' builds the within-session version."""
    pairs, st = relevance(window_ev, kind, ctx.vocab, key)
    keys = np.sort(pairs[key].unique())
    st["users_with_relevant_item"] = len(keys)
    if len(keys) > max_users:
        keys = np.sort(np.random.default_rng(seed).choice(keys, max_users, replace=False))
        st["users_sampled_to"] = max_users
    H, Seen = histories(ctx.ev if hist_ev is None else hist_ev, keys, ctx.vocab, key=key, n_last=n_last, decay=decay)
    p = pairs[pairs[key].isin(keys)]
    R = to_csr(p.assign(k=p[key], w=1.0, rank=0), keys, ctx.n_items)
    R.data[:] = 1
    if exclude_seen:
        R = R - R.multiply(Seen > 0)
        R.eliminate_zeros()
    ok = np.asarray(R.getnnz(1)) > 0
    st["users_dropped_all_relevant_already_seen"] = int((~ok).sum())
    keys, H, Seen, R = keys[ok], H[ok], Seen[ok], R[ok]
    warm = np.asarray(H.getnnz(1)) > 0
    st["users_scored"], st["warm"], st["cold"] = len(keys), int(warm.sum()), int((~warm).sum())
    return EvalSet(keys, H.tocsr(), Seen.tocsr(), R.tocsr(), warm, st)


def per_user(rec, R, ks=KS):
    """Per-visitor results: rank of the first hit, hit@k, recall@k, reciprocal rank. rec is (n, K) item indices."""
    n, K = rec.shape
    hit = np.asarray(R[np.repeat(np.arange(n), K), rec.ravel()]).reshape(n, K) > 0
    nrel = np.asarray(R.sum(1)).ravel()
    first = np.where(hit.any(1), hit.argmax(1) + 1, 0)
    out = {"nrel": nrel, "first": first, "rr": np.where(first > 0, 1.0 / np.maximum(first, 1), 0.0)}
    for k in ks:
        out[f"hit{k}"] = hit[:, :k].any(1).astype(float)
        out[f"recall{k}"] = hit[:, :k].sum(1) / np.maximum(nrel, 1)
    return out, hit


def beyond_accuracy(rec, ctx, ks=KS):
    """Coverage of the catalogue and how popular the recommended items are (1.0 = the single most popular item)."""
    out = {}
    for k in ks:
        r = rec[:, :k]
        out[f"coverage{k}"] = len(np.unique(r)) / ctx.n_items
        out[f"pop_pct{k}"] = float(ctx.pop_pct[r].mean())
        out[f"top1pct_share{k}"] = float((ctx.pop_pct[r] >= 0.99).mean())
    return out


def score_model(model, es, ctx, ks=KS, exclude_seen=True, K=None):
    """Recommend for every visitor in es and compute everything: per-visitor arrays, hits, coverage."""
    rec = model.recommend(es.H, K or max(ks), es.Seen if exclude_seen else None)
    pu, hit = per_user(rec, es.R, ks)
    pu["pop_pct10"] = ctx.pop_pct[rec[:, :10]].mean(1)
    return {"rec": rec, "pu": pu, "hit": hit, "beyond": beyond_accuracy(rec, ctx, ks)}


def boot_means(vecs, mask, B=BOOT, seed=0):
    """Bootstrap over visitors: resample visitors with replacement B times; returns {name: (mean, low, high)} (95% range).
    All vectors share the same draws, so differences between models are paired."""
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return {k: (np.nan, np.nan, np.nan) for k in vecs}
    draws = np.random.default_rng(seed).integers(0, len(idx), size=(B, len(idx)))
    out = {}
    for k, v in vecs.items():
        v = np.asarray(v, float)[idx]
        m = v[draws].mean(1)
        out[k] = (float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))
    return out


def table(results, mask, ks=KS, B=BOOT, seed=0):
    """Long table: model, metric, k, mean, low, high for hit rate, recall, MRR. results = {model name: score_model output}."""
    rows = []
    for name, r in results.items():
        pu = r["pu"]
        vecs = {("hit", k): pu[f"hit{k}"] for k in ks} | {("recall", k): pu[f"recall{k}"] for k in ks} | {("mrr", 20): pu["rr"]}
        got = boot_means({f"{a}|{k}": v for (a, k), v in vecs.items()}, mask, B, seed)
        for key, (m, lo, hi) in got.items():
            metric, k = key.split("|")
            rows.append({"model": name, "metric": metric, "k": int(k), "mean": m, "low": lo, "high": hi, "n": int(mask.sum())})
    return pd.DataFrame(rows)


def paired_gap(pu_a, pu_b, key, mask, B=BOOT, seed=0):
    """Mean of (a - b) on the same visitors with a bootstrap 95% range: is model a really better than model b?"""
    d = np.asarray(pu_a[key], float) - np.asarray(pu_b[key], float)
    return boot_means({"d": d}, mask, B, seed)["d"]


def pair_hits(R, rec, k):
    """For every relevant (visitor, item) pair: was the item in the visitor's top k? Returns (rows, item indices, hit)."""
    Rc = R.tocoo()
    n = rec.shape[0]
    top = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), rec[:, :k].ravel())), shape=R.shape)
    return Rc.row, Rc.col, np.asarray(top[Rc.row, Rc.col]).ravel() > 0
