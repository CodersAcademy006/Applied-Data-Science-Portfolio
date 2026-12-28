"""Models for hospital charges. Everything works on the hospital-by-DRG table of log charges.

Plain idea: a hospital's log charge for a DRG = what that DRG usually costs to bill (a DRG mean)
+ the hospital's own habit, a number that stretches or shrinks the DRG gap for that hospital.
"""
import numpy as np, pandas as pd
from scipy import sparse
from scipy.sparse.linalg import lsqr


def to_matrix(d, col, drgs, pids):
    """Hospital x DRG table (NaN where the hospital does not report that DRG)."""
    pi = pd.Series(np.arange(len(pids)), index=pids); di = pd.Series(np.arange(len(drgs)), index=drgs)
    M = np.full((len(pids), len(drgs)), np.nan)
    M[pi[d.pid].values, di[d.drg_code].values] = d[col].values
    return M


def drg_means(d, col):
    return d.groupby("drg_code")[col].mean()


def adj_r2_fixed_effects(y, factors, max_iter=400):
    """Adjusted R^2 of a model with one dummy per level of each factor (solved with sparse least squares).
    Pass geography factors from coarse to fine only if you pass the finest one alone, because a finer factor that nests
    the coarser one already contains its dummies. Degrees of freedom: levels summed over factors minus one shared intercept per extra factor."""
    y = np.asarray(y, float); n = len(y); blocks = []; k = 0
    for c in factors:
        c = pd.factorize(c)[0]; m = c.max() + 1
        blocks.append(sparse.csr_matrix((np.ones(n), (np.arange(n), c)), shape=(n, m))); k += m
    X = sparse.hstack(blocks).tocsr(); yc = y - y.mean()
    sol = lsqr(X, yc, atol=1e-9, btol=1e-9, iter_lim=max_iter)[0]
    r = yc - X @ sol; p = k - (len(factors) - 1)
    r2 = 1 - (r @ r) / (yc @ yc)
    return float(1 - (1 - r2) * (n - 1) / max(n - p, 1))


def als(R, rank, lam, iters=12, seed=0, V0=None):
    """Low-rank fit on a table with holes. R = U @ V.T on the cells that exist. Returns U (hospitals), V (DRGs).
    lam is a ridge penalty that keeps hospitals with few DRGs from getting wild habits."""
    rs = np.random.RandomState(seed); H, J = R.shape; M = ~np.isnan(R); R0 = np.where(M, R, 0.0)
    V = V0.copy() if V0 is not None else None
    if V is None:
        # start from the SVD of the table with holes filled by the hospital's own average
        hm = np.nanmean(np.where(M, R, np.nan), axis=1); hm = np.where(np.isnan(hm), 0, hm)
        F = np.where(M, R, hm[:, None]); _, _, vt = np.linalg.svd(F, full_matrices=False); V = vt[:rank].T.copy()
        if rank == 1: V = np.ones((J, 1))
    U = np.zeros((H, rank))
    for _ in range(iters):
        for i in range(H):
            o = M[i]
            if not o.any(): continue
            Vo = V[o]; U[i] = np.linalg.solve(Vo.T @ Vo + lam * np.eye(rank), Vo.T @ R0[i, o])
        for j in range(J):
            o = M[:, j]
            if not o.any(): continue
            Uo = U[o]; V[j] = np.linalg.solve(Uo.T @ Uo + 1e-3 * np.eye(rank), Uo.T @ R0[o, j])
    return U, V


def infer_u(V, r, obs, lam, u0):
    """Habit of a hospital we did not train on: ridge toward a prior guess u0, using only the cells we are allowed to see."""
    rank = V.shape[1]
    if len(obs) == 0: return u0.copy()
    Vo = V[obs]
    return np.linalg.solve(Vo.T @ Vo + lam * np.eye(rank), Vo.T @ (r[obs] - 0) + lam * u0)


def geo_prior(U_train, g_train, g_target, global_u, m, exclude_self=None):
    """Average habit of neighbouring training hospitals, shrunk toward the bigger area around it.
    g_* are tuples of area labels from big to small, for example (state, hrr). m is how many neighbours the shrinking is worth."""
    out = np.tile(global_u, (len(g_target), 1)); levels = len(g_train[0]) if len(g_train) else 0
    cur = np.tile(global_u, (len(g_target), 1))
    for lv in range(levels):
        keys_tr = pd.Series([g[:lv + 1] for g in g_train]); keys_tg = [g[:lv + 1] for g in g_target]
        grp = {}
        for idx, k in enumerate(keys_tr): grp.setdefault(k, []).append(idx)
        new = cur.copy()
        for i, k in enumerate(keys_tg):
            ids = grp.get(k, [])
            if exclude_self is not None: ids = [x for x in ids if x != exclude_self[i]]
            if ids:
                s = U_train[ids].sum(axis=0); new[i] = (s + m * cur[i]) / (len(ids) + m)
        cur = new
    return cur


def sse_table(y, p, pid):
    """Per-hospital sum of squared errors and row counts, so bootstrap over hospitals is cheap."""
    e = (np.asarray(y) - np.asarray(p)) ** 2
    t = pd.DataFrame({"pid": pid, "sse": e}).groupby("pid").sse.agg(["sum", "count"])
    return t


def boot_skill(sse_model, sse_base, n=500, seed=0):
    """Skill = 1 - model error / baseline error, with a 95% range from resampling whole hospitals."""
    rs = np.random.RandomState(seed); idx = sse_base.index.intersection(sse_model.index)
    a, b = sse_model.loc[idx, "sum"].values, sse_base.loc[idx, "sum"].values
    pt = 1 - a.sum() / b.sum(); H = len(idx); out = np.empty(n)
    for k in range(n):
        s = rs.randint(0, H, H); out[k] = 1 - a[s].sum() / b[s].sum()
    return pt, np.percentile(out, 2.5), np.percentile(out, 97.5)


def boot_rmse(sse, n=500, seed=0):
    rs = np.random.RandomState(seed); a, c = sse["sum"].values, sse["count"].values; H = len(a); out = np.empty(n)
    for k in range(n):
        s = rs.randint(0, H, H); out[k] = np.sqrt(a[s].sum() / c[s].sum())
    return np.sqrt(a.sum() / c.sum()), np.percentile(out, 2.5), np.percentile(out, 97.5)


def hospital_table(d):
    """One row per hospital with the facts that are visible without looking at its charges."""
    g = d.groupby("pid")
    h = pd.DataFrame({"state": g.state.first(), "hrr": g.hrr.first(), "zip3": g.zip3.first(), "name": g.name.first(), "city": g.city.first(),
                      "n_drgs": g.size(), "discharges": g.n.sum()})
    return h


def make_cells(Rh, seed=0, test_frac=0.3):
    """For every hospital, fix which DRG cells are hidden as the test set (30%) and the order in which the other cells may be shown.
    Fixing this once means every model and every k is scored on exactly the same hidden cells."""
    out = []
    for i in range(Rh.shape[0]):
        obs = np.where(~np.isnan(Rh[i]))[0]
        if len(obs) < 2: continue
        rs = np.random.RandomState(seed * 100003 + i); rs.shuffle(obs)
        nt = max(1, int(round(test_frac * len(obs)))); out.append((i, obs[:nt], obs[nt:]))
    return out


def reveal_eval(Rh, V, prior, lam, k, cells, test_cols=None, reveal_cols=None):
    """Show k of the allowed cells of each hospital, guess its hidden cells with the habit model.
    reveal_cols: only cells in these columns may be shown (used to test transfer between DRG families).
    test_cols: only hidden cells in these columns are scored."""
    H, J, T, P, K = [], [], [], [], []
    for i, test, pool in cells:
        if reveal_cols is not None: pool = pool[np.isin(pool, reveal_cols)]
        if test_cols is not None: test = test[np.isin(test, test_cols)]
        if len(test) == 0: continue
        u = infer_u(V, Rh[i], pool[:k], lam, prior[i])
        H.append(np.full(len(test), i)); J.append(test); T.append(Rh[i, test]); P.append(V[test] @ u); K.append(np.full(len(test), min(k, len(pool))))
    return pd.DataFrame({"h": np.concatenate(H), "j": np.concatenate(J), "truth": np.concatenate(T), "pred": np.concatenate(P), "k_shown": np.concatenate(K)})


def test_frame(Rh, cells):
    """The hidden cells as a table (no predictions), for baselines that need no revealed cells."""
    return pd.DataFrame({"h": np.concatenate([np.full(len(t), i) for i, t, _ in cells]), "j": np.concatenate([t for _, t, _ in cells]),
                         "truth": np.concatenate([Rh[i, t] for i, t, _ in cells])})


def score(df, pids):
    """Per-hospital squared errors for a reveal_eval result (errors are in log units, DRG mean already removed)."""
    e = (df.truth - df.pred) ** 2
    t = pd.DataFrame({"pid": pids[df.h.values], "sse": e.values}).groupby("pid").sse.agg(["sum", "count"])
    return t


def variance_components(d, target, seed=0):
    """Second method for the variance split: a mixed model. DRG and state are fixed effects (their variance is the variance of the fitted effects over rows),
    region inside state and hospital are random effects with a variance each, and what is left is the row-level noise."""
    import statsmodels.formula.api as smf
    x = d.assign(hs=d.state + "|" + d.hrr)
    m = smf.mixedlm(f"{target} ~ C(drg_code) + C(state)", x, groups=x.state, vc_formula={"hrr": "0+C(hs)", "h": "0+C(pid)"}).fit(reml=True, method="lbfgs", maxiter=200)
    X, names, fe = m.model.exog, m.model.exog_names, m.fe_params.values
    part = lambda p: float((X[:, [i for i, n in enumerate(names) if n.startswith(p)]] @ fe[[i for i, n in enumerate(names) if n.startswith(p)]]).var())
    vc = dict(zip(m.model.exog_vc.names, m.vcomp))
    out = {"procedure (DRG)": part("C(drg"), "state": part("C(state"), "region inside state": vc["hrr"], "hospital": vc["h"], "row noise": float(m.scale)}
    return out, bool(m.converged)
