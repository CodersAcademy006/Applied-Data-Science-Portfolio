# %% [markdown]
# # Hospital bills, part 2: simple rules first, then models, on hospitals the model has not met
#
# **The test I care about.** A bank would never test a credit model on customers it trained on. Here, the same idea: **every score in this notebook is measured on whole hospitals that were held out**. If a model has seen some of a hospital's rows, it can memorise the hospital's habit, and the score then says nothing about a hospital it meets for the first time. I measure how big that inflation is in section 1.
#
# **The model idea in plain words.** A hospital's log bill for a DRG is written as `DRG average + habit x sensitivity`. The *habit* is one number per hospital. The *sensitivity* is one number per DRG that says how strongly that DRG follows the hospital habit (some DRGs are marked up more than others). When we meet a new hospital we start from a guess based on its neighbours (same state, same region, same zip area) and then update the guess with as many of its DRG prices as we are allowed to see. That "number of DRGs shown" is called **k** below. k = 0 means a hospital we know nothing about except where it is.
#
# **How the score works.** For every hospital I hide a fixed random 30% of its DRGs. The score is the root mean squared error (RMSE) on the hidden cells, in log units. 0.30 means a typical miss of a factor of exp(0.30) = 1.35, so the guess is off by about 35%. **Skill** = 1 - (model error / error of the DRG-average rule), counted on the same hidden cells, so 0% means no better than the DRG average and 100% means perfect.
#
# **Folds.** Development hospitals are split into 3 groups. Each fold trains on two groups and scores on the third, always whole hospitals. (3 folds keep the notebook quick.)

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict
from data import load_raw, prepare, split
from models import *
from pipeline import setup, fit_habit, area_keys, hospital_features, lgb_matrix, folds_of
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = rep.res
BLUE, RED, GREY, GREEN, GOLD, PURPLE = "#3b6e8f", "#c0504d", "#8c8c8c", "#5b8c5a", "#c9a227", "#7a5c99"
d, dev, ex, drgs = setup(); del ex
dpids = np.sort(dev.pid.unique()); FOLDS = folds_of(dpids, 3)
fam_of = dev.drop_duplicates("drg_code").set_index("drg_code").family.reindex(drgs).values
print("development hospitals", len(dpids), "| folds", [len(f) for f in FOLDS])

# %% [markdown]
# ## 1. A common mistake and what it does to the score
# **The mistake:** cutting rows at random into train and test. Rows of the same hospital then sit on both sides. A flexible model can use zip code, number of patients and payments to recognise the hospital and copy its habit. I fit the same boosted-tree model twice: once with random row cuts and once with whole hospitals held out, and compare R squared (share of variance explained, on the log bill; 1 is perfect).

# %%
from sklearn.model_selection import KFold
import lightgbm as lgb
feats_leak = ["drg_code", "state", "zip", "hrr_code", "n", "log_pay", "log_mcare"]
sub = dev.sample(min(len(dev), 60000), random_state=0).reset_index(drop=True)
cats = {c: sorted(sub[c].unique()) for c in ["drg_code", "state"]}
def X_(x):
    z = x[feats_leak].copy()
    for c in cats: z[c] = pd.Categorical(z[c], categories=cats[c])
    return z
def r2(y, p): return 1 - ((y - p) ** 2).sum() / ((y - y.mean()) ** 2).sum()
sub = sub.iloc[:40000]
sizes = {"small model (150 trees, 31 leaves)": dict(n_estimators=150, num_leaves=31, min_child_samples=30), "flexible model (500 trees, 127 leaves)": dict(n_estimators=500, num_leaves=127, min_child_samples=5)}
res = {}
with stage("leak demo", 300):
    for mname, mp in sizes.items():
        for scheme in ["random rows", "whole hospitals"]:
            ps = np.zeros(len(sub))
            if scheme == "random rows": splits = KFold(3, shuffle=True, random_state=0).split(sub)
            else:
                hp = folds_of(np.sort(sub.pid.unique()), 3); splits = [(np.where(~sub.pid.isin(h))[0], np.where(sub.pid.isin(h))[0]) for h in hp]
            for tr, te in splits:
                m = lgb.LGBMRegressor(learning_rate=.08, n_jobs=1, verbose=-1, **mp).fit(X_(sub.iloc[tr]), sub.log_chg.iloc[tr]); ps[te] = m.predict(X_(sub.iloc[te]))
            res[(mname, scheme)] = (r2(sub.log_chg.values, ps), np.sqrt(((sub.log_chg.values - ps) ** 2).mean()))
res_drg = np.sqrt(((sub.log_chg - sub.groupby("drg_code").log_chg.transform("mean")) ** 2).mean()); rep.result("RMSE DRG average (in sample)", float(res_drg))
infl = {}
for mname in sizes:
    a, b = res[(mname, "random rows")], res[(mname, "whole hospitals")]; infl[mname] = a[0] - b[0]
    rep.result(f"R2 {mname}, random rows", a[0]); rep.result(f"R2 {mname}, whole hospitals", b[0]); rep.result(f"RMSE {mname}, random rows", a[1]); rep.result(f"RMSE {mname}, whole hospitals", b[1]); rep.result(f"R2 inflation, {mname}", float(infl[mname]))
fig, axs = plt.subplots(1, 2, figsize=(11, 4)); xs_ = np.arange(2); w = .38
for ax, ix, lab in [(axs[0], 0, "R squared"), (axs[1], 1, "RMSE (log)")]:
    ax.bar(xs_ - w / 2, [res[(m_, "random rows")][ix] for m_ in sizes], w, color=RED, label="random row cuts"); ax.bar(xs_ + w / 2, [res[(m_, "whole hospitals")][ix] for m_ in sizes], w, color=BLUE, label="whole hospitals held out")
    ax.set_xticks(xs_); ax.set_xticklabels([m_.split(" (")[0] for m_ in sizes]); ax.set_ylabel(lab)
axs[0].set_ylim(0, 1.15); axs[1].set_ylim(0, 0.7); axs[0].legend(fontsize=7, loc="upper center", ncol=2); axs[1].axhline(res_drg, color=GREY, ls="--", label="DRG average rule"); axs[1].legend(fontsize=7, loc="upper center", ncol=2)
sm_, fl_ = list(sizes)
rep.fig(fig, "random_vs_hospital_cut", f"Same features, only the cut changes. R squared with random rows against whole hospitals: {res[(sm_, 'random rows')][0]:.2f} against {res[(sm_, 'whole hospitals')][0]:.2f} for the small model (inflation {infl[sm_]:.3f}) and {res[(fl_, 'random rows')][0]:.2f} against {res[(fl_, 'whole hospitals')][0]:.2f} for the flexible model (inflation {infl[fl_]:.3f}). The more room a model has to memorise, the more a random cut flatters it. The dashed line is the DRG average rule.", "3. Experiments")

# %% [markdown]
# ## 2. The ladder of simple rules (no hospital rows shown, k = 0)
# Each rung adds one idea. Everything is fitted on the training hospitals of a fold and scored on the hidden cells of the held-out hospitals.
# 1. **Global average:** the same guess for every row.
# 2. **DRG average:** the usual starting point.
# 3. **DRG + state average:** add how far the state is from usual.
# 4. **DRG + region average:** the referral region inside the state.
# 5. **DRG + neighbour habit (shrunk):** the habit of nearby hospitals, where a small area is pulled toward its bigger area (zip area toward region toward state toward the whole country). The pull strength is `m`, tuned in section 3.
# 6. **+ what Medicare pays and hospital size:** a small boosted-tree model that reads a hospital's payment level, size and mix, which can be read without seeing a single billed price.
# 7. **Row-level boosted trees:** the usual machine-learning answer (geography only, then also with what is paid).
#
# I keep every fitted fold in memory so later sections reuse it.

# %%
def make_fold(f, rank=1, lam=2.0):
    hold = np.sort(f); tr = dev[~dev.pid.isin(hold)]; ho = dev[dev.pid.isin(hold)]
    h = fit_habit(tr, drgs, "log_chg", rank, lam); Rh = to_matrix(ho, "log_chg", drgs, hold) - h["mu"]
    return dict(hold=hold, tr=tr, ho=ho, h=h, Rh=Rh, cells=make_cells(Rh, seed=1), Hh=hospital_table(ho).loc[hold])
with stage("folds", 120):
    F = [make_fold(f) for f in FOLDS]
def geo_levels(Hh, levels): return area_keys(Hh, levels)

def ladder_fold(fo, m=4.0, with_gbm=True):
    h, Rh, cells, hold = fo["h"], fo["Rh"], fo["cells"], fo["hold"]; mu = h["mu"]; out = {}
    T = test_frame(Rh, cells); out["DRG average"] = T.assign(pred=0.0)
    gm = fo["tr"].log_chg.mean(); out["global average"] = T.assign(pred=gm - mu[T.j.values])
    tr = fo["tr"].assign(e=lambda x: x.log_chg - x.drg_code.map(dict(zip(drgs, mu))))
    sm = tr.groupby("state").e.mean(); rm = tr.assign(hs=tr.state + "|" + tr.hrr).groupby("hs").e.mean()
    st = fo["Hh"].state.values; hs = (fo["Hh"].state + "|" + fo["Hh"].hrr).values
    out["DRG + state"] = T.assign(pred=sm.reindex(st).fillna(0).values[T.h.values])
    p_reg = pd.Series(hs).map(rm).fillna(pd.Series(st).map(sm)).fillna(0).values; out["DRG + region"] = T.assign(pred=p_reg[T.h.values])
    Ht = h["H"]; pri = geo_prior(h["U"], area_keys(Ht), area_keys(fo["Hh"]), h["U"].mean(0), m)
    out["DRG + neighbour habit"] = reveal_eval(Rh, h["V"], pri, 2.0, 0, cells)
    return out, pri
with stage("ladder", 200):
    L = [ladder_fold(fo) for fo in F]

def gather(per_fold_dict_list, name):
    return pd.concat([score(od[name], fo["hold"]) for od, fo in zip(per_fold_dict_list, F)])
def skill_of(sse, base):
    pt, lo, hi = boot_skill(sse, base, n=300); return pt, lo, hi
LD = [x[0] for x in L]
base = gather(LD, "DRG average")
rungs = ["global average", "DRG average", "DRG + state", "DRG + region", "DRG + neighbour habit"]
tab = {r_: skill_of(gather(LD, r_), base) for r_ in rungs}; rm_ = {r_: boot_rmse(gather(LD, r_), 200) for r_ in rungs}
for r_ in rungs: rep.result(f"CV skill: {r_} %", 100 * tab[r_][0]); rep.result(f"CV RMSE: {r_}", rm_[r_][0])

# %% [markdown]
# ### 2a. Add the models that read payment facts
# Rung 6 and 7 need training of boosted trees. Rung 6 works at the hospital level (about 1,800 training hospitals), rung 7 at the row level. Both are small models.

# %%
def gbm_prior(fo, pri_geo, m=4.0, params=None):
    """Hospital-level boosted trees predicting the habit score from payment facts and neighbour habits. Neighbour habits of training hospitals are computed leaving the hospital itself out."""
    h = fo["h"]; pids = h["pids"]; Ht = h["H"]
    mu_p = drg_means(fo["tr"], "log_pay").reindex(drgs).values; mu_m = drg_means(fo["tr"], "log_mcare").reindex(drgs).values
    f_tr = hospital_features(fo["tr"], pids, mu_p, mu_m, drgs); f_ho = hospital_features(fo["ho"], fo["hold"], mu_p, mu_m, drgs)
    loo = geo_prior(h["U"], area_keys(Ht), area_keys(Ht), h["U"].mean(0), m, exclude_self=np.arange(len(pids)))
    f_tr["geo"] = loo[:, 0]; f_ho["geo"] = pri_geo[:, 0]
    f_tr["state_code"] = pd.Categorical(Ht.state.values, categories=sorted(d.state.unique())).codes; f_ho["state_code"] = pd.Categorical(fo["Hh"].state.values, categories=sorted(d.state.unique())).codes
    g = lgb.LGBMRegressor(n_estimators=120, learning_rate=.05, num_leaves=8, min_child_samples=20, subsample=.8, subsample_freq=1, n_jobs=1, verbose=-1, random_state=0, **(params or {})).fit(f_tr, h["U"][:, 0])
    return g.predict(f_ho)[:, None], g, f_tr.columns
with stage("hospital gbm", 200):
    for fo, (od, pri) in zip(F, L):
        pg, g, cols = gbm_prior(fo, pri); od["+ payment facts and size"] = reveal_eval(fo["Rh"], fo["h"]["V"], pg, 2.0, 0, fo["cells"]); fo["gbm"] = g; fo["gbm_cols"] = cols; fo["pg"] = pg
def lgb_rows(fo, feats, params=None):
    P, m = lgb_matrix(fo["tr"], fo["ho"], drgs, fo["hold"], feats, params, mu=fo["h"]["mu"])
    T = test_frame(fo["Rh"], fo["cells"]); return T.assign(pred=P[T.h.values, T.j.values]), m
geo_feats = ["drg_code", "state", "zip", "hrr_code"]; pay_feats = geo_feats + ["n", "log_pay", "log_mcare"]
with stage("row trees", 300):
    for fo, (od, pri) in zip(F, L):
        od["row trees (geography)"] = lgb_rows(fo, geo_feats)[0]; od["row trees (+ what is paid)"] = lgb_rows(fo, pay_feats)[0]
rungs = ["global average", "DRG average", "DRG + state", "DRG + region", "DRG + neighbour habit", "+ payment facts and size", "row trees (geography)", "row trees (+ what is paid)"]
tab = {r_: skill_of(gather(LD, r_), base) for r_ in rungs}; rm_ = {r_: boot_rmse(gather(LD, r_), 200) for r_ in rungs}
for r_ in rungs: rep.result(f"CV skill: {r_} %", 100 * tab[r_][0]); rep.result(f"CV RMSE: {r_}", rm_[r_][0])
fig, ax = plt.subplots(figsize=(9, 4.6)); y = np.arange(len(rungs))
ax.barh(y, [100 * tab[r_][0] for r_ in rungs], xerr=[[100 * (tab[r_][0] - tab[r_][1]) for r_ in rungs], [100 * (tab[r_][2] - tab[r_][0]) for r_ in rungs]], color=[GREY, GREY, BLUE, BLUE, GREEN, GREEN, GOLD, GOLD], ecolor="black", capsize=2)
ax.set_yticks(y); ax.set_yticklabels(rungs, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("skill vs the DRG average rule, % (95% range from resampling hospitals)"); ax.axvline(0, color="black", lw=.8)
best = max(rungs, key=lambda r_: tab[r_][0])
rep.fig(fig, "ladder_skill", f"On hospitals never seen in training (k = 0), the best rung is '{best}' with {100*tab[best][0]:.1f}% skill over the DRG average (range {100*tab[best][1]:.1f} to {100*tab[best][2]:.1f}). DRG + state gives {100*tab['DRG + state'][0]:.1f}% and DRG + region {100*tab['DRG + region'][0]:.1f}%.", "3. Experiments")
fig, ax = plt.subplots(figsize=(9, 4.2)); ax.barh(y, [rm_[r_][0] for r_ in rungs], xerr=[[rm_[r_][0] - rm_[r_][1] for r_ in rungs], [rm_[r_][2] - rm_[r_][0] for r_ in rungs]], color=[GREY, GREY, BLUE, BLUE, GREEN, GREEN, GOLD, GOLD], ecolor="black", capsize=2)
ax.set_yticks(y); ax.set_yticklabels(rungs, fontsize=8); ax.invert_yaxis(); ax.set_xlabel("RMSE of log bill on hidden cells (smaller is better)")
rep.fig(fig, "ladder_rmse", f"The same ladder as typical misses: the DRG average misses by a factor of {np.exp(rm_['DRG average'][0]):.2f}, DRG + state by {np.exp(rm_['DRG + state'][0]):.2f}, and the best rung ('{best}') by {np.exp(rm_[best][0]):.2f}.", "3. Experiments")

# %% [markdown]
# ## 3. Tuning the habit model
# ### 3a. How strongly to pull a small area toward its bigger area (`m`)

# %%
def prior_rmse(m, levels=("state", "hrr", "zip3")):
    se = []
    for fo in F:
        h = fo["h"]; pri = geo_prior(h["U"], area_keys(h["H"], levels), area_keys(fo["Hh"], levels), h["U"].mean(0), m)
        e = reveal_eval(fo["Rh"], h["V"], pri, 2.0, 0, fo["cells"]); se.append(score(e, fo["hold"]))
    s = pd.concat(se); return np.sqrt(s["sum"].sum() / s["count"].sum())
ms = [0, 1, 2, 4, 8, 16, 40]; curves = {lab: [prior_rmse(m, lv) for m in ms] for lab, lv in [("state only", ("state",)), ("state, region", ("state", "hrr")), ("state, region, zip area", ("state", "hrr", "zip3"))]}
fig, ax = plt.subplots(figsize=(8, 4.2))
for lab, c in curves.items(): ax.plot(range(len(ms)), c, "o-", label=lab)
ax.set_xticks(range(len(ms))); ax.set_xticklabels(ms); ax.set_xlabel("m: how many neighbours the pull toward the bigger area is worth"); ax.set_ylabel("CV RMSE at k = 0"); ax.legend()
bestm = {lab: ms[int(np.argmin(c))] for lab, c in curves.items()}; allbest = min((min(c), lab, ms[int(np.argmin(c))]) for lab, c in curves.items())
rep.result("best m (3 levels)", allbest[2]); rep.result("best prior RMSE at k=0", allbest[0])
rep.fig(fig, "tune_shrink_m", f"Using the zip area and region as well as the state helps: the best of the three variants is '{allbest[1]}' with m = {allbest[2]} and RMSE {allbest[0]:.3f}, against {min(curves['state only']):.3f} with the state only. m = 0 (no pull) is worst or near worst for the finer variants because tiny areas then rest on one hospital.", "3. Experiments")
M_BEST = allbest[2]

# %% [markdown]
# ### 3b. Rank (how many habits per hospital) and the ridge strength
# **Rank 1** means one habit number per hospital. **Rank 2** adds a second number, which can capture, for example, "this hospital marks up procedures more than medical stays". The **ridge strength** `lam` stops a hospital with few shown DRGs from getting an extreme habit. I judge on k = 5 shown DRGs because that is where the habit has something to learn from but is far from known.

# %%
def grid_cell(rank, lam, k=5, m=M_BEST):
    se = []
    for f in FOLDS:
        fo = make_fold(f, rank, lam); h = fo["h"]
        pri = geo_prior(h["U"], area_keys(h["H"]), area_keys(fo["Hh"]), h["U"].mean(0), m)
        e = reveal_eval(fo["Rh"], h["V"], pri, lam, k, fo["cells"]); se.append(score(e, fo["hold"]))
    s = pd.concat(se); return np.sqrt(s["sum"].sum() / s["count"].sum())
ranks, lams = [1, 2, 3], [0.5, 2.0, 8.0]
with stage("rank grid", 240):
    G = pd.DataFrame([[grid_cell(r_, l_) for l_ in lams] for r_ in ranks], index=ranks, columns=lams)
fig, ax = plt.subplots(figsize=(5.5, 3.6)); im = ax.imshow(G.values, cmap="viridis_r"); ax.set_xticks(range(3)); ax.set_xticklabels(lams); ax.set_yticks(range(3)); ax.set_yticklabels(ranks); ax.set_xlabel("ridge strength lam"); ax.set_ylabel("rank"); ax.grid(False)
for i in range(3):
    for j in range(3): ax.text(j, i, f"{G.values[i,j]:.3f}", ha="center", va="center", color="white", fontsize=9)
fig.colorbar(im, label="CV RMSE at k = 5"); bi = np.unravel_index(np.argmin(G.values), G.shape); RANK, LAM = ranks[bi[0]], lams[bi[1]]
rep.result("chosen rank", RANK); rep.result("chosen lam", LAM); rep.result("CV RMSE at k=5 chosen", float(G.values.min()))
rep.fig(fig, "tune_rank_lam", f"Nine settings tried (3 ranks x 3 ridge strengths). The best is rank {RANK} with lam {LAM}, RMSE {G.values.min():.3f}. The worst is {G.values.max():.3f}, so the choice matters by {100*(G.values.max()/G.values.min()-1):.1f}%.", "3. Experiments")

# %% [markdown]
# ## 4. The core experiment: how many of a hospital's DRGs must we see?
# For each held-out hospital, show k randomly chosen DRG prices (not among the hidden ones), then guess the hidden ones. Models: **neighbours only** (k ignored), **one fixed habit** (every DRG follows the habit equally, `V = 1`), and the **fitted rank models** from section 3.

# %%
KS = [0, 1, 2, 3, 5, 8, 12, 20, 30]
def fixed_habit(fo):
    h = fo["h"]; V = np.ones((len(drgs), 1)); return V
def curve(model, folds_list):
    out = {}
    for k in KS:
        se = []
        for fo in folds_list:
            h = fo["h"]; Rh = fo["Rh"]; cells = fo["cells"]
            if model == "fixed habit": V = fixed_habit(fo); Ut = np.nanmean(h["R"], axis=1, keepdims=True); Ut = np.where(np.isnan(Ut), 0, Ut)
            else: V, Ut = h["V"], h["U"]
            pri = fo["pg"] if model == "pay" else geo_prior(Ut, area_keys(h["H"]), area_keys(fo["Hh"]), Ut.mean(0), M_BEST)
            e = reveal_eval(Rh, V, pri, LAM if model != "fixed habit" else 2.0, k, cells); se.append(score(e, fo["hold"]))
        out[k] = pd.concat(se)
    return out
with stage("curves", 240):
    F1 = F; F2 = [make_fold(f, 2, LAM) for f in FOLDS]
    CUR = {"fixed habit": curve("fixed habit", F1), "rank 1": curve("rank", F1), "rank 1 + payment start": curve("pay", F1), "rank 2": curve("rank", F2)}
bs = {m_: {k: skill_of(CUR[m_][k], base) for k in KS} for m_ in CUR}
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for m_, c in zip(CUR, [GREY, BLUE, GOLD, RED]):
    ax.plot(KS, [100 * bs[m_][k][0] for k in KS], "o-", color=c, label=m_); ax.fill_between(KS, [100 * bs[m_][k][1] for k in KS], [100 * bs[m_][k][2] for k in KS], color=c, alpha=.15)
ax.set_xlabel("k: DRG prices of the new hospital shown to the model"); ax.set_ylabel("skill vs DRG average rule, %"); ax.legend()
for m_ in CUR: rep.result(f"CV skill at k=0 {m_} %", 100 * bs[m_][0][0]); rep.result(f"CV skill at k=5 {m_} %", 100 * bs[m_][5][0]); rep.result(f"CV skill at k=30 {m_} %", 100 * bs[m_][30][0])
rep.fig(fig, "learning_curve_k", f"Seeing a hospital's own prices is worth a lot. Rank 1 skill goes from {100*bs['rank 1'][0][0]:.0f}% at k = 0 to {100*bs['rank 1'][3][0]:.0f}% at k = 3, {100*bs['rank 1'][12][0]:.0f}% at k = 12 and {100*bs['rank 1'][30][0]:.0f}% at k = 30. Shaded bands are 95% ranges from resampling hospitals.", "3. Experiments")
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for m_, c in zip(CUR, [GREY, BLUE, GOLD, RED]): ax.plot(KS, [np.exp(np.sqrt(CUR[m_][k]["sum"].sum() / CUR[m_][k]["count"].sum())) for k in KS], "o-", color=c, label=m_)
ax.set_xlabel("k: DRG prices of the new hospital shown"); ax.set_ylabel("typical miss factor, exp(RMSE)"); ax.legend(); ax.set_ylim(bottom=1)
f0 = np.exp(np.sqrt(CUR["rank 1"][0]["sum"].sum() / CUR["rank 1"][0]["count"].sum())); f12 = np.exp(np.sqrt(CUR["rank 1"][12]["sum"].sum() / CUR["rank 1"][12]["count"].sum()))
rep.result("typical miss factor k=0 rank1", float(f0)); rep.result("typical miss factor k=12 rank1", float(f12))
rep.fig(fig, "miss_factor_k", f"Reading the same curve as a typical miss: a hospital we know only by location is guessed within a factor of {f0:.2f}; after 12 of its DRGs the miss shrinks to a factor of {f12:.2f}.", "3. Experiments")
half = [k for k in KS if bs["rank 1"][k][0] >= .9 * bs["rank 1"][30][0]][0]; rep.result("k needed for 90% of the k=30 skill (rank 1)", half)
r1k = pd.Series({k: bs["rank 1"][k][0] for k in KS}); gain = r1k.diff().fillna(r1k.iloc[0])
fig, ax = plt.subplots(figsize=(8, 3.8)); ax.bar([str(k) for k in KS], 100 * gain.values, color=BLUE); ax.set_xlabel("k"); ax.set_ylabel("skill gained by that step, % points")
rep.fig(fig, "marginal_gain_k", f"Each extra shown DRG buys less than the one before: going to k = 1 adds {100*gain.loc[1]:.1f} points, going from k = 12 to 20 adds {100*gain.loc[20]:.1f} points. Ninety percent of the k = 30 skill is reached by k = {half}.", "3. Experiments")

# %% [markdown]
# ### 4a. Does a habit seen on one kind of DRG carry over to another kind?
# I show the model only DRGs of one family (rows of the picture) and ask it to guess the hidden DRGs of another family (columns). If the habit were specific to the kind of care, the off-diagonal cells would be near 0%.

# %%
fams = sorted(set(fam_of)); fam_idx = {f_: np.where(fam_of == f_)[0] for f_ in fams}
TR = np.zeros((len(fams), len(fams))); NH = np.zeros_like(TR)
with stage("transfer", 240):
    for a, fa in enumerate(fams):
        for b, fb in enumerate(fams):
            se, sb = [], []
            for fo in F1:
                h = fo["h"]; pri = geo_prior(h["U"], area_keys(h["H"]), area_keys(fo["Hh"]), h["U"].mean(0), M_BEST)
                e = reveal_eval(fo["Rh"], h["V"], pri, LAM, 10, fo["cells"], test_cols=fam_idx[fb], reveal_cols=fam_idx[fa]); se.append(score(e, fo["hold"]))
                sb.append(score(e.assign(pred=0.0), fo["hold"]))
            s, bb = pd.concat(se), pd.concat(sb); TR[a, b] = 1 - s["sum"].sum() / bb["sum"].sum(); NH[a, b] = s["count"].sum()
fig, ax = plt.subplots(figsize=(8, 6)); im = ax.imshow(100 * TR, cmap="Blues", vmin=0); ax.grid(False)
ax.set_xticks(range(len(fams))); ax.set_xticklabels(fams, rotation=60, ha="right", fontsize=8); ax.set_yticks(range(len(fams))); ax.set_yticklabels(fams, fontsize=8)
ax.set_xlabel("family of the hidden DRGs being guessed"); ax.set_ylabel("family of the shown DRGs (up to 10)")
for i in range(len(fams)):
    for j in range(len(fams)): ax.text(j, i, f"{100*TR[i,j]:.0f}", ha="center", va="center", fontsize=7, color="white" if TR[i, j] > .5 * TR.max() else "black")
fig.colorbar(im, label="skill, %")
off = TR[~np.eye(len(fams), dtype=bool)]; rep.result("transfer skill diagonal mean %", float(100 * np.diag(TR).mean())); rep.result("transfer skill off-diagonal mean %", float(100 * off.mean()))
rep.fig(fig, "family_transfer", f"Habit carries across kinds of care. Guessing a family from DRGs of the same family gives {100*np.diag(TR).mean():.0f}% skill on average, and from a different family {100*off.mean():.0f}%, so most of what is learned is a hospital-wide habit and only a minority is family specific.", "3. Experiments")

# %% [markdown]
# ### 4b. What the fitted habit model learned about the DRGs
# **Sensitivity** `V` of each DRG says how much that DRG moves when the hospital habit moves. A sensitivity of 1.0 means the DRG follows the habit exactly; 0.5 means it moves half as much.

# %%
h_full = fit_habit(dev, drgs, "log_chg", RANK, LAM); V = h_full["V"]; sgn = np.sign(V[:, 0].mean()); V1 = V[:, 0] * sgn; V1n = V1 / V1.mean()
rep.result("sensitivity min", float(V1n.min())); rep.result("sensitivity max", float(V1n.max()))
fig, ax = plt.subplots(figsize=(7.5, 4.2)); cols = {f_: c for f_, c in zip(fams, plt.cm.tab10.colors)}
for f_ in fams: ax.scatter(np.where(fam_of == f_)[0], V1n[fam_of == f_], s=22, color=cols[f_], label=f_)
ax.axhline(1, color=GREY, ls="--"); ax.set_xlabel("DRG (sorted by code)"); ax.set_ylabel("sensitivity to the hospital habit (average = 1)"); ax.legend(fontsize=6, ncol=2)
lo = drgs[int(np.argmin(V1n))]; hi_ = drgs[int(np.argmax(V1n))]
rep.fig(fig, "drg_sensitivity", f"Sensitivity runs from {V1n.min():.2f} (DRG {lo}) to {V1n.max():.2f} (DRG {hi_}). A hospital with a high habit bills the DRGs at the top of this scale up more than those at the bottom.", "3. Experiments")
if RANK >= 2:
    V2 = V[:, 1]; fig, ax = plt.subplots(figsize=(6.2, 5.2))
    for f_ in fams: ax.scatter(V[fam_of == f_, 0] * sgn, V2[fam_of == f_], s=24, color=cols[f_], label=f_)
    ax.set_xlabel("loading on habit 1"); ax.set_ylabel("loading on habit 2"); ax.legend(fontsize=6)
    rep.fig(fig, "second_habit_loadings", "Second habit: DRGs placed by their loadings on habit 1 and habit 2. DRGs far from the horizontal axis are the ones the second habit moves.", "3. Experiments")
else:
    sv = np.linalg.svd(np.where(np.isnan(h_full["R"]), 0, h_full["R"]), compute_uv=False)[:8]
    fig, ax = plt.subplots(figsize=(6, 3.6)); ax.bar(range(1, 9), sv ** 2 / (sv ** 2).sum() * 100, color=BLUE); ax.set_xlabel("habit number"); ax.set_ylabel("share of the table's variance, %")
    rep.fig(fig, "habit_scree", f"The first habit carries {100*sv[0]**2/(sv**2).sum():.0f}% of the variance of the DRG-adjusted table (holes counted as zero), the second only {100*sv[1]**2/(sv**2).sum():.0f}%. That is why rank 1 is enough.", "3. Experiments")

# %% [markdown]
# ## 5. What the hospital facts say, and a second method for the variance split
# ### 5a. Does what Medicare pays a hospital predict its billing habit?

# %%
Hd = h_full["H"]; mu_p = drg_means(dev, "log_pay").reindex(drgs).values; mu_m = drg_means(dev, "log_mcare").reindex(drgs).values
hf = hospital_features(dev, h_full["pids"], mu_p, mu_m, drgs); u1 = h_full["U"][:, 0] * sgn
rp = np.corrcoef(hf.pay_index, u1)[0, 1]; rs_ = np.corrcoef(hf.log_discharges, u1)[0, 1]; rep.result("corr habit vs payment index", rp); rep.result("corr habit vs log size", rs_)
fig, axs = plt.subplots(1, 2, figsize=(10, 4)); axs[0].scatter(hf.pay_index, u1, s=4, alpha=.3, color=BLUE); axs[0].set_xlabel("how much more Medicare pays this hospital than usual (log)"); axs[0].set_ylabel("billing habit score")
axs[1].scatter(hf.log_discharges, u1, s=4, alpha=.3, color=GREEN); axs[1].set_xlabel("log of total discharges"); axs[1].set_ylabel("billing habit score")
rep.fig(fig, "habit_vs_payment_index", f"Hospitals that Medicare pays more than usual for the same DRGs tend to bill more (correlation {rp:.2f}). Size matters little (correlation {rs_:.2f}).", "3. Experiments")
imp = pd.Series(np.mean([fo["gbm"].booster_.feature_importance("gain") for fo in F], axis=0), index=F[0]["gbm_cols"]); imp = (100 * imp / imp.sum()).sort_values()
fig, ax = plt.subplots(figsize=(7, 3.8)); imp.plot.barh(ax=ax, color=BLUE); ax.set_xlabel("share of the model's gain, %")
rep.fig(fig, "hospital_gbm_importance", f"Of the facts the hospital-level model reads, '{imp.index[-1]}' carries {imp.iloc[-1]:.0f}% of the gain and '{imp.index[-2]}' {imp.iloc[-2]:.0f}%.", "3. Experiments")

# %% [markdown]
# ### 5b. Two methods for splitting the variance of the price
# **Method 1 (ladder):** sequential adjusted R squared, from notebook 1. **Method 2 (mixed model):** DRG and state as fixed effects, region and hospital as random effects with a variance each. If both methods tell the same story the split does not depend on one method. Rows are the development hospitals only.

# %%
with stage("mixed models", 300):
    VC = {t: variance_components(dev, t) for t in ["log_chg", "log_pay", "log_markup"]}
dev["hs"] = dev.state + "|" + dev.hrr
fixed_ladder = {}
for t in ["log_chg", "log_pay", "log_markup"]:
    a = [adj_r2_fixed_effects(dev[t].values, f) for f in ([dev.drg_code], [dev.drg_code, dev.state], [dev.drg_code, dev.hs], [dev.drg_code, dev.pid])]
    fixed_ladder[t] = [a[0], a[1] - a[0], a[2] - a[1], a[3] - a[2], 1 - a[3]]
labels = ["procedure (DRG)", "state", "region inside state", "hospital", "row noise"]
fig, axs = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
for ax, (nm, vals) in zip(axs, [("Method 1: ladder of R squared", {t: np.array(v) for t, v in fixed_ladder.items()}), ("Method 2: mixed model variances", {t: np.array([VC[t][0][k] for k in labels]) / sum(VC[t][0].values()) for t in VC})]):
    bottom = np.zeros(3)
    for i, lab in enumerate(labels):
        v = np.array([vals[t][i] for t in ["log_chg", "log_pay", "log_markup"]]) * 100; ax.bar(["billed", "paid", "markup"], v, bottom=bottom, label=lab, color=[BLUE, GREEN, GOLD, RED, GREY][i]); bottom += v
    ax.set_title(nm, fontsize=10)
axs[0].set_ylabel("% of the variance"); axs[1].legend(fontsize=7, loc="upper right", bbox_to_anchor=(1.45, 1))
sh = {lab: 100 * VC["log_chg"][0][lab] / sum(VC["log_chg"][0].values()) for lab in labels}
for lab in labels: rep.result(f"mixed model share of billed variance: {lab} %", sh[lab]); rep.result(f"ladder share of billed variance: {lab} %", 100 * fixed_ladder["log_chg"][labels.index(lab)])
rep.result("mixed model converged", all(VC[t][1] for t in VC))
lad = {lab: 100 * fixed_ladder["log_chg"][labels.index(lab)] for lab in labels}
rep.fig(fig, "variance_two_methods", f"Two methods, one story for the billed price. Procedure: {lad['procedure (DRG)']:.0f}% by the ladder and {sh['procedure (DRG)']:.0f}% by the mixed model; state {lad['state']:.0f}% and {sh['state']:.0f}%; region {lad['region inside state']:.0f}% and {sh['region inside state']:.0f}%; hospital {lad['hospital']:.0f}% and {sh['hospital']:.0f}%; noise {lad['row noise']:.0f}% and {sh['row noise']:.0f}%. They differ mostly in how they credit overlap, and for what is paid the procedure share is {100*VC['log_pay'][0]['procedure (DRG)']/sum(VC['log_pay'][0].values()):.0f}% (mixed model).", "3. Experiments")

# %% [markdown]
# ## 6. Error anatomy of the chosen model, on development folds only

# %%
fo_ = F[0]; h0 = fo_["h"]; pri0 = geo_prior(h0["U"], area_keys(h0["H"]), area_keys(fo_["Hh"]), h0["U"].mean(0), M_BEST)
e5 = reveal_eval(fo_["Rh"], h0["V"], pri0, LAM, 5, fo_["cells"])
resid = e5.truth - e5.pred
fig, axs = plt.subplots(1, 2, figsize=(10, 4)); axs[0].hist(resid, bins=80, color=BLUE, density=True); xs = np.linspace(resid.min(), resid.max(), 200); sdv = resid.std()
axs[0].plot(xs, np.exp(-xs ** 2 / (2 * sdv ** 2)) / (sdv * np.sqrt(2 * np.pi)), color=RED); axs[0].set_xlabel("miss on the log bill (k = 5)")
from scipy import stats as st_; st_.probplot(resid, dist="norm", plot=axs[1]); axs[1].set_title("")
rep.result("residual skew k=5", float(st_.skew(resid))); rep.result("residual share beyond 2 sd %", float(100 * (resid.abs() > 2 * sdv).mean()))
rep.fig(fig, "residual_shape", f"At k = 5 the misses are centred ({resid.mean():+.3f}) with spread {sdv:.2f}. {100*(resid.abs()>2*sdv).mean():.1f}% of misses are beyond two standard deviations (a bell curve would give 4.6%) and the skew is {st_.skew(resid):+.2f}.", "3. Experiments")
e5["fam"] = fam_of[e5.j.values]; byf = e5.assign(se=resid ** 2).groupby("fam").se.mean().pipe(np.sqrt).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.barh(byf.index, byf.values, color=GREEN); ax.set_xlabel("RMSE at k = 5 (log)")
rep.fig(fig, "error_by_family_dev", f"On a development fold, error at k = 5 is lowest for '{byf.index[0]}' ({byf.iloc[0]:.3f}) and highest for '{byf.index[-1]}' ({byf.iloc[-1]:.3f}).", "3. Experiments")
print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items()})
