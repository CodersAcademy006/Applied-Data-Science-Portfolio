# %% [markdown]
# # Planet hunt, part 2: what counts as a find
#
# The search returns its best dip for every star, planet or not. This notebook decides which of those to believe,
# using only the **development** half of the stars. The exam half stays untouched until part 3.
#
# **How a claim gets a price.** The same search also ran on the light curves turned upside down. A real transit
# becomes a bump and cannot be found, so every "planet" reported on a flipped curve is invented by noise or by the
# star. That count is the price of a rule. Planted planets and the listed planets on development stars measure what
# the rule keeps.
#
# **The budget** (an assumption, chosen before looking): at most 2 invented planets per 100 flipped stars.
#
# **Ladder of rules, simplest first**
# 1. The Kepler mission's line: signal to noise (SNR) of 7.1 or more.
# 2. Stronger lines on SNR and on SDE (how far the peak stands above its neighbours in the periodogram).
# 3. Lines plus vetting tests, each a named physical reason to reject.
# 4. A model on the same measurements (logistic regression and a random forest), scored by cross validation that never splits a star.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, roc_curve
from IPython.display import display
from picked import Picked
from data import OUT
import run
from common import Bench, rule, signals, match_catalogue, add_verdict, ALL_TESTS, MODEL_FEATS, SNR_KEPLER, logistic, forest, expected_snr
from data import stars
rep = Picked(OUT)
run.run()  # nothing to do when the results are already on disk
B = Bench("development")
BUDGET = 2.0
SEC = "Flipped curves"; SEC2 = "Planted planets"; SEC3 = "Vetting tests"; SEC4 = "Choosing the rule"
print(len(B.hosts), "planet hosts,", len(B.false), "false positive stars,", len(B.empty), "stars with nothing listed")

# %% [markdown]
# ## Real against flipped

# %%
top_real = B.real[(B.real["rank"] == 0) & B.real.kepid.isin(B.empty)]; top_inv = B.inverted[B.inverted["rank"] == 0]
bins = np.linspace(np.log10(4), np.log10(max(top_real.snr.max(), top_inv.snr.max())), 40)
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(np.log10(top_inv.snr), bins, alpha=.6, label="flipped (all invented)"); ax.hist(np.log10(top_real.snr), bins, alpha=.6, label="same stars, right way up")
ax.axvline(np.log10(SNR_KEPLER), color="k", ls="--"); ax.set_xlabel("log10 of the best dip's SNR"); ax.set_ylabel("stars"); ax.legend()
over = (top_inv.snr >= SNR_KEPLER).mean()
rep.fig(fig, "snr_flipped", f"{over:.0%} of flipped stars pass the SNR 7.1 line (dashed). On this data that line alone invents planets.", SEC)
rep.result("development flipped stars over SNR 7.1", round(float(over), 3))

fig, ax = plt.subplots(figsize=(8, 4))
b2 = np.linspace(0, np.percentile(np.r_[top_real.sde, top_inv.sde], 98), 30)
ax.hist(top_inv.sde.clip(upper=b2[-1]), b2, alpha=.6, label="flipped"); ax.hist(top_real.sde.clip(upper=b2[-1]), b2, alpha=.6, label="right way up")
ax.set_xlabel("SDE of the best dip"); ax.set_ylabel("stars"); ax.legend()
rep.fig(fig, "sde_flipped", f"The middle SDE is {top_inv.sde.median():.1f} flipped and {top_real.sde.median():.1f} upright on stars with nothing listed, so the two piles largely overlap.", SEC)

T = B.table()
fig, ax = plt.subplots(figsize=(8, 5.5))
for src, c, mk in [("flipped light curve", ".6", "x"), ("listed false positive", "C3", "s"), ("planted planet", "C0", "."), ("listed planet", "C2", "o")]:
    g = T[T.source == src]; ax.scatter(g.snr, g.sde, s=18, c=c, marker=mk, label=f"{src} ({len(g)})", alpha=.7)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("SNR"); ax.set_ylabel("SDE"); ax.legend(fontsize=8)
rep.fig(fig, "snr_sde", "Every strong signal with a known truth. Flipped curve signals crowd the lower left, and listed false positives sit high up, so strength alone cannot reject them.", SEC)

# %% [markdown]
# ## What planted planets say about the search

# %%
planted = B.injected.sort_values(["kepid", "k", "rank"])
first = planted.groupby(["kepid", "k"]).first().reset_index()
got = planted[planted.is_planted].groupby(["kepid", "k"]).first()
first["recovered"] = [((r.kepid, r.k) in got.index) for r in first.itertuples()]
g = got.reset_index()
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.loglog(first.true_period, first.period, ".", ms=4, color=".6", label="best dip found")
ax.loglog(g.true_period, g.period, ".", ms=5, color="C0", label="matches the planted one")
for f in (0.5, 1, 2):
    ax.loglog([1, 60], [f, 60 * f], "k", lw=.5, alpha=.4)
ax.set_xlabel("planted period (days)"); ax.set_ylabel("period the search reported (days)"); ax.legend()
rep.fig(fig, "period_recovery", f"{first.recovered.mean():.0%} of planted planets come back with the right period and timing; misses scatter because the search then reports whatever noise was loudest.", SEC2)

S = stars().set_index("kepid")
info = B.injected.drop_duplicates("kepid").set_index("kepid")
first["expected"] = [float(expected_snr(r.true_period, r.true_rp, S.radius[r.kepid], S.mass[r.kepid], info.noise[r.kepid], info.n_points[r.kepid])) for r in first.itertuples()]
edges = np.array([0, 4, 7, 10, 14, 20, 30, 60, 1e9]); mid = ["<4", "4-7", "7-10", "10-14", "14-20", "20-30", "30-60", ">60"]
frac = first.groupby(pd.cut(first.expected, edges), observed=False).recovered.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(mid, frac["mean"], "o-"); [ax.text(i, v + .03, str(n), ha="center", fontsize=8) for i, (v, n) in enumerate(zip(frac["mean"].fillna(0), frac["size"]))]
ax.set_ylim(0, 1.12); ax.set_xlabel("expected SNR from depth, star noise and number of transits (count above each dot)"); ax.set_ylabel("share recovered")
half_at = next((m for m, v in zip(mid, frac["mean"]) if v >= 0.5), "none")
rep.fig(fig, "recovery_vs_snr", f"Half of planted planets are recovered from the {half_at} bin upward; this curve is what turns a blank star into a statement about which planets it cannot hold.", SEC2)

def heat(ax, d, ycol, ybins, xcol="true_period"):
    xbins = np.array([1, 2, 4, 8, 16, 32, 60])
    H = np.full((len(ybins) - 1, len(xbins) - 1), np.nan); N = H.copy()
    for i in range(len(ybins) - 1):
        for j in range(len(xbins) - 1):
            m = d[ycol].between(ybins[i], ybins[i + 1]) & d[xcol].between(xbins[j], xbins[j + 1])
            N[i, j] = m.sum(); H[i, j] = d.recovered[m].mean() if m.sum() else np.nan
    im = ax.imshow(H, origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto")
    for i in range(H.shape[0]):
        for j in range(H.shape[1]):
            if N[i, j]:
                ax.text(j, i, f"{H[i,j]:.0%}\n{int(N[i,j])}", ha="center", va="center", fontsize=8, color="w" if H[i, j] < .6 else "k")
    ax.set_xticks(range(len(xbins) - 1), [f"{a:g}-{b:g}" for a, b in zip(xbins, xbins[1:])]); ax.set_yticks(range(len(ybins) - 1), [f"{a:g}-{b:g}" for a, b in zip(ybins, ybins[1:])])
    ax.grid(False); ax.set_xlabel("period (days)"); return im, H
fig, ax = plt.subplots(figsize=(9, 5))
im, H = heat(ax, first, "true_rp", np.array([0.6, 1, 1.5, 2, 3, 4, 6])); ax.set_ylabel("planted radius (Earths)"); plt.colorbar(im, label="share recovered")
big, small = first[first.true_rp >= 3].recovered.mean(), first[first.true_rp < 1.5].recovered.mean()
rep.fig(fig, "completeness_development", f"Detection completeness: planets of 3 Earth radii or more are found {big:.0%} of the time, those under 1.5 only {small:.0%} (percent and number planted in each cell).", SEC2)
rep.result("development completeness, radius 3 or more", round(float(big), 3)); rep.result("development completeness, radius under 1.5", round(float(small), 3))

# %% [markdown]
# ## Which way of removing slow changes keeps the most planets

# %%
det = signals("detrend")
det["hit"] = [run.matches(r, {"period": r["true_period"], "t0": r["true_t0"]}) for r in det.to_dict("records")]
det["name"] = det.method + " " + det.window.astype(str)
ids = det.kepid.unique()
ref = signals("injected"); ref = ref[(ref.k == 0) & (ref["rank"] == 0) & ref.kepid.isin(ids)]
ref_hit = np.array([run.matches(r, {"period": r["true_period"], "t0": r["true_t0"]}) for r in ref.to_dict("records")])
scores = det.groupby("name").hit.mean().to_dict(); scores["median 2.0 (used)"] = float(ref_hit.mean())
scores = pd.Series(scores).sort_values()
fig, ax = plt.subplots(figsize=(8, 3.8))
ax.barh(scores.index, scores.values, color=["C3" if "used" in i else "C0" for i in scores.index]); ax.set_xlabel("share of planted planets that are the best dip")
rep.fig(fig, "detrenders", f"On the same {len(ids)} planted planets the best cleaning is {scores.index[-1]} ({scores.iloc[-1]:.0%}) and the worst {scores.index[0]} ({scores.iloc[0]:.0%}).", SEC2)
for n, v in scores.items():
    rep.result(f"detrend test, {n}", round(float(v), 3))

# %% [markdown]
# ## The vetting tests, one at a time
# Each test is a question an astronomer asks about a dip. The threshold is the usual textbook value. A test is kept
# only if it throws away at most 5% of the known good signals on development stars.

# %%
G = T[T.label == 1]; Bad = T[T.label == 0]
panels = [("top_event_share", "share of the signal from its single deepest event", 0.5, False), ("odd_even_sigma", "odd against even depth difference (sigma)", 3.5, True),
          ("secondary_excess", "second dip beyond the biggest bump (sigma)", 3, True), ("rp_earth", "implied radius (Earths)", 22, True),
          ("duration_ratio", "dip length / expected for this star", 2.0, True), ("centroid_ratio", "light centre shift / pretend shifts", 6, True),
          ("wave_ratio", "slow wave at the orbit period / dip depth", 0.5, True), ("flatness", "outer half depth / inner half depth", None, False),
          ("n_events", "number of transits seen", 3, True)]
for col, lab, thr, logx in panels:
    fig, ax = plt.subplots(figsize=(8, 3.6))
    for src, c in [("listed planet", "C2"), ("planted planet", "C0"), ("listed false positive", "C3"), ("flipped light curve", ".5")]:
        v = T[T.source == src][col].to_numpy(float)
        v = np.log10(1 + np.maximum(v, 0)) if logx else v
        ax.plot(np.sort(v), np.linspace(0, 1, len(v)), label=src, color=c)
    if thr is not None:
        ax.axvline(np.log10(1 + thr) if logx else thr, color="k", ls="--")
    ax.set_xlabel(("log10(1 + " + lab + ")") if logx else lab); ax.set_ylabel("share of signals below"); ax.legend(fontsize=8)
    note = f"Middle value: {G[col].median():.2f} for good signals, {Bad[col].median():.2f} for bad ones"
    if thr is not None:
        op = (lambda x: x < thr) if col == "n_events" else (lambda x: x > thr)
        note += f"; the line (dashed) rejects {op(G[col]).mean():.0%} of good and {op(Bad[col]).mean():.0%} of bad."
    else:
        note += "; a flat floor sits near 1 and a V shape lower."
    rep.fig(fig, f"test_{col}", note, SEC3)

# %%
rows = []
recs_g, recs_b = G.to_dict("records"), Bad.to_dict("records")
for name, test in ALL_TESTS.items():
    rows.append((name, np.mean([test(r) for r in recs_g]), np.mean([test(r) for r in recs_b])))
tests = pd.DataFrame(rows, columns=["test", "good rejected", "bad rejected"]).set_index("test").sort_values("bad rejected")
USE = list(tests.index[tests["good rejected"] <= 0.05])
display(tests.round(3))
fig, ax = plt.subplots(figsize=(10, 4.8))
y = np.arange(len(tests))
ax.barh(y + .2, tests["bad rejected"], .4, label="bad signals rejected", color="C3"); ax.barh(y - .2, tests["good rejected"], .4, label="good signals rejected", color="C2")
ax.set_yticks(y, [t + ("" if t in USE else " (dropped)") for t in tests.index], fontsize=8); ax.legend(); ax.set_xlabel("share rejected")
rep.fig(fig, "test_ablation", f"{len(USE)} of {len(tests)} tests are kept. The most useful kept test is '{tests.loc[USE]['bad rejected'].idxmax()}', which removes {tests.loc[USE]['bad rejected'].max():.0%} of bad signals.", SEC3)
rep.result("vetting tests kept", "; ".join(USE))

# %% [markdown]
# ## Choosing the rule
# Every pair of lines on SNR and SDE, with the kept tests, scored on development stars.

# %%
snrs = [7.1, 8, 9, 10, 12, 14, 18, 25]; sdes = [0, 5, 6, 7, 8, 9, 10, 12]
def pick(table):
    """Most planets kept inside the budget; if nothing fits, the rules that invent least."""
    ok = table[table["invented per 100 flipped stars"] <= BUDGET]
    if not len(ok):
        ok = table[table["invented per 100 flipped stars"] == table["invented per 100 flipped stars"].min()]
    ok = ok.assign(k=(ok["listed planets recovered"] + ok["planted planets recovered"]) / 2)
    return ok.sort_values(["k", "snr", "sde"], ascending=[False, False, False]).iloc[0]
grid_scores = []
for a in snrs:
    for b in sdes:
        sc = B.score(rule(a, b, USE))
        grid_scores.append({"snr": a, "sde": b, **sc})
G2 = pd.DataFrame(grid_scores)
G2["kept share"] = (G2["listed planets recovered"] + G2["planted planets recovered"]) / 2
best = pick(G2)
rep.result("budget met by lines and tests", "yes" if best["invented per 100 flipped stars"] <= BUDGET else "no")
fig, ax = plt.subplots(figsize=(8, 5))
ax.scatter(G2["invented per 100 flipped stars"], G2["kept share"], c=G2.sde, s=30, cmap="viridis"); plt.colorbar(ax.collections[0], label="SDE line")
ax.axvline(BUDGET, color="k", ls="--"); ax.plot(best["invented per 100 flipped stars"], best["kept share"], "r*", ms=15)
ax.set_xscale("symlog"); ax.set_xlabel("invented planets per 100 flipped stars"); ax.set_ylabel("planets kept (listed and planted, averaged)")
rep.fig(fig, "tradeoff", f"Rules made of two lines and the named tests. The best one (star, SNR {best.snr:g} and SDE {best.sde:g}) keeps {best['kept share']:.0%} of planets and invents {best['invented per 100 flipped stars']:.0f} per 100, " + ("inside" if best["invented per 100 flipped stars"] <= BUDGET else "over") + f" the budget of {BUDGET:.0f} (dashed).", SEC4)
piv = G2.pivot(index="sde", columns="snr", values="invented per 100 flipped stars")
fig, ax = plt.subplots(figsize=(8, 5))
im = ax.imshow(np.log10(1 + piv), origin="lower", aspect="auto", cmap="magma_r"); ax.grid(False)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        ax.text(j, i, f"{piv.iat[i,j]:.0f}", ha="center", va="center", fontsize=9, color="w" if np.log10(1 + piv.iat[i, j]) > 1 else "k")
ax.set_xticks(range(len(piv.columns)), piv.columns); ax.set_yticks(range(len(piv.index)), piv.index); ax.set_xlabel("SNR line"); ax.set_ylabel("SDE line")
plt.colorbar(im, label="log10(1 + invented)")
rep.fig(fig, "invented_grid", f"Invented planets per 100 flipped stars for every pair of lines: {piv.iat[0,0]:.0f} at the loosest corner and {piv.iat[-1,-1]:.0f} at the strictest.", SEC4)

# %% [markdown]
# ## Can a model judge better than the rules?

# %%
groups = T.kepid.to_numpy(); oof = {}
for name, make in [("logistic regression", logistic), ("random forest", forest)]:
    p = np.zeros(len(T))
    for tr, te in GroupKFold(5).split(T, T.label, groups):
        p[te] = make().fit(T[MODEL_FEATS].iloc[tr], T.label.iloc[tr]).predict_proba(T[MODEL_FEATS].iloc[te])[:, 1]
    oof[name] = p
fig, ax = plt.subplots(figsize=(6, 5.5))
for name, s in [("SNR alone", T.snr), ("SDE alone", T.sde), ("logistic regression", oof["logistic regression"]), ("random forest", oof["random forest"])]:
    fp, tp, _ = roc_curve(T.label, s); auc = roc_auc_score(T.label, s); ax.plot(fp, tp, label=f"{name}: {auc:.3f}")
    rep.result(f"development AUC, {name}", round(float(auc), 3))
ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.set_xlabel("bad signals let through"); ax.set_ylabel("good signals kept"); ax.legend()
rep.fig(fig, "model_roc", f"Telling good signals from bad ones: SNR alone scores {roc_auc_score(T.label, T.snr):.3f}, the random forest {roc_auc_score(T.label, oof['random forest']):.3f} on stars it did not train on (1 is perfect, 0.5 a coin flip).", SEC4)

# put each model on the same footing: its own threshold, set to the same budget on flipped stars
def model_scores(p):
    d = T.assign(p=p)
    inv = d[d.source == "flipped light curve"]
    allowed = int(BUDGET * len(B.empty) / 100)
    ranked = np.sort(inv.p.to_numpy())[::-1]
    thr = ranked[allowed] + 1e-9 if len(ranked) > allowed else 0.0
    n_listed = len(B.planets); n_false = len(B.false_list)
    listed = (d[d.source == "listed planet"].p >= thr).sum() / n_listed
    pl = (d[d.source == "planted planet"].p >= thr).sum() / B.n_planted
    fp = (d[d.source == "listed false positive"].p >= thr).sum() / n_false
    return thr, {"listed planets recovered": float(listed), "planted planets recovered": float(pl), "listed false positives claimed": float(fp),
                 "invented per 100 flipped stars": 100 * float((inv.p >= thr).sum()) / len(B.empty)}
ladder = {"SNR 7.1 line": B.score(rule(7.1, 0, [])), "best lines, no tests": None, "lines and tests": B.score(rule(best.snr, best.sde, USE))}
plain = pd.DataFrame([{"snr": a, "sde": b, **B.score(rule(a, b, []))} for a in snrs for b in sdes])
pk = pick(plain)
ladder["best lines, no tests"] = B.score(rule(pk.snr, pk.sde, []))
thr = {}
for name, p in oof.items():
    thr[name], ladder[name] = model_scores(p)
L = pd.DataFrame(ladder).T
display(L.round(3))
for col, fname, lab in [("listed planets recovered", "ladder_listed", "share of listed planets recovered"), ("planted planets recovered", "ladder_planted", "share of planted planets recovered"),
                        ("listed false positives claimed", "ladder_false", "share of listed false positives claimed"), ("invented per 100 flipped stars", "ladder_invented", "invented per 100 flipped stars")]:
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.barh(L.index, L[col]); ax.invert_yaxis(); ax.set_xlabel(lab)
    for i, v in enumerate(L[col]):
        ax.text(v, i, f" {v:.2f}", va="center", fontsize=8)
    rep.fig(fig, fname, f"{lab[0].upper() + lab[1:]}: {L[col].iloc[0]:.2f} with the plain 7.1 line and {L.loc['lines and tests', col]:.2f} with lines and tests.", SEC4)

# %% [markdown]
# ## Freeze
# The rule with the highest share of planets kept inside the budget goes to the exam. When two are within 2 points,
# the one with named reasons wins, because every rejection can then be explained.

# %%
inside = L[L["invented per 100 flipped stars"] <= max(BUDGET, L.loc["lines and tests", "invented per 100 flipped stars"])]
kept_share = (inside["listed planets recovered"] + inside["planted planets recovered"]) / 2
winner = kept_share.idxmax()
if "lines and tests" in kept_share and kept_share[winner] - kept_share["lines and tests"] <= 0.02:
    winner = "lines and tests"
rep.result("final rule", winner); rep.result("chosen SNR line", float(best.snr)); rep.result("chosen SDE line", float(best.sde))
rep.result("model threshold", float(thr.get(winner, 0.0)))
for i, r in L.iterrows():
    rep.result(f"development, {i}: listed recovered", round(float(r["listed planets recovered"]), 3))
    rep.result(f"development, {i}: invented per 100", round(float(r["invented per 100 flipped stars"]), 2))
print("final rule:", winner)
