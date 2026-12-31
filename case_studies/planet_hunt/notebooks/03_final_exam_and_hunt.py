# %% [markdown]
# # Planet hunt, part 3: the exam, the blank stars, and the hunt
#
# The rule was frozen in part 2 on development stars. This notebook opens the other half once, then asks what an empty
# result on a star is worth, and finally looks at what survives on stars where no planet or candidate is listed.
#
# **Honesty rule.** A signal that survives here is a **candidate signal nobody has confirmed**. Confirming a planet
# needs other telescopes to weigh it or to rule out a faint neighbour. This study does neither.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from IPython.display import display
from picked import Picked
from data import OUT
from common import (Bench, rule, final_judge, match_catalogue, detected, add_verdict, reasons, folded, grid, boot_range,
                    expected_snr, cross_check, labels, MODEL_FEATS, logistic, forest)
from data import stars, raw, prepare, DATA
from search import in_transit
from run import matches
rep = Picked(OUT); res = rep.res
judge = final_judge(res)
use = res["vetting tests kept"].split("; "); SNR, SDE = res["chosen SNR line"], res["chosen SDE line"]
S = stars().set_index("kepid")
SEC = "The exam"; SEC2 = "What the search found"; SEC3 = "Rejects, with reasons"; SEC4 = "How the judging works"; SEC5 = "What an empty result rules out"; SEC6 = "The hunt"
cache = {}
def series(k):
    if k not in cache:
        cache[k] = prepare(raw(int(k)))
    return cache[k]

# %% [markdown]
# ## The exam, opened once

# %%
B = Bench("exam"); D = Bench("development")
exam = B.score(judge); dev = D.score(judge); line = B.score(rule(7.1, 0, []))
table = pd.DataFrame({"exam, frozen rule": exam, "development (model trained here)": dev, "exam, plain 7.1 line": line}).T
display(table.round(3))
for k, v in exam.items():
    rep.result(f"EXAM {k}", round(float(v), 3))
for k, v in line.items():
    rep.result(f"EXAM plain 7.1 line, {k}", round(float(v), 3))
rep.result("EXAM listed planets", len(B.planets)); rep.result("EXAM flipped stars", len(B.empty))

real = B.real.assign(kept=judge(B.real)); inv = B.inverted.assign(kept=judge(B.inverted))
M = match_catalogue(B.planets, real); M["ok"] = detected(M)
by_star = [g.ok.to_numpy() for _, g in M.groupby("kepid")]
lo, hi = boot_range(by_star, lambda x: np.concatenate(x).mean())
inv_by = [np.array([inv.kept[inv.kepid == k].sum()]) for k in sorted(B.empty)]
ilo, ihi = boot_range(inv_by, lambda x: 100 * np.concatenate(x).mean())
rep.result("EXAM listed recovered, range low", round(lo, 3)); rep.result("EXAM listed recovered, range high", round(hi, 3))
rep.result("EXAM invented per 100, range low", round(ilo, 2)); rep.result("EXAM invented per 100, range high", round(ihi, 2))

fig, ax = plt.subplots(figsize=(10, 4))
cols = ["listed planets recovered", "planted planets recovered", "listed false positives claimed"]
x = np.arange(len(cols))
for i, (name, row) in enumerate(table.iterrows()):
    ax.bar(x + (i - 1) * .27, row[cols], .27, label=name)
ax.errorbar(x[0] - .27, exam[cols[0]], yerr=[[exam[cols[0]] - lo], [hi - exam[cols[0]]]], fmt="none", color="k", capsize=3)
ax.set_xticks(x, cols); ax.set_ylim(0, 1); ax.legend(fontsize=8)
rep.fig(fig, "exam_summary", f"On unseen stars the frozen rule recovers {exam[cols[0]]:.0%} of listed planets (95% range {lo:.0%} to {hi:.0%}, {len(B.planets)} planets) and claims {exam[cols[2]]:.0%} of listed false positives.", SEC)

fig, ax = plt.subplots(figsize=(7, 3.6))
ax.bar(table.index, table["invented per 100 flipped stars"]); ax.axhline(2, color="k", ls="--"); ax.set_yscale("symlog"); ax.set_ylabel("invented per 100 flipped stars")
ax.tick_params(axis="x", labelsize=8)
rep.fig(fig, "exam_invented", f"Price on unseen flipped stars: {exam['invented per 100 flipped stars']:.1f} invented per 100 (range {ilo:.1f} to {ihi:.1f}) against a budget of 2 (dashed); the plain line gives {line['invented per 100 flipped stars']:.0f}.", SEC)

# %% [markdown]
# ## Where it succeeds and fails
# Both halves are pooled for the breakdowns below, to have enough planets in each group. The headline numbers above stay exam only.

# %%
A = pd.concat([match_catalogue(D.planets, D.real.assign(kept=judge(D.real))), M.drop(columns="ok")], ignore_index=True)
A["ok"] = detected(A)
A = A.merge(S[["kepmag"]], left_on="kepid", right_index=True)
for col, edges, lab, name in [("koi_prad", [0, 1.5, 2.5, 4, 8, 100], "listed radius (Earths)", "by_radius"), ("koi_period", [1, 3, 10, 20, 40, 60], "listed period (days)", "by_period"),
                              ("kepmag", [0, 12, 13, 13.5, 14, 15], "Kepler magnitude", "by_magnitude"), ("koi_depth", [0, 100, 300, 1000, 3000, 1e7], "listed depth (ppm)", "by_depth")]:
    g = A.groupby(pd.cut(A[col], edges), observed=True).ok.agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.bar([str(i) for i in g.index], g["mean"]); [ax.text(i, v + .02, f"n={int(n)}", ha="center", fontsize=8) for i, (v, n) in enumerate(zip(g["mean"], g["size"]))]
    ax.set_ylim(0, 1.1); ax.set_xlabel(lab); ax.set_ylabel("share of listed planets recovered")
    rep.fig(fig, name, f"Recovery runs from {g['mean'].min():.0%} to {g['mean'].max():.0%} across these groups of {lab}.", SEC2)

F = A[A.found]
for a, b, lab, name, unit in [("koi_period", "found_period", "period", "agree_period", "days"), ("koi_depth", "found_depth", "depth", "agree_depth", "ppm"), ("koi_prad", "found_rp_earth", "radius", "agree_radius", "Earth radii")]:
    y = F[b] * (1e6 if lab == "depth" else 1)
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.loglog(F[a], y, ".", ms=6); ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.yaxis.set_minor_formatter(plt.NullFormatter()); lim = [min(F[a].min(), y.min()), max(F[a].max(), y.max())]; ax.plot(lim, lim, "k--", lw=1)
    ax.set_xlabel(f"catalogue {lab} ({unit})"); ax.set_ylabel(f"blind search {lab} ({unit})")
    off = np.median(np.abs(y / F[a] - 1))
    rep.fig(fig, name, f"For the {len(F)} listed planets found, the blind {lab} differs from the catalogue by {off:.3%} in the middle case." if lab == "period" else f"For the {len(F)} listed planets found, the blind {lab} differs from the catalogue by {off:.0%} in the middle case.", SEC2)
rep.result("median period difference vs catalogue, percent", round(float(100 * np.median(np.abs(F.found_period / F.koi_period - 1))), 4))

def gallery(rows, name, title, note, section, color="C0"):
    fig, ax = grid(len(rows))
    for a, r in zip(ax, rows):
        folded(a, r["kepid"], r, series=series(r["kepid"]), color=color)
        a.set_title(r["title"], fontsize=9); a.set_xlabel("hours from mid dip", fontsize=8); a.set_ylabel("ppm", fontsize=8)
    fig.suptitle(title); fig.tight_layout()
    rep.fig(fig, name, note, section)

found = A[A.ok].sort_values("found_snr")
def as_rows(df):
    return [{"kepid": r.kepid, "period": r.found_period, "t0": r.found_t0, "duration": r.found_duration, "depth": r.found_depth,
             "title": f"KIC {r.kepid}  P={r.found_period:.3f} d  {r.found_rp_earth:.1f} Re  SNR {r.found_snr:.0f}"} for r in df.itertuples()]
third = len(found) // 3
for i, (part, lab) in enumerate([(found.iloc[-9:], "strongest"), (found.iloc[third:third + 9], "middling"), (found.iloc[:9], "faintest")]):
    gallery(as_rows(part), f"recovered_{lab}", f"Listed planets found blind, {lab}", f"{len(part)} of the {lab} recovered planets, folded on the period the search found; depths run {part.found_depth.min()*1e6:,.0f} to {part.found_depth.max()*1e6:,.0f} ppm.", SEC2)

# %%
pick = found.iloc[np.linspace(0, len(found) - 1, 6).astype(int)]
fig, ax = grid(6, cols=2, w=6, h=2.4)
for a, r in zip(ax, pick.itertuples()):
    c = np.load(DATA / "runs" / "real" / f"{r.kepid}_curve.npz")
    a.plot(c["period"], c["snr"], lw=.6); a.set_xscale("log"); a.axvline(r.koi_period, color="C3", ls="--", alpha=.6)
    a.set_title(f"KIC {r.kepid}: listed {r.koi_period:.3f} d (red)", fontsize=9); a.set_xlabel("trial period (days)", fontsize=8); a.set_ylabel("SNR", fontsize=8)
fig.tight_layout()
rep.fig(fig, "periodograms", "Six periodograms from weak to strong: a real planet gives a sharp peak with smaller echoes at simple fractions of its period.", SEC2)

miss = A[~A.ok]
def why(r):
    if not r.found:
        return "not among the dips found"
    if not (r.found_snr >= SNR and r.found_sde >= SDE):
        return "found but under the strength lines"
    return "rejected by: " + str(r.found_why).split(", ")[0]
counts = miss.apply(why, axis=1).value_counts()
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(counts.index, counts.values); ax.invert_yaxis(); ax.set_xlabel("listed planets missed")
rep.fig(fig, "missed_why", f"Of {len(miss)} listed planets missed, the most common cause is '{counts.index[0]}' ({counts.iloc[0]}).", SEC2)

# %% [markdown]
# ## The reject pile
# Every strong dip that a test threw out, across all stars, with the reason.

# %%
allreal = pd.concat([D.real, B.real], ignore_index=True)
V = add_verdict(allreal, SNR, SDE, use)
rej = V[V.strong & (V.why != "")]
rc = pd.Series([w for s in rej.why for w in s.split(", ")]).value_counts()
fig, ax = plt.subplots(figsize=(10, 4))
ax.barh(rc.index, rc.values, color="C3"); ax.invert_yaxis(); ax.set_xlabel("strong signals rejected (one can fail several tests)")
rep.fig(fig, "reject_reasons", f"{len(rej)} strong dips were thrown out; the commonest reason is '{rc.index[0]}'.", SEC3)
rep.result("strong signals rejected, all stars", len(rej))

def reject_rows(df, extra=""):
    return [{"kepid": r.kepid, "period": r.period, "t0": r.t0, "duration": r.duration, "depth": r.depth, "title": f"KIC {r.kepid}  P={r.period:.3f} d  SNR {r.snr:.0f}"} for r in df.itertuples()]

def view(df, name, test, mode, note):
    """One reject panel each, drawn the way that shows the reason."""
    fig, ax = grid(len(df))
    for a, r in zip(ax, df.itertuples()):
        d = series(r.kepid); P = r.period
        if mode == "phase":
            ph = ((d["t"] - r.t0) / P + 0.25) % 1 - 0.25
            edges = np.linspace(-.25, .75, 201); i = np.digitize(ph, edges) - 1
            n = np.bincount(i, minlength=201)[:200]; m = np.bincount(i, d["y"], minlength=201)[:200] / np.maximum(n, 1)
            a.plot(edges[:-1][n > 0], m[n > 0] * 1e6, ".", ms=3, color="C3"); a.set_xlabel("orbit phase", fontsize=8)
        elif mode == "oddeven":
            dt = (d["t"] - r.t0 + P / 2) % P - P / 2; num = np.round((d["t"] - r.t0) / P).astype(int)
            half = 1.5 * r.duration; edges = np.linspace(-half, half, 31)
            for par, c, lab in [(1, "C3", "odd"), (0, "C0", "even")]:
                m = (np.abs(dt) < half) & (num % 2 == par); i = np.clip(np.digitize(dt[m], edges) - 1, 0, 29)
                n = np.bincount(i, minlength=30); mean = np.bincount(i, d["y"][m], minlength=30) / np.maximum(n, 1)
                a.plot(((edges[:-1] + edges[1:]) * 12)[n > 0], mean[n > 0] * 1e6, "o-", ms=2, color=c, label=lab)
            a.legend(fontsize=7); a.set_xlabel("hours from mid dip", fontsize=8)
        elif mode == "time":
            a.plot(d["t"], d["y"] * 1e6, ".", ms=.6, color=".5")
            m = in_transit(d["t"], P, r.t0, r.duration); a.plot(d["t"][m], d["y"][m] * 1e6, ".", ms=2, color="C3")
            lim = np.percentile(np.abs(d["y"]), 99.5) * 1e6; a.set_ylim(-2.5 * lim, 1.5 * lim); a.set_xlabel("time (days)", fontsize=8)
        else:
            folded(a, r.kepid, {"period": P, "t0": r.t0, "duration": r.duration, "depth": r.depth}, series=d, color="C3"); a.set_xlabel("hours from mid dip", fontsize=8)
        a.set_title(f"KIC {r.kepid}  P={P:.3f} d  SNR {r.snr:.0f}", fontsize=9); a.set_ylabel("ppm", fontsize=8)
    fig.suptitle(f"Rejected: {test}"); fig.tight_layout()
    rep.fig(fig, name, note, SEC3)

modes = {"second dip (eclipsing pair)": "phase", "odd and even dips differ": "oddeven", "one event carries it": "time", "too few transits": "time",
         "same period comes back after cutting it out": "time", "wave at the orbit period": "phase", "matches the star's own ripple": "phase"}
shown = 0
for test in rc.index:
    g = rej[rej.why.str.contains(test, regex=False)].drop_duplicates("kepid").sort_values("snr", ascending=False).head(6)
    if len(g):
        slug = "reject_" + "".join(c if c.isalnum() else "_" for c in test).strip("_")[:30]
        view(g, slug, test, modes.get(test, "fold"), f"{len(g)} of the {int(rc[test])} strong dips rejected as '{test}'.")

# %% [markdown]
# ## How the judging works, seen two ways
# A random forest and a logistic regression were trained on development signals. Here they face exam signals.

# %%
Td, Te = D.table(), B.table()
rf = forest().fit(Td[MODEL_FEATS], Td.label); lr = logistic().fit(Td[MODEL_FEATS], Td.label)
pi = permutation_importance(rf, Te[MODEL_FEATS], Te.label, n_repeats=10, random_state=0, scoring="roc_auc", n_jobs=1)
imp = pd.Series(pi.importances_mean, MODEL_FEATS).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(imp.index, imp.values); ax.set_xlabel("drop in exam AUC when this column is shuffled")
rep.fig(fig, "importance_permutation", f"The forest leans most on '{imp.index[-1]}', then '{imp.index[-2]}' and '{imp.index[-3]}'.", SEC4)
coef = pd.Series(lr[-1].coef_[0], MODEL_FEATS).sort_values()
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(coef.index, coef.values, color=np.where(coef > 0, "C2", "C3")); ax.set_xlabel("logistic weight (left pushes toward bad, right toward planet)")
rep.fig(fig, "importance_logistic", f"The strongest push toward rejection is '{coef.index[0]}', the strongest push toward a planet '{coef.index[-1]}'.", SEC4)
fig, ax = plt.subplots(figsize=(6, 5.5))
for name, m, c in [("random forest", rf, "C0"), ("logistic regression", lr, "C1")]:
    p = m.predict_proba(Te[MODEL_FEATS])[:, 1]
    g = pd.DataFrame({"p": p, "y": Te.label}).groupby(pd.qcut(p, 6, duplicates="drop"), observed=True).mean()
    b = brier_score_loss(Te.label, p); ax.plot(g.p, g.y, "o-", color=c, label=f"{name}, Brier {b:.3f}")
    rep.result(f"EXAM Brier, {name}", round(float(b), 3))
ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("probability the model gave"); ax.set_ylabel("share that were planets"); ax.legend()
rep.fig(fig, "calibration", f"Calibration on exam signals: points on the dashed line mean a stated probability can be taken at face value (Brier error {brier_score_loss(Te.label, rf.predict_proba(Te[MODEL_FEATS])[:,1]):.3f} for the forest, lower is better).", SEC4)

# %% [markdown]
# ## What an empty result rules out
# For every planted planet there is an expected strength from its depth, the star's noise and the number of points in
# transit. A one variable curve from expected strength to "was it found" is fitted on development stars and then
# checked on exam stars. With that curve, each star with nothing listed gets a map: for each size and period, the
# chance this search would have seen it.

# %%
def injections(bench):
    inj = bench.injected.assign(kept=judge(bench.injected))
    hit = set(map(tuple, inj[inj.kept & inj.is_planted][["kepid", "k"]].to_numpy()))
    f = inj.drop_duplicates(["kepid", "k"]).copy()
    f["recovered"] = [(r.kepid, r.k) in hit for r in f.itertuples()]
    f["x"] = [float(np.log(expected_snr(r.true_period, r.true_rp, S.radius[r.kepid], S.mass[r.kepid], r.noise, r.n_points))) for r in f.itertuples()]
    return f
fd, fe = injections(D), injections(B)
fit = LogisticRegression(C=10).fit(fd[["x"]].to_numpy(), fd.recovered)
chance = lambda x: fit.predict_proba(np.asarray(x).reshape(-1, 1))[:, 1].reshape(np.shape(x))
pred = chance(fe.x.to_numpy())
g = pd.DataFrame({"p": pred, "y": fe.recovered.to_numpy()}).groupby(pd.qcut(pred, 8, duplicates="drop"), observed=True).mean()
fig, ax = plt.subplots(figsize=(6, 5.5))
ax.plot(g.p, g.y, "o-"); ax.plot([0, 1], [0, 1], "k--", lw=1); ax.set_xlabel("predicted chance of being found (fit on development)"); ax.set_ylabel("share found on exam stars")
gap = float(np.average(np.abs(g.p - g.y)))
rep.fig(fig, "completeness_check", f"The completeness curve is off by {gap:.0%} on average on unseen stars (predicted total {pred.mean():.0%}, actual {fe.recovered.mean():.0%}), so the maps below can be trusted to about that.", SEC5)
rep.result("completeness model mean gap on exam", round(gap, 3))

blank = sorted(D.empty | B.empty)
info = pd.concat([D.injected, B.injected]).drop_duplicates("kepid").set_index("kepid")[["noise", "n_points"]]
P = np.exp(np.linspace(np.log(1), np.log(60), 30)); Rp = np.exp(np.linspace(np.log(0.6), np.log(8), 30))
PP, RR = np.meshgrid(P, Rp)
maps = {k: chance(np.log(expected_snr(PP, RR, S.radius[k], S.mass[k], info.noise[k], info.n_points[k]))) for k in blank}
stack = np.array([maps[k] for k in blank])
def show(ax, z, title, vmax=1, cmap="viridis"):
    im = ax.pcolormesh(P, Rp, z, vmin=0, vmax=vmax, cmap=cmap, shading="auto"); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks([1, 3, 10, 30, 60], ["1", "3", "10", "30", "60"]); ax.set_yticks([0.6, 1, 2, 4, 8], ["0.6", "1", "2", "4", "8"])
    ax.set_xlabel("period (days)"); ax.set_ylabel("radius (Earths)"); ax.set_title(title, fontsize=10); ax.grid(False); return im
def at(p, r):
    return stack[:, np.argmin(np.abs(Rp - r)), np.argmin(np.abs(P - p))]
fig, ax = plt.subplots(figsize=(8, 5.5))
im = show(ax, stack.mean(0), "Average chance of finding a planet, stars with nothing listed"); plt.colorbar(im, label="chance found")
cs = ax.contour(P, Rp, stack.mean(0), [0.1, 0.5, 0.9], colors="w"); ax.clabel(cs, fmt="%.1f")
rep.fig(fig, "completeness_map", f"Averaged over {len(blank)} stars, a 2 Earth radii planet on a 10 day orbit would be found {at(10, 2).mean():.0%} of the time and an Earth sized one {at(10, 1).mean():.0%}.", SEC5)
rep.result("blank stars", len(blank)); rep.result("chance of finding 2 Re at 10 d", round(float(at(10, 2).mean()), 3)); rep.result("chance of finding 1 Re at 10 d", round(float(at(10, 1).mean()), 3))

order = sorted(blank, key=lambda k: maps[k].mean())
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for a, k, lab in zip(ax, [order[-3], order[len(order) // 2], order[2]], ["a quiet small star", "a typical star", "a hard star"]):
    im = show(a, maps[k], f"KIC {k}: {lab}")
fig.colorbar(im, ax=ax, label="chance found")
rep.fig(fig, "three_star_maps", "The same empty result means very different things: the dark corner of each map is where a planet could still be hiding.", SEC5)

for p0 in (3, 10, 40):
    j = np.argmin(np.abs(P - p0))
    smallest = np.array([Rp[maps[k][:, j] >= 0.9][0] if (maps[k][:, j] >= 0.9).any() else np.nan for k in blank])
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.hist(smallest[np.isfinite(smallest)], bins=np.exp(np.linspace(np.log(0.6), np.log(8), 25))); ax.set_xscale("log"); ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.set_xlabel(f"smallest radius ruled out at 90% for a {p0} day orbit (Earths)"); ax.set_ylabel("stars")
    rep.fig(fig, f"ruled_out_{p0}d", f"At {p0} days, the middle star rules out planets above {np.nanmedian(smallest):.1f} Earth radii at 90% confidence; {np.mean(~np.isfinite(smallest)):.0%} of stars rule out nothing under 8.", SEC5)
    rep.result(f"median radius ruled out at {p0} d, Earths", round(float(np.nanmedian(smallest)), 2))

from inject import a_over_rstar
geo = np.array([np.minimum(1 / a_over_rstar(PP, S.mass[k], S.radius[k]), 1) for k in blank])
expect = (geo * stack).sum(0)
fig, ax = plt.subplots(figsize=(8, 5.5))
im = show(ax, expect, "Planets this search would see if every star had one there", vmax=expect.max(), cmap="magma"); plt.colorbar(im, label="stars showing a detection")
cs = ax.contour(P, Rp, expect, [1, 3, 10], colors="w"); ax.clabel(cs, fmt="%g")
e2 = expect[np.argmin(np.abs(Rp - 2)), np.argmin(np.abs(P - 10))]
rep.fig(fig, "expected_finds", f"Only orbits lined up with us show transits. If all {len(blank)} stars had a 2 Earth radii planet at 10 days, about {e2:.0f} would be detected.", SEC5)
rep.result("expected detections if every blank star had 2 Re at 10 d", round(float(e2), 1))

# %% [markdown]
# ## The hunt
# All stars with no listed planet or candidate, with the frozen rule. The same stars flipped give the number of finds
# expected to be invented.
#
# **Added after seeing the hunt output.** The frozen rule is a model, and it claimed a star's own waves as finds. So
# each claim is also shown with the named checks it fails, and the same star and period is counted once. The exam
# numbers above are from the frozen rule alone and did not change.

# %%
hunt = pd.concat([D.real[D.real.kepid.isin(D.empty)], B.real[B.real.kepid.isin(B.empty)]], ignore_index=True)
flip = pd.concat([D.inverted, B.inverted], ignore_index=True)
hunt = add_verdict(hunt, SNR, SDE, use); hunt["claimed"] = judge(hunt)

def once(g):
    """One row per star and period: the same wave can be found again after it was cut out."""
    keep = []
    for r in g.sort_values("snr", ascending=False).itertuples():
        if not any(k.kepid == r.kepid and abs(k.period / r.period - 1) < 0.01 for k in keep):
            keep.append(r)
    out = g.loc[[k.Index for k in keep]].copy()
    out["failed"] = [", ".join(reasons(x, use)) for x in out.to_dict("records")]
    return out

flipped_claims = once(flip[np.asarray(judge(flip), bool)])
invented = len(flipped_claims)
surv = once(hunt[hunt.claimed])
surv = surv.assign(n_failed=[len(w.split(", ")) if w else 0 for w in surv.failed]).sort_values(["n_failed", "snr"], ascending=[True, False])
clean = surv[surv.n_failed == 0]
rep.result("hunt survivors passing every named check", len(clean))
rep.result("flipped claims passing every named check", int((flipped_claims.failed == "").sum()))
rep.result("hunt stars", len(blank)); rep.result("hunt strong dips", int(hunt.strong.sum())); rep.result("hunt survivors", len(surv)); rep.result("hunt survivors expected invented (flipped count)", invented)
stages = pd.Series({"best dips looked at": len(hunt), "pass the strength lines": int(hunt.strong.sum()), "claimed by the frozen rule": len(surv), "and pass every named check": len(clean), "claimed on flipped stars": invented})
fig, ax = plt.subplots(figsize=(9, 3.4))
ax.barh(stages.index, stages.values, color=["C0", "C0", "C2", "C2", "C3"]); ax.invert_yaxis(); ax.set_xscale("symlog")
for i, v in enumerate(stages.values):
    ax.text(v, i, f" {v}", va="center")
rep.fig(fig, "hunt_funnel", f"The frozen rule claims {len(surv)} signals on {len(blank)} stars with nothing listed and {invented} on the same stars flipped. {len(clean)} of the {len(surv)} also pass every named check.", SEC6)

checks = pd.DataFrame([{"KIC": r.kepid, "period (d)": round(r.period, 4), "depth (ppm)": round(r.depth * 1e6), "radius (Re)": round(r.rp_earth, 1), "SNR": round(r.snr, 1), "SDE": round(r.sde, 1),
                        "transits": int(r.n_events), "named checks failed": r.failed or "none", **cross_check({"kepid": r.kepid, "period": r.period}, S.loc[r.kepid])} for r in surv.itertuples()])
if len(checks):
    display(checks)
    checks.to_csv(OUT / "reports" / "candidates.csv", index=False)
    new = checks[~checks["listed anywhere"]]
else:
    (OUT / "reports" / "candidates.csv").write_text("none\n"); new = checks
rep.result("unconfirmed candidate signals not on any checked list", int(len(new)))
rep.result("unconfirmed candidate KIC and period", "; ".join(f"{a} at {b} d" for a, b in zip(new.get("KIC", []), new.get("period (d)", []))) or "none")
if len(checks):
    show_cols = ["KIC", "period (d)", "depth (ppm)", "SNR", "eclipsing binaries", "Kepler pipeline detections", "named checks failed"]
    fig, ax = plt.subplots(figsize=(13, 0.6 * len(checks) + 1)); ax.axis("off"); ax.grid(False)
    tb = ax.table(cellText=checks[show_cols].astype(str).apply(lambda c: c.str.replace(", ", "\n")).values, colLabels=show_cols, loc="center"); tb.auto_set_font_size(False); tb.set_fontsize(8); tb.scale(1, 2.4); tb.auto_set_column_width(range(len(show_cols)))
    rep.fig(fig, "candidate_checks", f"{len(new)} of {len(checks)} survivors are on none of the planet, TOI, KOI or eclipsing binary lists checked. They are candidate signals nobody has confirmed.", SEC6)

# %%
for n, r in enumerate(surv.head(6).itertuples(), 1):
    d = series(r.kepid); star = S.loc[r.kepid]
    fig, ax = plt.subplots(2, 2, figsize=(12, 7))
    ax[0, 0].plot(d["t"], d["y"] * 1e6, ".", ms=.6, color=".6"); m = in_transit(d["t"], r.period, r.t0, r.duration)
    ax[0, 0].plot(d["t"][m], d["y"][m] * 1e6, ".", ms=2, color="C3"); lim = np.percentile(np.abs(d["y"]), 99.5) * 1e6; ax[0, 0].set_ylim(-1.8 * lim, 1.3 * lim)
    ax[0, 0].set_title("four years, dips in red"); ax[0, 0].set_xlabel("time (days)")
    folded(ax[0, 1], r.kepid, {"period": r.period, "t0": r.t0, "duration": r.duration, "depth": r.depth}, series=d, color="C2"); ax[0, 1].set_title("folded"); ax[0, 1].set_xlabel("hours from mid dip")
    num = np.round((d["t"] - r.t0) / r.period).astype(int)
    ev = np.unique(num[m]); depths = [-np.average(d["y"][m & (num == e)], weights=d["w"][m & (num == e)]) * 1e6 for e in ev]
    ax[1, 0].plot(ev[ev % 2 == 1], np.array(depths)[ev % 2 == 1], "o", color="C3", label="odd"); ax[1, 0].plot(ev[ev % 2 == 0], np.array(depths)[ev % 2 == 0], "o", color="C0", label="even")
    ax[1, 0].axhline(r.depth * 1e6, color="k", ls="--"); ax[1, 0].legend(); ax[1, 0].set_title("depth of each dip"); ax[1, 0].set_xlabel("dip number")
    ph = ((d["t"] - r.t0) / r.period + 0.25) % 1 - 0.25; edges = np.linspace(-.25, .75, 201); i = np.digitize(ph, edges) - 1
    cnt = np.bincount(i, minlength=201)[:200]; mean = np.bincount(i, d["y"], minlength=201)[:200] / np.maximum(cnt, 1)
    ax[1, 1].plot(edges[:-1][cnt > 0], mean[cnt > 0] * 1e6, ".", color=".3"); ax[1, 1].set_title("whole orbit: look for a second dip at 0.5"); ax[1, 1].set_xlabel("orbit phase")
    for a in ax.ravel():
        a.set_ylabel("ppm")
    listed = checks.iloc[list(surv.kepid).index(r.kepid)]["listed anywhere"]
    two = float(np.sort(np.clip(depths, 0, None))[-2:].sum() / max(np.clip(depths, 0, None).sum(), 1e-9))
    rep.result(f"candidate {n}, KIC {r.kepid}: share of all dip depth in its two deepest dips", round(two, 3))
    fig.suptitle(f"Candidate signal {n}: KIC {r.kepid}, {r.period:.4f} d, {r.rp_earth:.1f} Earth radii if planet ({'listed' if listed else 'not on the checked lists'}, unconfirmed)")
    fig.tight_layout()
    rep.fig(fig, f"candidate_{n}", f"KIC {r.kepid}: {int(r.n_events)} dips of {r.depth*1e6:.0f} ppm every {r.period:.4f} days, SNR {r.snr:.1f}, odd and even differ by {r.odd_even_sigma:.1f} sigma, light centre ratio {r.centroid_ratio:.1f} (the line is 6). Named checks failed: {r.failed or 'none'}. The mission pipeline reports {checks.iloc[list(surv.kepid).index(r.kepid)]['Kepler pipeline detections']}. Nobody has confirmed it.", SEC6)

near = hunt[hunt.strong & ~hunt.claimed].drop_duplicates("kepid").sort_values("snr", ascending=False).head(9)
if len(near):
    fig, ax = grid(len(near))
    for a, r in zip(ax, near.itertuples()):
        folded(a, r.kepid, {"period": r.period, "t0": r.t0, "duration": r.duration, "depth": r.depth}, series=series(r.kepid), color="C1")
        a.set_title(f"KIC {r.kepid} P={r.period:.2f} d\n{(r.why or 'model score').split(', ')[0]}", fontsize=8); a.set_xlabel("hours", fontsize=8)
    fig.tight_layout()
    rep.fig(fig, "near_misses", f"The {len(near)} strongest dips on blank stars that did not survive, each with its first reason.", SEC6)
print("figures:", rep.count())
