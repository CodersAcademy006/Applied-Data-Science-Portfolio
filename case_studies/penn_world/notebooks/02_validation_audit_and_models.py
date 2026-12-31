# %% [markdown]
# # Penn World Table, part 2: the validation audit, baselines, tuning and experiments
#
# **The job of this notebook.** Predict a country's average yearly growth over the next five years from its situation today, and answer the main question of the study: **how much does the way we validate change the score we believe?** The same model is scored four ways, and in the next notebook the sealed exam tells us which way was honest.
#
# **Plain words first.**
# - **Origin year t**: the year the forecast is made. Features use only year t and earlier.
# - **Skill**: how much of the squared error the model removes compared with always guessing the training average. 0% is no better than the average, 10% means 10% less squared error, negative means worse than the average.
# - **Validation**: hiding part of the development rows, training on the rest, and scoring on the hidden part. The way rows are hidden is the whole story here.
# - **Leakage**: information from the test rows slipping into training. In a country-year table the rows of one country at neighbouring years share most of their target years, so a random split leaks.
#
# **The four validation schemes** (5 folds each, same model, same rows):
# 1. **Random rows**: hide a random fifth of the rows. The usual choice in public notebooks.
# 2. **Random rows with a 4-year buffer**: same, but also remove from training every row of the same country within 4 years of a hidden row (so no target window overlaps).
# 3. **Held-out countries**: hide whole countries. Tests how the model does on a country it never saw.
# 4. **Forward in time**: train on the past, test on a later block of years, leaving a gap of 5 years so windows do not overlap.
#
# **The sealed exam** is not touched here. It is origin years 2014 to 2018 (their windows end 2019 to 2023, so they include the 2020 shock), for all countries, including 20% of countries (37) that development never sees. Development origins stop at 2008, so no development window reaches into 2014 or later.

# %%
import sys, pathlib, warnings, time
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report
from nbutil import paths, say, verdict, style, BLUE, RED, GREY, GREEN, ORANGE
import pw
style(); PROJ = paths(HERE); rep = Report(PROJ)
T0 = time.time()
p = pw.build(); dev, _exam_unused, hid = pw.split(p)
del _exam_unused          # the sealed exam rows are not used in this notebook
Y = dev.g5.to_numpy()
print("dev rows", len(dev), "| dev countries", dev.countrycode.nunique(), "| hidden countries", len(hid), "| dev origin years", dev.year.min(), "to", dev.year.max())

# %% [markdown]
# ## Guesses, written before running the validation schemes
# - **G1.** For the boosted model the score ordering is random rows > held-out countries > forward in time.
# - **G2.** The 4-year buffer removes most of the inflation: the buffered score is within 0.03 of the held-out-country score.
# - **G3.** Choosing settings by random-row validation picks a more flexible model (deeper trees) than choosing by held-out countries.
# - **G4.** The boosted model beats the ridge line under random rows, but not under forward-in-time validation.
# - **G5.** Predicting growth relative to the same-year average is easier (higher skill) than predicting raw growth, because world shocks cannot be seen from a country's own features.
# - **G6.** Dropping the income-gap feature group hurts the held-out-country score more than dropping any other group.

# %% [markdown]
# ## 1. The split, drawn
# **Why:** the exam and development must not share any year of any window. A picture checks the rule.

# %%
fig, ax = plt.subplots(figsize=(11, 3.4))
ax.barh(2, pw.DEV_LAST - 1955 + 1, left=1955, color=BLUE, height=0.5); ax.barh(2, 5, left=pw.DEV_LAST + 1, color=BLUE, alpha=0.3, height=0.5)
ax.barh(1, pw.EXAM_LAST - pw.EXAM_FIRST + 1, left=pw.EXAM_FIRST, color=RED, height=0.5); ax.barh(1, 5, left=pw.EXAM_LAST + 1, color=RED, alpha=0.3, height=0.5)
ax.text(1955.5, 2, f"development origins 1955 to {pw.DEV_LAST} ({len(dev):,} rows, {dev.countrycode.nunique()} countries)", va="center", color="white", fontsize=8)
ax.text(pw.DEV_LAST + 1, 2.45, "their target windows end by 2013", fontsize=7.5, color=BLUE)
ax.text(1985, 1, f"sealed exam origins {pw.EXAM_FIRST} to {pw.EXAM_LAST}; windows end 2019 to 2023", fontsize=8, color=RED, ha="center", va="center")
ax.axvspan(pw.DEV_LAST + 6, pw.EXAM_FIRST - 0.5, color=GREY, alpha=0.25); ax.text(pw.DEV_LAST + 6.2, 1.55, "purged gap", fontsize=7.5)
ax.set_yticks([1, 2]); ax.set_yticklabels(["exam", "development"]); ax.set_xlabel("year"); ax.set_xlim(1953, 2025); ax.grid(False)
rep.result("dev rows", len(dev)); rep.result("dev countries", int(dev.countrycode.nunique())); rep.result("hidden countries", len(hid))
rep.fig(fig, "split_diagram", f"Development has {len(dev):,} rows from {dev.countrycode.nunique()} countries (origins 1955 to {pw.DEV_LAST}). {len(hid)} countries are hidden from development entirely. The faint bars are the five years each last window reaches into, which stay clear of the exam.", "1. Setup")

# %% [markdown]
# ## 2. The yardsticks: simple rules first
# **Why:** a model only means something next to simple rules. Mean: always guess the training average (skill 0 by definition). Beta line: the textbook line of growth on income gap. Persistence: next five years equal the last five. Ridge: a straight-line model on all 14 features (with the value squeezed to the 1st to 99th percentile, blanks filled with the median). Boosted trees: many small decision trees that learn curves and interactions, and handle blanks.
#
# The first table uses held-out countries and forward-in-time, the two schemes that do not leak.

# %%
MODELS = {"beta line": lambda: pw.Beta(), "persistence": lambda: pw.Persist(), "ridge": pw.ridge, "boosted": lambda: pw.boosted(iters=100)}
res = {}
for nm, fn in MODELS.items():
    for sc in ["held-out countries", "forward in time"]:
        sk, _, _ = pw.cv(dev, fn, pw.SCHEMES[sc]); res[(nm, sc)] = sk
fig, ax = plt.subplots(figsize=(9, 4.2)); w = 0.38
for i, (sc, col) in enumerate([("held-out countries", BLUE), ("forward in time", ORANGE)]):
    m = [res[(n, sc)].mean() * 100 for n in MODELS]; ax.bar(np.arange(4) + (i - 0.5) * w, m, w, color=col, label=sc)
    for j, n in enumerate(MODELS): ax.scatter([j + (i - 0.5) * w] * len(res[(n, sc)]), res[(n, sc)] * 100, color="k", s=6, zorder=3)
ax.axhline(0, color="k", lw=0.8); ax.set_xticks(range(4)); ax.set_xticklabels(MODELS); ax.set_ylabel("skill vs guessing the training mean (%)"); ax.legend(fontsize=8)
for n in MODELS:
    for sc in ["held-out countries", "forward in time"]: rep.result(f"baseline skill {n} / {sc}", float(res[(n, sc)].mean() * 100))
best = max(MODELS, key=lambda n: res[(n, "held-out countries")].mean())
rep.fig(fig, "baselines", "Skill (dots are single folds): " + "; ".join(f"{n} {res[(n,'held-out countries')].mean()*100:+.1f}% on held-out countries, {res[(n,'forward in time')].mean()*100:+.1f}% forward" for n in MODELS) + f". Best on held-out countries: {best}.", "2. Baselines")

# %% [markdown]
# ## 3. The audit: one model, four validation schemes
# **Why:** this is the heart of the study. The model and the rows are identical in every bar; only the way rows are hidden changes.

# %%
audit = {}
for mn, fn in [("ridge", pw.ridge), ("boosted", lambda: pw.boosted(iters=100))]:
    for sc, s in pw.SCHEMES.items():
        sk, oof, fold = pw.cv(dev, fn, s); audit[(mn, sc)] = (sk, oof, fold)
fig, axs = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
for ax, mn in zip(axs, ["ridge", "boosted"]):
    for i, sc in enumerate(pw.SCHEMES):
        sk = audit[(mn, sc)][0] * 100; ax.bar(i, sk.mean(), color=[BLUE, GREEN, ORANGE, GREY][i]); ax.scatter([i] * len(sk), sk, color="k", s=8, zorder=3)
        ax.text(i + 0.3, sk.max() + 0.8, f"mean {sk.mean():+.1f}", ha="center", fontsize=8)
    ax.set_xticks(range(4)); ax.set_xticklabels([s.replace(", ", ",\n") for s in pw.SCHEMES], fontsize=8); ax.set_title(mn); ax.axhline(0, color="k", lw=0.8)
axs[0].set_ylabel("skill vs guessing the training mean (%)")
for (mn, sc), v in audit.items(): rep.result(f"audit skill {mn} / {sc}", float(v[0].mean() * 100))
bb = {sc: audit[("boosted", sc)][0].mean() * 100 for sc in pw.SCHEMES}
rep.result("inflation boosted: random rows minus held-out countries (points)", float(bb["random rows"] - bb["held-out countries"]))
rep.fig(fig, "validation_audit", "Boosted trees score " + ", ".join(f"{bb[s]:+.1f}% ({s})" for s in pw.SCHEMES) + f". The random-row score is {bb['random rows'] - bb['held-out countries']:+.1f} points above the held-out-country score; the same model, the same rows.", "3. Validation audit")

# %%
rr = {}
for nm, mk in [("random rows", lambda df, s: pw.random_folds(df, seed=s)), ("random rows, 4-year buffer", lambda df, s: pw.random_folds(df, seed=s, buffer=4)), ("held-out countries", lambda df, s: pw.group_folds(df, seed=s))]:
    rr[nm] = [pw.cv(dev, lambda: pw.boosted(iters=100), lambda df, s=s: mk(df, s))[0].mean() * 100 for s in range(6)]
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.boxplot(list(rr.values()), tick_labels=[k.replace(", ", ",\n") for k in rr], patch_artist=True, boxprops=dict(facecolor="#cfe0ea"))
for i, v in enumerate(rr.values()): ax.scatter([i + 1] * len(v), v, color="k", s=8, zorder=3)
ax.set_ylabel("boosted skill (%)"); ax.axhline(0, color="k", lw=0.8)
gap_ok = min(rr["random rows"]) > max(rr["held-out countries"])
rep.result("repeat check: worst random-row seed minus best held-out seed", float(min(rr["random rows"]) - max(rr["held-out countries"])))
rep.fig(fig, "seed_repeats", f"Six different random fold assignments per scheme. Random rows range {min(rr['random rows']):+.1f}% to {max(rr['random rows']):+.1f}%; held-out countries {min(rr['held-out countries']):+.1f}% to {max(rr['held-out countries']):+.1f}%. The gap between schemes is " + ("larger than the seed noise: the worst random-row seed beats the best held-out seed." if gap_ok else "not larger than seed noise in this run.") , "3. Validation audit")

# %% [markdown]
# ## 4. Why the random split flatters: a near-copy in the training set
# **Why:** I measure the mechanism directly. For every hidden row in a random split, how many years away is the closest training row of the same country?

# %%
near = []
for tr, te in pw.random_folds(dev, seed=0):
    ytr = dev.iloc[tr].groupby("countrycode").year.apply(np.array).to_dict()
    for c, y in zip(dev.countrycode.iloc[te], dev.year.iloc[te]): near.append(np.abs(ytr[c] - y).min() if c in ytr else 99)
near = np.array(near); sh1 = (near <= 1).mean(); sh4 = (near <= 4).mean()
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.hist(np.minimum(near, 10), bins=np.arange(0.5, 11.5), color=BLUE); ax.set_xlabel("years to the nearest training row of the same country (10 = ten or more)"); ax.set_ylabel("hidden rows")
rep.result("random split: share of hidden rows with a same-country training row within 1 year %", float(sh1 * 100)); rep.result("random split: share within 4 years %", float(sh4 * 100))
rep.fig(fig, "nearest_twin_distance", f"In a random split, {sh1:.1%} of hidden rows have a training row of the same country within one year, and {sh4:.1%} within four years (windows overlap). The model can almost look the answer up.", "3. Validation audit")

# %% [markdown]
# ## 5. The leakage dial: how wide a buffer removes the inflation?
# **Why:** if overlap is the cause, widening the buffer around every hidden row should pull the score down, and it should stop falling once the windows no longer overlap (after 4 years).

# %%
dial = {}
for mn, fn in [("ridge", pw.ridge), ("boosted", lambda: pw.boosted(iters=100))]:
    dial[mn] = [pw.cv(dev, fn, lambda df, b=b: pw.random_folds(df, buffer=b or None))[0].mean() * 100 for b in range(0, 9)]
grp_b = audit[("boosted", "held-out countries")][0].mean() * 100
fig, ax = plt.subplots(figsize=(8, 4)); ax.plot(range(9), dial["boosted"], "o-", color=BLUE, label="boosted"); ax.plot(range(9), dial["ridge"], "o-", color=ORANGE, label="ridge")
ax.axhline(grp_b, color=BLUE, ls=":", label="boosted, held-out countries"); ax.axvline(4, color=RED, lw=0.8, ls="--"); ax.set_xlabel("buffer width (years around each hidden row removed from training)"); ax.set_ylabel("skill (%)"); ax.legend(fontsize=8)
rep.result("dial boosted buffer 0", float(dial["boosted"][0])); rep.result("dial boosted buffer 4", float(dial["boosted"][4])); rep.result("dial boosted buffer 8", float(dial["boosted"][8]))
rep.fig(fig, "leakage_dial", f"Boosted skill goes {dial['boosted'][0]:+.1f}% (no buffer), {dial['boosted'][1]:+.1f}% (1 year), {dial['boosted'][4]:+.1f}% (4 years), {dial['boosted'][8]:+.1f}% (8 years). {(dial['boosted'][0]-dial['boosted'][4])/(dial['boosted'][0]-dial['boosted'][8]):.0%} of the fall from no buffer to 8 years happens by 4 years, when the windows stop overlapping. A likely reason for the later fall is the shrinking training set.", "3. Validation audit")

# %%
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True, sharey=True)
for ax, sc in zip(axs, ["random rows", "held-out countries"]):
    oof = audit[("boosted", sc)][1]; m = ~np.isnan(oof)
    ax.hexbin(oof[m] * 100, Y[m] * 100, gridsize=45, cmap="Blues", mincnt=1, extent=(-4, 8, -10, 12)); ax.plot([-4, 8], [-4, 8], "k", lw=0.7)
    ax.set_title(f"{sc}: skill {audit[('boosted', sc)][0].mean()*100:+.1f}%"); ax.set_xlabel("predicted growth (% a year)")
axs[0].set_ylabel("actual growth (% a year)")
rep.fig(fig, "predicted_vs_actual_two_schemes", "Predicted against actual five-year growth for the same boosted model: left, scored by random rows; right, by held-out countries. Left hugs the diagonal more tightly: " + f"correlation {np.corrcoef(audit[('boosted','random rows')][1], Y)[0,1]:.2f} against {np.corrcoef(audit[('boosted','held-out countries')][1], Y)[0,1]:.2f}.", "3. Validation audit")

# %% [markdown]
# ## 6. Tuning: does the validation scheme change which settings win?
# **Why:** model settings (tree depth, minimum rows per leaf) are chosen by validation. A leaky scheme rewards models that memorise a country's history, so it may pick the wrong settings. I score a small grid under two schemes, pick the winner under each, then re-score both winners with an independent held-out-country split (a different random seed).

# %%
grid = [(dp, lf) for dp in (2, 3, 5, 8) for lf in (10, 40, 150)]
sc_tune = {}
for name, s in [("random rows", lambda df: pw.random_folds(df, seed=0)), ("held-out countries", lambda df: pw.group_folds(df, seed=0))]:
    sc_tune[name] = {g: pw.cv(dev, lambda g=g: pw.boosted(max_depth=g[0], leaf=g[1], iters=100), s)[0].mean() * 100 for g in grid}
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8)); picks = {}
for ax, (name, t) in zip(axs, sc_tune.items()):
    M = np.array([[t[(dp, lf)] for lf in (10, 40, 150)] for dp in (2, 3, 5, 8)]); ax.imshow(M, cmap="Blues", aspect="auto"); ax.grid(False)
    ax.set_xticks(range(3)); ax.set_xticklabels([10, 40, 150]); ax.set_yticks(range(4)); ax.set_yticklabels([2, 3, 5, 8]); ax.set_xlabel("minimum rows per leaf"); ax.set_ylabel("tree depth"); ax.set_title(name)
    for i in range(4):
        for j in range(3): ax.text(j, i, f"{M[i,j]:.1f}", ha="center", va="center", fontsize=8, color="white" if M[i, j] > M.mean() else "black")
    picks[name] = max(t, key=t.get)
rep.result("tuning pick random rows depth", picks["random rows"][0]); rep.result("tuning pick random rows leaf", picks["random rows"][1])
rep.result("tuning pick held-out countries depth", picks["held-out countries"][0]); rep.result("tuning pick held-out countries leaf", picks["held-out countries"][1])
rep.fig(fig, "tuning_grids", f"Boosted skill (%) for 12 settings under each scheme. Random rows picks depth {picks['random rows'][0]} with at least {picks['random rows'][1]} rows per leaf; held-out countries picks depth {picks['held-out countries'][0]} with at least {picks['held-out countries'][1]}.", "4. Tuning")

# %%
chk = {}
for name, g in picks.items():
    chk[name] = (pw.cv(dev, lambda g=g: pw.boosted(max_depth=g[0], leaf=g[1], iters=100), lambda df: pw.group_folds(df, seed=11))[0].mean() * 100,
                 pw.cv(dev, lambda g=g: pw.boosted(max_depth=g[0], leaf=g[1], iters=100), pw.forward_folds)[0].mean() * 100)
fig, ax = plt.subplots(figsize=(7, 4)); w = 0.38
for i, (name, col) in enumerate([("random rows", BLUE), ("held-out countries", GREEN)]):
    ax.bar(np.arange(2) + (i - 0.5) * w, chk[name], w, color=col, label=f"settings picked by {name} (depth {picks[name][0]}, leaf {picks[name][1]})")
ax.set_xticks(range(2)); ax.set_xticklabels(["new split of held-out countries", "forward in time"]); ax.set_ylabel("skill (%)"); ax.axhline(0, color="k", lw=0.8); ax.legend(fontsize=7.5)
for name in chk: rep.result(f"re-score of {name} pick: held-out", float(chk[name][0])); rep.result(f"re-score of {name} pick: forward", float(chk[name][1]))
rep.fig(fig, "tuning_rescored", f"Re-scoring the two winners on splits that did not pick them: on held-out countries the random-row pick gets {chk['random rows'][0]:+.1f}% and the held-out pick {chk['held-out countries'][0]:+.1f}%; forward in time {chk['random rows'][1]:+.1f}% and {chk['held-out countries'][1]:+.1f}%.", "4. Tuning")

# %% [markdown]
# ## 7. Experiments
# **Why:** after the validation question, a few questions on the model itself.

# %%
FINAL_CFG = picks["held-out countries"]
fin = lambda: pw.boosted(max_depth=FINAL_CFG[0], leaf=FINAL_CFG[1], iters=100)
cs = np.array(sorted(dev.countrycode.unique())); lc = {}
rng = np.random.default_rng(0)
for n in [10, 20, 40, 80, 118]:
    sk_b, sk_r = [], []
    for rep_i in range(3):
        sub = rng.choice(cs, n, replace=False)
        for tr, te in pw.group_folds(dev, seed=rep_i):
            tr = tr[dev.countrycode.iloc[tr].isin(sub).to_numpy()]
            for fn, acc in [(fin, sk_b), (pw.ridge, sk_r)]:
                m = fn().fit(dev[pw.FEATS].iloc[tr], Y[tr]); acc.append(pw.skill(Y[te], m.predict(dev[pw.FEATS].iloc[te]), Y[tr].mean()))
    lc[n] = (np.mean(sk_b) * 100, np.mean(sk_r) * 100)
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.plot(list(lc), [v[0] for v in lc.values()], "o-", color=BLUE, label="boosted"); ax.plot(list(lc), [v[1] for v in lc.values()], "o-", color=ORANGE, label="ridge")
ax.set_xlabel("number of countries in the training set"); ax.set_ylabel("skill on held-out countries (%)"); ax.legend(); ax.axhline(0, color="k", lw=0.8)
rep.fig(fig, "learning_curve", f"With 10 training countries boosted scores {lc[10][0]:+.1f}% and ridge {lc[10][1]:+.1f}%; with 118 countries boosted reaches {lc[118][0]:+.1f}% and ridge {lc[118][1]:+.1f}%. The boosted model still gains from more countries, which says each country adds new information.", "5. Experiments")

# %%
ab = {}
for gname, cols in pw.GROUPS.items():
    keep = [f for f in pw.FEATS if f not in cols]
    ab[gname] = pw.cv(dev, fin, lambda df: pw.group_folds(df, seed=0), feats=keep)[0].mean() * 100
full = pw.cv(dev, fin, lambda df: pw.group_folds(df, seed=0))[0].mean() * 100
rep.result("final boosted skill, held-out countries (5 folds)", float(full))
ab_s = pd.Series(ab).sort_values(); drop = full - ab_s
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.barh(drop.index[::-1], drop.values[::-1], color=BLUE); ax.set_xlabel("skill lost when the group is removed (points)")
for g_, v in drop.items(): rep.result(f"ablation drop {g_}", float(v))
rep.fig(fig, "feature_group_ablation", f"Removing a feature group from the boosted model (held-out countries, full model {full:+.1f}%): " + ", ".join(f"{g_} {v:+.2f}" for g_, v in drop.sort_values(ascending=False).items()) + " points lost. Most important group: " + drop.idxmax() + ".", "5. Experiments")

# %%
oofg = audit[("boosted", "held-out countries")][1]; dev2 = dev.assign(res=Y - oofg, pr=oofg)
byyr = dev2.groupby("year").agg(res=("res", "mean"), act=("g5", "mean"), pr=("pr", "mean"))
fig, ax = plt.subplots(figsize=(9, 4)); ax.plot(byyr.index, byyr.act * 100, color=BLUE, label="actual average"); ax.plot(byyr.index, byyr.pr * 100, color=ORANGE, label="predicted average (held-out countries)")
ax.set_xlabel("origin year"); ax.set_ylabel("five-year growth (% a year)"); ax.legend(fontsize=8)
cc_ = np.corrcoef(byyr.act, byyr.pr)[0, 1]; rep.result("corr of yearly average actual vs predicted", float(cc_))
rep.fig(fig, "yearly_average_miss", f"The model's yearly average prediction follows the actual yearly average with correlation {cc_:.2f}. The largest yearly miss is {byyr.res.abs().max()*100:.1f} points a year at origin {int(byyr.res.abs().idxmax())}: common shocks of that size are not visible in a country's own features.", "5. Experiments")

# %%
yr_mean = dev.groupby("year").g5.transform("mean"); Yrel = (dev.g5 - yr_mean).to_numpy()
rel_d = dev.assign(g5=Yrel)
raw_sk = pw.cv(dev, fin, lambda df: pw.group_folds(df, seed=0))[0].mean() * 100
rel_sk = pw.cv(rel_d, fin, lambda df: pw.group_folds(df, seed=0))[0].mean() * 100
rel_r = pw.cv(rel_d, pw.ridge, lambda df: pw.group_folds(df, seed=0))[0].mean() * 100; raw_r = pw.cv(dev, pw.ridge, lambda df: pw.group_folds(df, seed=0))[0].mean() * 100
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.bar(np.arange(2) - 0.2, [raw_sk, rel_sk], 0.4, color=BLUE, label="boosted"); ax.bar(np.arange(2) + 0.2, [raw_r, rel_r], 0.4, color=ORANGE, label="ridge")
ax.set_xticks(range(2)); ax.set_xticklabels(["growth (raw)", "growth minus same-year average"]); ax.set_ylabel("skill, held-out countries (%)"); ax.legend(fontsize=8)
rep.result("skill raw target boosted", float(raw_sk)); rep.result("skill year-demeaned target boosted", float(rel_sk))
rep.fig(fig, "relative_target", f"Predicting growth minus that year's average across countries {'lifts' if rel_sk > raw_sk else 'lowers'} boosted skill from {raw_sk:+.1f}% to {rel_sk:+.1f}%, and ridge goes from {raw_r:+.1f}% to {rel_r:+.1f}%. The year average itself is a forecast of the world, which a country-level model cannot make. (The year average uses future data, so this is a diagnostic only.)", "5. Experiments")

# %%
inc = pd.qcut(dev.rel, 4, labels=["poorest quarter", "second", "third", "richest quarter"])
fig, ax = plt.subplots(figsize=(8, 4)); w = 0.38
for i, (mn, col) in enumerate([("ridge", ORANGE), ("boosted", BLUE)]):
    o = audit[(mn, "held-out countries")][1]; v = [pw.skill(Y[(inc == k).to_numpy()], o[(inc == k).to_numpy()], Y.mean()) * 100 for k in inc.cat.categories]
    ax.bar(np.arange(4) + (i - 0.5) * w, v, w, color=col, label=mn)
    for j, k in enumerate(inc.cat.categories): rep.result(f"held-out skill {mn} / {k}", float(v[j]))
ax.set_xticks(range(4)); ax.set_xticklabels(inc.cat.categories); ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("skill (%), held-out countries"); ax.legend(fontsize=8); ax.set_xlabel("income at the origin year")
rep.fig(fig, "skill_by_income", "Skill by the country's income at the origin year, held-out countries (vs the overall development mean): " + ", ".join(f"{k} {pw.skill(Y[(inc == k).to_numpy()], audit[('boosted','held-out countries')][1][(inc == k).to_numpy()], Y.mean())*100:+.1f}%" for k in inc.cat.categories) + " for boosted.", "5. Experiments")

# %%
Xs = pw.ridge().fit(dev[pw.FEATS], Y); lin = Xs[-1]; names = list(pw.FEATS) + [f"{f} missing" for f in pw.FEATS if dev[f].isna().any()]
co = pd.Series(lin.coef_[: len(pw.FEATS)] * 100, index=[pw.NAMES[f] for f in pw.FEATS]).sort_values()
fig, ax = plt.subplots(figsize=(8, 4.8)); ax.barh(co.index, co.values, color=[RED if v < 0 else BLUE for v in co.values]); ax.set_xlabel("ridge coefficient on standardized feature (growth points per year per sd)")
rel_c = co[pw.NAMES["rel"]]; rep.result("ridge coef income gap", float(rel_c))
rep.fig(fig, "ridge_coefficients", f"Ridge line fitted on all development rows. The income gap has coefficient {rel_c:+.2f}: " + ("poorer countries are forecast to grow faster, the convergence sign" if rel_c < 0 else "the sign is not the convergence sign") + f". Largest in size: {co.abs().idxmax()} ({co[co.abs().idxmax()]:+.2f}).", "5. Experiments")

# %%
fb = {}
for mn, fn in [("beta line", pw.Beta), ("ridge", pw.ridge), ("boosted", fin)]:
    _, oof, fold = pw.cv(dev, fn, pw.forward_folds)
    fb[mn] = [pw.skill(Y[fold == i], oof[fold == i], Y[dev.year.to_numpy() <= a - 6].mean()) * 100 for i, (a, b) in enumerate(pw.FWD_BLOCKS)]
fig, ax = plt.subplots(figsize=(8.5, 4)); w = 0.27
for i, (mn, col) in enumerate(zip(fb, [GREY, ORANGE, BLUE])): ax.bar(np.arange(4) + (i - 1) * w, fb[mn], w, color=col, label=mn)
ax.set_xticks(range(4)); ax.set_xticklabels([f"{a}-{b}" for a, b in pw.FWD_BLOCKS]); ax.axhline(0, color="k", lw=0.8); ax.set_ylabel("skill vs past mean (%)"); ax.set_xlabel("test block of origin years"); ax.legend(fontsize=8)
for mn in fb:
    for i, (a, b) in enumerate(pw.FWD_BLOCKS): rep.result(f"forward block {a}-{b} {mn}", float(fb[mn][i]))
rep.fig(fig, "forward_blocks", "Forward-in-time skill per test block: " + "; ".join(f"{a}-{b}: boosted {fb['boosted'][i]:+.1f}%, ridge {fb['ridge'][i]:+.1f}%, beta line {fb['beta line'][i]:+.1f}%" for i, (a, b) in enumerate(pw.FWD_BLOCKS)) + ". Some blocks fall below zero, because the average growth level shifts between eras.", "5. Experiments")

# %% [markdown]
# ## 8. The final choice, fixed before the exam
# **Why:** the exam model must be picked on development data alone. The rule, fixed now: among ridge and boosted, take the one with the higher mean of the held-out-country skill and the forward-in-time skill; use the tuning winner from held-out countries for the boosted settings.

# %%
sel = {mn: (audit[(mn, "held-out countries")][0].mean() + audit[(mn, "forward in time")][0].mean()) / 2 * 100 for mn in ["ridge", "boosted"]}
winner = max(sel, key=sel.get)
rep.result("final model", winner); rep.result("final boosted depth", int(FINAL_CFG[0])); rep.result("final boosted leaf", int(FINAL_CFG[1]))
rep.result("selection score ridge", float(sel["ridge"])); rep.result("selection score boosted", float(sel["boosted"]))
say(f"**Final model for the exam: {winner}** (selection score: ridge {sel['ridge']:+.2f}, boosted {sel['boosted']:+.2f}). Boosted settings from held-out-country tuning: depth {FINAL_CFG[0]}, at least {FINAL_CFG[1]} rows per leaf. Both models go to the exam so the reader sees the comparison; the rule picks which one is called the headline model.")

# %% [markdown]
# ## 9. Verdicts on the six guesses

# %%
bs = {sc: audit[("boosted", sc)][0].mean() for sc in pw.SCHEMES}; rs = {sc: audit[("ridge", sc)][0].mean() for sc in pw.SCHEMES}
V = [("G1", bs["random rows"] > bs["held-out countries"] > bs["forward in time"], f"boosted: random {bs['random rows']*100:+.1f}%, held-out countries {bs['held-out countries']*100:+.1f}%, forward {bs['forward in time']*100:+.1f}%."),
     ("G2", abs(bs["random rows, 4-year buffer"] - bs["held-out countries"]) < 0.03, f"buffered {bs['random rows, 4-year buffer']*100:+.1f}% vs held-out countries {bs['held-out countries']*100:+.1f}% (gap {abs(bs['random rows, 4-year buffer'] - bs['held-out countries'])*100:.1f} points)."),
     ("G3", picks["random rows"][0] > picks["held-out countries"][0] or picks["random rows"][1] < picks["held-out countries"][1], f"random rows picked depth {picks['random rows'][0]}, leaf {picks['random rows'][1]}; held-out countries picked depth {picks['held-out countries'][0]}, leaf {picks['held-out countries'][1]}."),
     ("G4", bs["random rows"] > rs["random rows"] and bs["forward in time"] <= rs["forward in time"], f"random rows: boosted {bs['random rows']*100:+.1f}% vs ridge {rs['random rows']*100:+.1f}%; forward: boosted {bs['forward in time']*100:+.1f}% vs ridge {rs['forward in time']*100:+.1f}%."),
     ("G5", rel_sk > raw_sk, f"boosted skill {raw_sk:+.1f}% raw vs {rel_sk:+.1f}% relative to the year average."),
     ("G6", drop.idxmax() == "income", f"largest loss when removing '{drop.idxmax()}' ({drop.max():.2f} points); 'income' loses {drop['income']:.2f}.")]
fig, ax = plt.subplots(figsize=(10, 3)); ax.axis("off")
t = ax.table(cellText=[[g, "RIGHT" if ok else "WRONG", w] for g, ok, w in V], colLabels=["guess", "verdict", "evidence"], colWidths=[0.07, 0.1, 0.83], loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8); t.scale(1, 1.6)
for g, ok, w in V: rep.result(f"verdict {g}", "RIGHT" if ok else "WRONG")
rep.fig(fig, "guess_verdicts_nb2", f"{sum(ok for _, ok, _ in V)} of {len(V)} guesses were right: " + ", ".join(f"{g} {'right' if ok else 'wrong'}" for g, ok, _ in V) + ".", "6. Verdicts")
for g, ok, w in V: say(f"**{g}: {'RIGHT' if ok else 'WRONG'}.** {w}")
print("notebook seconds", round(time.time() - T0))
