# %% [markdown]
# # SMS spam, part 2: the cost of being wrong
#
# A filter makes two kinds of mistakes and they do not cost the same. In this study a **missed spam** (junk in the inbox) costs **1 unit** and a **blocked real message** costs **10 units**. The 10 is my assumption; the figures here also show 1, 3, 30 and 100.
#
# What this notebook does, in order:
# 1. Price the dumb answers (deliver everything, block everything, one-line rules).
# 2. Compare a random split with a split by near-copy cluster, to see how much a random split flatters models.
# 3. Line up four models with 5-fold cross-validation (CV) grouped by cluster: **naive Bayes** (word counts, TF-IDF weights), **logistic regression** on words, logistic regression on letter groups, and a **small boosted-tree model** on words plus ten handmade counts.
# 4. Draw cost curves for several prices and choose the flag threshold from practice data only.
# 5. Check what happens at other spam shares, with fewer training messages, without slang, and with a tiny readable model.
# 6. Tune a little (small grids), and measure speed and size.
#
# The locked exam (20% of clusters) is cut off in the first code cell and never touched here.
#
# Glossary: **TF-IDF** = a word count that is scaled down for words that appear everywhere. **Naive Bayes** = adds up, word by word, how much more common each word is in spam. **Logistic regression** = a weighted sum of word scores squeezed into a 0 to 1 spam score. **Boosted trees** = many small decision trees, each fixing the mistakes of the last. **Catch rate** = share of spam flagged. **False-block rate** = share of real messages flagged. **Threshold** = the spam score above which a message is blocked. **OOF** = out of fold: each message is scored by a model that never saw its cluster.

# %%
import sys, pathlib, warnings, time, pickle
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, chi2
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, wilson, Results, NJOBS
import models as M
from models import C_BLOCK, C_MISS, RATIOS
from data import load, split_exam, folds, prep, pct, SEED
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
HAM, SPAM = "#5c7c8a", "#c0504d"
COL = {"Naive Bayes": "#4c78a8", "Logistic regression": "#f58518", "Logistic regression (letters)": "#54a24b", "Boosted trees": "#b279a2"}
d = load(); dev_i, _exam_never_used = split_exam(d); dv = d.iloc[dev_i].reset_index(drop=True); del _exam_never_used
X, y = dv.text, dv.y.values
F = folds(dv, 5)
zoo = M.zoo(NJOBS)
print("smoke run" if SMOKE else "full run", "| practice rows", len(dv), "| spam", int(y.sum()))

# %% [markdown]
# ## 1. Price the dumb answers first
# **Guess:** with a 10-to-1 price, delivering everything is cheap (spam is only about 13% of messages), and a one-line rule already beats it by a wide margin.

# %%
nospam = 1000 * C_MISS * y.mean(); allspam = 1000 * C_BLOCK * (1 - y.mean())
H = pd.DataFrame(M.Handmade().transform(X).toarray(), columns=M.Handmade.names)
rule_long = (H["long numbers"] > 0).values
tp, fp, fn, tn = M.confusion(y, rule_long.astype(float), .5); rule_cost = 1000 * (C_BLOCK * fp + C_MISS * fn) / len(y)
costs = {"block nothing": nospam, "block everything": allspam, "one rule: has a long number": rule_cost}
R["cost per 1,000: block nothing"] = nospam; R["cost per 1,000: block everything"] = allspam; R["cost per 1,000: long-number rule"] = rule_cost
fig, ax = plt.subplots(figsize=(7.5, 3.4)); ax.barh(list(costs), list(costs.values()), color=["#8a8a8a", "#8a8a8a", SPAM]); ax.invert_yaxis(); ax.set_xscale("log"); ax.set_xlabel("cost per 1,000 messages (log scale; lower is better)")
for i, v in enumerate(costs.values()): ax.text(v * 1.05, i, f"{v:.0f}", va="center")
rep.fig(fig, "dumb_costs", f"Cost per 1,000 messages on practice data: block nothing {nospam:.0f}, block everything {allspam:.0f}, one long-number rule {rule_cost:.0f}. Any model has to beat {min(costs.values()):.0f}.", "1. Dumb answers")
verdict("a one-line rule beats 'deliver everything'", rule_cost < nospam, f"{rule_cost:.0f} against {nospam:.0f} per 1,000 messages.")

# %% [markdown]
# ## 2. Does a random split flatter the models?
# **Guess:** yes, because near copies cross the split; the gap shows up in the catch rate at a very small false-block rate.

# %%
BUD = .005
rnd = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y))
P, A, Pr = {}, {}, {}
with stage("oof grouped and random", 600):
    for k, m in zoo.items():
        P[k], A[k] = M.oof(m, X, y, F); Pr[k], _ = M.oof(m, X, y, rnd)
cg = {k: M.catch_at_budget(y, P[k], BUD)[0] for k in zoo}; cr = {k: M.catch_at_budget(y, Pr[k], BUD)[0] for k in zoo}
fig, ax = plt.subplots(figsize=(8.5, 4)); xx = np.arange(len(zoo)); w = .38
ax.bar(xx - w/2, list(cr.values()), w, color="#9aa5ab", label="random folds"); ax.bar(xx + w/2, list(cg.values()), w, color="#2f4858", label="folds grouped by cluster")
ax.set_xticks(xx); ax.set_xticklabels([k.replace(" (", "\n(") for k in zoo], fontsize=8); ax.set_ylabel(f"spam caught at {pct(BUD)} false blocks"); ax.set_ylim(.6, 1.0); ax.legend()
gap = np.mean([cr[k] - cg[k] for k in zoo])
R["catch at 0.5% false blocks, grouped"] = {k: float(v) for k, v in cg.items()}; R["catch at 0.5% false blocks, random"] = {k: float(v) for k, v in cr.items()}; R["random-fold flattering (mean gap)"] = float(gap)
rep.fig(fig, "random_vs_grouped", f"Random folds report a catch rate {100*gap:.1f} points higher on average than folds grouped by cluster (at {pct(BUD)} false blocks). The grouped number is the honest one, so the rest of the study uses it.", "2. Validation scheme")
verdict("random folds flatter the models by at least 1 point", gap > .01, f"mean gap {100*gap:+.1f} points; per model: " + ", ".join(f"{k} {100*(cr[k]-cg[k]):+.1f}" for k in zoo) + ".")

# %%
fig, ax = plt.subplots(figsize=(8, 4))
for i, k in enumerate(zoo):
    ax.scatter(np.full(len(A[k]), i) + np.linspace(-.12, .12, len(A[k])), A[k], color=COL[k], s=40); ax.hlines(A[k].mean(), i - .25, i + .25, color="k")
ax.set_xticks(range(len(zoo))); ax.set_xticklabels([k.replace(" (", "\n(") for k in zoo], fontsize=8); ax.set_ylabel("AUC on each held-out fold")
R["AUC by fold"] = {k: [float(a) for a in A[k]] for k in zoo}
spread = max(A[k].max() - A[k].min() for k in zoo)
rep.fig(fig, "fold_auc", f"AUC of every model on each of the five folds (black line = mean). Mean AUC: " + ", ".join(f"{k} {A[k].mean():.3f}" for k in zoo) + f". The widest spread inside one model is {spread:.3f}.", "2. Validation scheme")

# %% [markdown]
# ## 3. Model line-up on grouped folds

# %%
fig, ax = plt.subplots(figsize=(7.5, 5))
for k in zoo:
    f_, t_, _ = roc_curve(y, P[k]); ax.plot(np.clip(f_, 5e-4, 1), t_, color=COL[k], lw=2, label=k)
ax.set_xscale("log"); ax.set_xlim(5e-4, 1); ax.set_ylim(.5, 1.01); ax.set_xlabel("false-block rate (real messages flagged, log scale)"); ax.set_ylabel("catch rate (spam flagged)"); ax.legend(loc="lower right", fontsize=8)
ax.axvline(BUD, color="#aaa", ls="--")
R["practice AUC (pooled OOF)"] = {k: float(roc_auc_score(y, P[k])) for k in zoo}
best_c = max(cg, key=cg.get)
rep.fig(fig, "roc_log", f"Catch rate against false-block rate, with the false-block axis on a log scale because the interesting part is below 1%. At {pct(BUD)} false blocks the best is {best_c} at {pct(cg[best_c])}; the worst is {min(cg, key=cg.get)} at {pct(min(cg.values()))}.", "3. Model line-up")

# %%
fig, ax = plt.subplots(figsize=(7, 4.8))
for k in zoo:
    pr_, rc_, _ = precision_recall_curve(y, P[k]); ax.plot(rc_, pr_, color=COL[k], lw=2, label=f"{k} (AP {average_precision_score(y, P[k]):.3f})")
ax.set_xlabel("recall (share of spam caught)"); ax.set_ylabel("precision (share of flagged that are spam)"); ax.set_ylim(.5, 1.01); ax.legend(fontsize=7, loc="lower left")
R["practice average precision"] = {k: float(average_precision_score(y, P[k])) for k in zoo}
rep.fig(fig, "pr_curves", "Precision against recall for each model. Average precision (AP) in the legend; it is 1.0 for a perfect filter and equals the spam share for a coin flip.", "3. Model line-up")

# %%
buds = [.001, .005, .01, .02]
tab = pd.DataFrame({k: [M.catch_at_budget(y, P[k], b)[0] for b in buds] for k in zoo}, index=[pct(b) for b in buds])
fig, ax = plt.subplots(figsize=(9, 4)); w = .2
for j, k in enumerate(zoo): ax.bar(np.arange(len(buds)) + (j - 1.5) * w, tab[k], w, color=COL[k], label=k)
ax.set_xticks(range(len(buds))); ax.set_xticklabels([f"{b} false blocks" for b in tab.index]); ax.set_ylim(.5, 1.0); ax.set_ylabel("spam caught"); ax.legend(fontsize=7, ncol=2, loc="lower right")
R["catch by false-block budget"] = {k: [float(v) for v in tab[k]] for k in zoo}
rep.fig(fig, "catch_by_budget", f"Spam caught when real messages may be blocked at most 0.1%, 0.5%, 1% or 2% of the time. At 0.1% the models range from {pct(tab.iloc[0].min())} to {pct(tab.iloc[0].max())}; at 2% from {pct(tab.iloc[-1].min())} to {pct(tab.iloc[-1].max())}.", "3. Model line-up")

# %%
fig, axs = plt.subplots(2, 2, figsize=(9.5, 6), sharex=True, sharey=True)
for ax, k in zip(axs.ravel(), zoo):
    ax.hist(P[k][y == 0], bins=30, range=(0, 1), color=HAM, alpha=.7, label="real"); ax.hist(P[k][y == 1], bins=30, range=(0, 1), color=SPAM, alpha=.7, label="spam"); ax.set_yscale("log"); ax.set_title(k, fontsize=9)
axs[0, 0].legend(); axs[1, 0].set_xlabel("spam score"); axs[1, 1].set_xlabel("spam score"); axs[0, 0].set_ylabel("messages (log scale)")
mid = {k: float(((P[k] > .2) & (P[k] < .8)).mean()) for k in zoo}
rep.fig(fig, "score_histograms", f"Score histograms on a log axis. Share of messages scored between 0.2 and 0.8 (the unsure zone): " + ", ".join(f"{k} {pct(v)}" for k, v in mid.items()) + ".", "3. Model line-up")

# %% [markdown]
# ## 4. The cost curve and the choice of threshold
# For every threshold I count the missed spam and the blocked real messages, multiply by their prices, and scale to 1,000 messages. The threshold with the lowest cost on out-of-fold scores becomes the model's flag threshold. These thresholds are chosen on practice data only and are carried unchanged to the exam.

# %%
ts = np.linspace(0, 1, 401)
def curve(p, r): return np.array([M.cost_per_1000(y, p, t, c_block=r) for t in ts])
fig, ax = plt.subplots(figsize=(8, 4.4))
for k in zoo: ax.plot(ts, curve(P[k], 10), color=COL[k], lw=2, label=k)
ax.set_ylim(0, 60); ax.set_xlabel("flag threshold (block when score is at least this)"); ax.set_ylabel("cost per 1,000 messages (a block costs 10, a miss 1)"); ax.legend(fontsize=8)
best = {k: M.best_threshold(y, P[k], C_BLOCK) for k in zoo}
R["chosen threshold at 10-to-1"] = {k: float(v[0]) for k, v in best.items()}; R["practice cost at chosen threshold"] = {k: float(v[1]) for k, v in best.items()}
main = min(best, key=lambda k: best[k][1]); R["main model"] = main
rep.fig(fig, "cost_curves", f"Cost against threshold at a 10-to-1 price (y axis cut at 60). Lowest costs per 1,000: " + ", ".join(f"{k} {best[k][1]:.1f} at {best[k][0]:.2f}" for k in zoo) + f". Main model: {main}.", "4. Cost and threshold")

# %%
tab = pd.DataFrame({k: [M.best_threshold(y, P[k], r)[1] for r in RATIOS] for k in zoo}, index=RATIOS)
thr = pd.DataFrame({k: [M.best_threshold(y, P[k], r)[0] for r in RATIOS] for k in zoo}, index=RATIOS)
fig, axs = plt.subplots(1, 2, figsize=(11, 4))
for k in zoo: axs[0].plot(RATIOS, tab[k], "o-", color=COL[k], label=k); axs[1].plot(RATIOS, thr[k], "o-", color=COL[k])
axs[0].set_xscale("log"); axs[0].set_xlabel("price of blocking a real message (a miss costs 1)"); axs[0].set_ylabel("lowest cost per 1,000 messages"); axs[0].legend(fontsize=7)
axs[1].set_xscale("log"); axs[1].set_xlabel("price of blocking a real message (a miss costs 1)"); axs[1].set_ylabel("best flag threshold")
R["lowest cost by price ratio"] = {k: [float(v) for v in tab[k]] for k in zoo}; R["best threshold by price ratio"] = {k: [float(v) for v in thr[k]] for k in zoo}
rep.fig(fig, "price_ratios", f"As blocking a real message gets pricier (1 to 100 times a miss), the best threshold of {main} moves from {thr[main].iloc[0]:.2f} to {thr[main].iloc[-1]:.2f} and its lowest cost from {tab[main].iloc[0]:.1f} to {tab[main].iloc[-1]:.1f} per 1,000.", "4. Cost and threshold")

# %%
fig, axs = plt.subplots(1, 4, figsize=(13, 3.2))
for ax, k in zip(axs, zoo):
    tp, fp, fn, tn = M.confusion(y, P[k], best[k][0]); mat = np.array([[tn, fp], [fn, tp]])
    ax.imshow(mat, cmap="Blues"); ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["delivered", "blocked"]); ax.set_yticklabels(["real", "spam"]); ax.set_title(k, fontsize=8)
    for i in range(2):
        for j in range(2): ax.text(j, i, mat[i, j], ha="center", va="center", color="white" if mat[i, j] > mat.max() / 2 else "black")
R["practice confusion at chosen threshold"] = {k: [int(v) for v in M.confusion(y, P[k], best[k][0])] for k in zoo}
rep.fig(fig, "confusions", "Counts at each model's own chosen threshold on practice data (rows: truth, columns: what the filter did). Order of the counts saved in results.json is caught, blocked real, missed, passed real.", "4. Cost and threshold")

# %% [markdown]
# ## 5. What if spam is a different share of the traffic?
# The file has about 13% spam. A real inbox can have 1% or 50%. The catch rate and false-block rate do not change with the mix, but the share of flagged messages that really are spam (the **precision**) does.

# %%
shares = [.5, .13, .05, .01, .001]
fig, ax = plt.subplots(figsize=(8, 4.4)); prec = {}
for k in zoo:
    tp, fp, fn, tn = M.confusion(y, P[k], best[k][0]); rc, br = tp / (tp + fn), fp / (fp + tn)
    prec[k] = [M.precision_at_share(rc, br, s) for s in shares]; ax.plot(range(len(shares)), prec[k], "o-", color=COL[k], label=k)
ax.set_xticks(range(len(shares))); ax.set_xticklabels([pct(s, 1) for s in shares]); ax.set_xlabel("spam share of all messages (reweighted, not measured)"); ax.set_ylabel("precision of the flagged pile"); ax.legend(fontsize=7)
R["precision at spam share 1%"] = {k: float(v[3]) for k, v in prec.items()}
rep.fig(fig, "realistic_mix", f"At the file's 13% spam share the main model flags a pile that is {pct(prec[main][1])} spam; at 1% spam it falls to {pct(prec[main][3])}, because the same false-block rate hits a bigger crowd of real messages. These are re-weighted numbers, not measured on a 1% inbox.", "5. Other spam shares")

# %% [markdown]
# ## 6. Ablations: which parts of the text does the model need?
# Base: logistic regression on word 1-2 grams. I change one thing at a time and measure the spam caught at 0.5% false blocks on grouped folds, plus AUC.

# %%
def variant(**kw):
    return make_pipeline(TfidfVectorizer(sublinear_tf=True, **kw), LogisticRegression(C=10, max_iter=1000, solver="liblinear"))
variants = {
    "base: words 1-2, number shapes": M.lr_words(),
    "single words only": M.lr_words(ngram=(1, 1)),
    "no number shapes (raw digits)": variant(preprocessor=M.prep_raw, ngram_range=(1, 2), min_df=2),
    "plus a word for each SHOUT": variant(preprocessor=M.prep_shout, ngram_range=(1, 2), min_df=2),
    "slang words removed": variant(preprocessor=prep, ngram_range=(1, 2), min_df=2, stop_words=M.SLANG),
    "letter groups only": M.lr_chars(),
}
ab = {}
with stage("ablations", 600):
    for k, m in variants.items():
        p, _ = M.oof(m, X, y, F); ab[k] = (M.catch_at_budget(y, p, BUD)[0], roc_auc_score(y, p))
fig, ax = plt.subplots(figsize=(8.5, 3.8)); names = list(ab)
ax.barh(names, [v[0] for v in ab.values()], color=["#2f4858"] + ["#8a8a8a"] * (len(ab) - 1)); ax.invert_yaxis(); ax.set_xlim(.6, 1); ax.set_xlabel(f"spam caught at {pct(BUD)} false blocks")
R["ablation: catch at 0.5% false blocks"] = {k: float(v[0]) for k, v in ab.items()}; R["ablation: AUC"] = {k: float(v[1]) for k, v in ab.items()}
base_c = ab[names[0]][0]; worst = min(names[1:], key=lambda k: ab[k][0])
rep.fig(fig, "ablations", f"Base catch rate {pct(base_c)}. The biggest drop comes from '{worst}' ({pct(ab[worst][0])}); removing slang gives {pct(ab['slang words removed'][0])}, and dropping number shapes gives {pct(ab['no number shapes (raw digits)'][0])}.", "6. Ablations")

# %%
SL = M.SLANG; import re as _re
def noslang(t): return _re.sub(r"\b(?:" + "|".join(map(_re.escape, SL)) + r")\b", " ", t, flags=_re.I)
Xn = X.map(noslang)
sg = {}
for k, m in zoo.items():
    p0 = P[k]; p1, _ = M.oof(m, Xn, y, F); sg[k] = (M.catch_at_budget(y, p0, BUD)[0], M.catch_at_budget(y, p1, BUD)[0], roc_auc_score(y, p0), roc_auc_score(y, p1))
fig, ax = plt.subplots(figsize=(8.5, 4)); xx = np.arange(len(sg)); w = .38
ax.bar(xx - w/2, [v[0] for v in sg.values()], w, color="#2f4858", label="with slang"); ax.bar(xx + w/2, [v[1] for v in sg.values()], w, color="#c9a227", label="slang words removed from every message")
ax.set_xticks(xx); ax.set_xticklabels([k.replace(" (", "\n(") for k in sg], fontsize=8); ax.set_ylim(.6, 1); ax.set_ylabel(f"spam caught at {pct(BUD)} false blocks"); ax.legend(fontsize=8)
drops = {k: v[0] - v[1] for k, v in sg.items()}
R["slang removal: catch before and after"] = {k: [float(v[0]), float(v[1])] for k, v in sg.items()}
rep.fig(fig, "slang_reliance", f"After deleting {len(SL)} slang words from every message, the catch rate changes by " + ", ".join(f"{k} {100*-v:+.1f}" for k, v in drops.items()) + " points (a positive number is a gain).", "6. Ablations")
verdict("models lean heavily on slang (catch falls by more than 3 points)", max(drops.values()) > .03, f"largest drop {100*max(drops.values()):.1f} points ({max(drops, key=drops.get)}).")

# %% [markdown]
# ## 7. Does more training data help?

# %%
fr = [.1, .2, .4, .7, 1.0]; lc = {k: [] for k in zoo}; rs = np.random.RandomState(SEED)
with stage("learning curve", 600):
    for f_ in fr:
        for k, m in zoo.items():
            p = np.zeros(len(y))
            for a, b in F:
                sub = rs.choice(a, int(len(a) * f_), replace=False); p[b] = M.score(clone(m).fit(X.iloc[sub], y[sub]), X.iloc[b])
            lc[k].append(M.catch_at_budget(y, p, .01)[0])
fig, ax = plt.subplots(figsize=(7.5, 4))
for k in zoo: ax.plot([f_ * len(F[0][0]) for f_ in fr], lc[k], "o-", color=COL[k], label=k)
ax.set_xlabel("training messages per fold"); ax.set_ylabel("spam caught at 1% false blocks"); ax.legend(fontsize=7)
R["learning curve catch at 1% false blocks"] = {k: [float(v) for v in lc[k]] for k in zoo}
gain = {k: lc[k][-1] - lc[k][2] for k in zoo}
rep.fig(fig, "learning_curve", f"Going from 40% to 100% of the training messages changes the catch rate by " + ", ".join(f"{k} {100*v:+.1f}" for k, v in gain.items()) + " points. Curves that still climb at the right edge would profit from more labelled data.", "7. Data size")

# %% [markdown]
# ## 8. Tuning, kept small

# %%
def cost_of(p): return M.best_threshold(y, p, C_BLOCK)[1]
grid_nb = [.01, .03, .1, .3, 1.0]; grid_lr = [1, 3, 10, 30, 100]
with stage("tune nb lr", 600):
    t_nb = [cost_of(M.oof(M.nb(alpha=a), X, y, F)[0]) for a in grid_nb]; t_lr = [cost_of(M.oof(M.lr_words(C=c), X, y, F)[0]) for c in grid_lr]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].plot(grid_nb, t_nb, "o-", color=COL["Naive Bayes"]); axs[0].set_xscale("log"); axs[0].set_xlabel("naive Bayes smoothing (alpha)"); axs[0].set_ylabel("lowest cost per 1,000 (10-to-1 price)")
axs[1].plot(grid_lr, t_lr, "o-", color=COL["Logistic regression"]); axs[1].set_xscale("log"); axs[1].set_xlabel("logistic regression strength (C, higher = freer)")
R["tuning: naive Bayes alpha"] = dict(zip(map(str, grid_nb), map(float, t_nb))); R["tuning: logistic regression C"] = dict(zip(map(str, grid_lr), map(float, t_lr)))
rep.fig(fig, "tuning_nb_lr", f"Naive Bayes costs between {min(t_nb):.1f} and {max(t_nb):.1f} per 1,000 across five smoothing values (best alpha {grid_nb[int(np.argmin(t_nb))]}); logistic regression between {min(t_lr):.1f} and {max(t_lr):.1f} (best C {grid_lr[int(np.argmin(t_lr))]}).", "8. Tuning")

# %%
leaves = [7, 15, 31]; trees = [75, 150, 300]
with stage("tune boosted", 900):
    G = np.array([[cost_of(M.oof(M.boosted(n_estimators=n, num_leaves=l, n_jobs=NJOBS), X, y, F)[0]) for n in trees] for l in leaves])
fig, ax = plt.subplots(figsize=(5.5, 4)); im = ax.imshow(G, cmap="viridis_r"); ax.set_xticks(range(3)); ax.set_xticklabels(trees); ax.set_yticks(range(3)); ax.set_yticklabels(leaves)
ax.set_xlabel("number of trees"); ax.set_ylabel("leaves per tree"); fig.colorbar(im, ax=ax, label="lowest cost per 1,000")
for i in range(3):
    for j in range(3): ax.text(j, i, f"{G[i,j]:.1f}", ha="center", va="center", color="white")
ib = np.unravel_index(G.argmin(), G.shape)
R["tuning: boosted grid (rows leaves 7/15/31, columns trees 75/150/300)"] = G.round(3).tolist()
rep.fig(fig, "tuning_boosted", f"Boosted-tree cost ranges from {G.min():.1f} to {G.max():.1f}; the best cell is {leaves[ib[0]]} leaves with {trees[ib[1]]} trees. The default (15 leaves, 150 trees) costs {G[1,1]:.1f}.", "8. Tuning")

# %% [markdown]
# ## 9. A tiny readable model against the full ones
# Keep only the K words with the highest chi-squared score (a measure of how unevenly a word splits the classes), then fit logistic regression.

# %%
Ks = [5, 10, 20, 50, 100, 300]
def tiny(k): return make_pipeline(M.words(ngram=(1, 1), min_df=3), SelectKBest(chi2, k=k), LogisticRegression(C=10, max_iter=1000, solver="liblinear"))
with stage("tiny model", 600):
    tk = [M.catch_at_budget(y, M.oof(tiny(k), X, y, F)[0], .01)[0] for k in Ks]
full = M.catch_at_budget(y, P["Logistic regression"], .01)[0]
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.plot(Ks, tk, "o-", color="#2f4858", label="K words"); ax.axhline(full, color=COL["Logistic regression"], ls="--", label="full logistic regression"); ax.set_xscale("log")
ax.set_xlabel("number of words kept"); ax.set_ylabel("spam caught at 1% false blocks"); ax.legend()
R["tiny model catch at 1% false blocks"] = dict(zip(map(str, Ks), map(float, tk)))
k90 = next((k for k, v in zip(Ks, tk) if v >= full - .02), None)
rep.fig(fig, "tiny_model", f"With only 20 words the catch rate is {pct(tk[2])} (5 words: {pct(tk[0])}); the full logistic regression gets {pct(full)}. " + (f"A model within 2 points of the full one needs {k90} words." if k90 else "No size tried comes within 2 points of the full model."), "9. Small models")

# %% [markdown]
# ## 10. Speed and size

# %%
cut = int(len(dv) * .8); rows = []
for k, m in zoo.items():
    mm, f_, pr_ = M.timing(m, X.iloc[:cut], y[:cut], X.iloc[cut:]); rows.append((k, f_, pr_, len(pickle.dumps(mm)) / 1e3))
sp = pd.DataFrame(rows, columns=["model", "fit s", "predict ms per message", "size KB"]).set_index("model")
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, c in zip(axs, sp.columns): ax.barh(sp.index, sp[c], color=[COL[k] for k in sp.index]); ax.set_xlabel(c); ax.invert_yaxis(); ax.set_xscale("log"); ax.xaxis.set_major_locator(plt.matplotlib.ticker.LogLocator(subs=(1, 2, 3, 5))); ax.xaxis.set_major_formatter("{x:g}"); ax.xaxis.set_minor_formatter(plt.NullFormatter())
for ax in axs[1:]: ax.set_yticklabels([])
R["speed and size"] = {k: [float(v) for v in sp.loc[k]] for k in sp.index}
rep.fig(fig, "speed_size", f"Fit time, scoring time and size (log axes). Fastest to score: {sp['predict ms per message'].idxmin()} ({sp['predict ms per message'].min():.3f} ms per message); smallest: {sp['size KB'].idxmin()} ({sp['size KB'].min():.0f} KB). Timings come from one run on one machine.", "10. Speed and size")

# %% [markdown]
# ## What this part decided for the rest
# * Folds grouped by cluster. The thresholds in `results.json` ("chosen threshold at 10-to-1") are frozen and carried to the exam.
# * The main model is the one with the lowest cost at the 10-to-1 price on practice data (named in `results.json`).
# * Slang removal and the random-versus-grouped gap are reported honestly, whatever they turned out to be.
R["nb02 figures cumulative"] = rep.count()
