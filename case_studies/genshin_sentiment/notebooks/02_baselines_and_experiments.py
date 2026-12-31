# %% [markdown]
# # Genshin reviews, part 2: simple rule first, then models, then experiments
#
# **The job.** Copy the teacher's positive/negative label from the review text, using cheap models, and find out which choices actually matter. The order is: dumb answers, a hand-made word rule, then TF-IDF models, then a series of one-change-at-a-time experiments, then a pick.
#
# **The score I watch.** Accuracy (share right), plus macro F1 (accuracy that gives both classes equal weight), AUC (does the model rank positives above negatives, 0.5 = coin flip) and log-loss (punishes confident wrong answers).
#
# **How I check a model.** Repeated 5-fold cross-validation on the dev data only: split the dev reviews into 5 parts, train on 4, predict the 5th, repeat, and do it with 3 different shuffles. Every review is predicted by a model that never saw it. Near-copies of a review are kept in the same part. The sealed exam stays closed. Ranges are 95% bootstrap ranges (resample the reviews 1,000 times).
#
# Plain-word glossary: **TF-IDF** = each review becomes a list of word weights (a word counts more if it is rare across reviews). **Logistic regression (LR)** = a linear model giving a probability. **C** = how loosely LR fits (small C = more restraint). **Out-of-fold (OOF)** = a prediction made by a model that did not train on that review.

# %%
import sys, pathlib, warnings, time, json, collections
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.naive_bayes import MultinomialNB, ComplementNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import SGDClassifier, RidgeClassifier, LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.model_selection import StratifiedGroupKFold, KFold
from reportkit import Report, stage
from nbutil import say, verdict, wilson, Results, NEG, POS, GREY, BLUE
from data import load, split_exam, near_dup_groups, POS_WORDS, NEG_WORDS, tokens
from models import *
rep = Report(PROJ); R = Results(rep)
d = load(); dev_i, exam_i = split_exam(d)
dv = d.iloc[dev_i].reset_index(drop=True)              # exam rows never enter this notebook
y = dv.y.values; X = dv.text
groups, _ = near_dup_groups(dv.text, .5)
T0 = time.time()
ALL = {}                                                # name -> (P, seconds per fit)
def run(name, make, Xin=None, **kw):
    P, sec = cv_oof(make, X if Xin is None else Xin, y, groups, **kw); ALL[name] = (P, sec); return P
def line(name):
    P = ALL[name][0]; c = correct(P, y); m, lo, hi = boot(c); return m, lo, hi
def bars(ax, names, horizontal=True, colors=None, ref=None):
    ms = [line(n) for n in names]; m = np.array([a[0] for a in ms]); lo = np.array([a[1] for a in ms]); hi = np.array([a[2] for a in ms])
    pos = np.arange(len(names)); colors = colors or [BLUE] * len(names)
    if horizontal:
        ax.barh(pos, m, xerr=[m - lo, hi - m], color=colors, capsize=2); ax.set_yticks(pos); ax.set_yticklabels(names); ax.invert_yaxis(); ax.set_xlim(max(0, lo.min() - .05), min(1, hi.max() + .06)); ax.set_xlabel("accuracy, 95% range")
        for p_, v, h_ in zip(pos, m, hi): ax.text(h_, p_, f" {v:.3f}", va="center", fontsize=8)   # past the error bar, so the two do not cross
        if ref is not None: ax.axvline(ref, color=GREY, ls=":")
    return m
print("dev", len(dv), "| near-copy groups", len(set(groups)))

# %% [markdown]
# ## 1. Dumb answers and a hand-made rule
# **Why first:** a model is only worth its complexity if it beats the free answers.
# **Guess written before running:** always saying "positive" gets about 54% (the positive share). A word-count rule using my hand lists (praise words minus complaint words, defined in `src/data.py` before I fitted anything) will reach about 70% and the TF-IDF model about 85%.

# %%
class Majority:
    def fit(self, X, y): self.p = float(np.mean(y)); return self
    def predict_proba(self, X): return np.c_[1 - np.full(len(X), self.p), np.full(len(X), self.p)]
class LexiconRule:
    """Positive if praise words outnumber complaint words; on a tie, say what the training fold said most often. No learning beyond that."""
    def fit(self, X, y): self.tie = float(np.mean(y) >= .5); return self
    def predict_proba(self, X):
        out = []
        for s in X:
            t = tokens(s); diff = sum(w in set(POS_WORDS) for w in t) - sum(w in set(NEG_WORDS) for w in t)
            out.append(.5 + .45 * np.sign(diff) if diff != 0 else .5 + (.01 if self.tie else -.01))
        out = np.array(out); return np.c_[1 - out, out]
run("always positive", Majority); run("hand word rule", LexiconRule)
run("style counts only (LR)", lambda: style_only(), Xin=dv)
run("TF-IDF + Naive Bayes", lambda: Pipeline([("v", vec()), ("m", MultinomialNB(alpha=.5))]))
run("TF-IDF + LR (C=1)", lambda: lr(1.0))
names = ["always positive", "hand word rule", "style counts only (LR)", "TF-IDF + Naive Bayes", "TF-IDF + LR (C=1)"]
fig, ax = plt.subplots(figsize=(7.5, 3.4)); m = bars(ax, names, colors=[GREY, GREY, BLUE, BLUE, POS], ref=y.mean())
rule_acc, lr_acc = m[1], m[4]
R["dev acc always positive"] = float(m[0]); R["dev acc hand word rule"] = float(rule_acc); R["dev acc style only"] = float(m[2]); R["dev acc LR default"] = float(lr_acc)
verdict("rule near 70%, LR near 85%", abs(rule_acc - .70) < .06 and abs(lr_acc - .85) < .06, f"always-positive {m[0]:.1%}, hand rule {rule_acc:.1%}, style counts {m[2]:.1%}, naive Bayes {m[3]:.1%}, TF-IDF + LR {lr_acc:.1%}.")
rep.fig(fig, "baseline_ladder", f"Dumb answer {m[0]:.1%}, my {len(POS_WORDS)+len(NEG_WORDS)}-word hand rule {rule_acc:.1%}, style counts alone {m[2]:.1%}, TF-IDF + naive Bayes {m[3]:.1%}, TF-IDF + logistic regression {lr_acc:.1%}. The first real jump comes from reading the words; the dotted line is the positive share.", "1. Baselines")

# %%
Pr = ALL["hand word rule"][0][0]; cm = pd.crosstab(pd.Series(y, name="teacher"), pd.Series((Pr >= .5).astype(int), name="rule"))
fig, ax = plt.subplots(figsize=(4.4, 3.8)); ax.imshow(cm.values, cmap="Blues"); ax.grid(False)
for (i, j), v in np.ndenumerate(cm.values): ax.text(j, i, f"{v}\n{v/len(y):.0%}", ha="center", va="center")
ax.set_xticks([0, 1]); ax.set_xticklabels(["says negative", "says positive"]); ax.set_yticks([0, 1]); ax.set_yticklabels(["teacher negative", "teacher positive"])
tie = np.mean([(sum(w in set(POS_WORDS) for w in tokens(s)) == sum(w in set(NEG_WORDS) for w in tokens(s))) for s in X])
fneg = cm.loc[0, 1] / cm.loc[0].sum(); fpos = cm.loc[1, 0] / cm.loc[1].sum()
R["hand rule tie share"] = float(tie)
rep.fig(fig, "rule_confusion", f"The hand rule calls {fneg:.0%} of negative reviews positive and {fpos:.0%} of positive reviews negative. {tie:.0%} of reviews have equal praise and complaint counts, where the rule can only guess.", "1. Baselines")

# %%
dv["diff"] = dv.n_pos - dv.n_neg
gd = dv.groupby(dv["diff"].clip(-3, 4)).y.agg(["mean", "size"]); lo, hi = wilson((gd["mean"] * gd["size"]).round(), gd["size"])
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar(gd.index.astype(str), gd["mean"], color=BLUE, yerr=[gd["mean"] - lo, hi - gd["mean"]], capsize=3)
for i, (m_, n_) in enumerate(zip(gd["mean"], gd["size"])): ax.text(i, .02, f"n={n_}", ha="center", fontsize=7, color="white")
ax.set_xlabel("praise words minus complaint words (clipped at -3 and 4)"); ax.set_ylabel("positive share"); ax.axhline(.5, color=GREY, ls=":")
rep.fig(fig, "rule_by_count", f"Positive share climbs from {gd['mean'].iloc[0]:.0%} (3+ more complaint words) to {gd['mean'].iloc[-1]:.0%} (4+ more praise words). The climb is steady, so word counts carry real signal, but the middle bars sit near 50% where the rule is a coin flip.", "1. Baselines")

# %% [markdown]
# ## 2. How should I validate? Does the validation scheme change the answer?
# **Guess:** a plain random split (ignoring near-copies) will look about the same as my grouped split, since the file has only one near-copy pair. A **time-forward** split (train on early reviews, test on later ones) will look worse, because the game changed.

# %%
def rand_cv(seed=0):
    P = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(X):
        m = lr(1.0).fit(X.iloc[tr], y[tr]); P[te] = prob(m, X.iloc[te])
    return P
acc_rand = np.mean([((rand_cv(s) >= .5) == y).mean() for s in SEEDS])
acc_grp = line("TF-IDF + LR (C=1)")[0]
cut = int(len(dv) * .6)
fwd = lr(1.0).fit(X.iloc[:cut], y[:cut]); acc_fwd = ((prob(fwd, X.iloc[cut:]) >= .5) == y[cut:]).mean()
acc_old_fold = ((prob(lr(1.0).fit(X.iloc[:cut], y[:cut]), X.iloc[:cut]) >= .5) == y[:cut]).mean()
# a same-size random test set drawn from the later part, trained on a random part of the same total size, for a fair comparison
rng = np.random.default_rng(0); gaps = []
for s in range(20):
    idx = rng.permutation(len(y)); tr, te = idx[:cut], idx[cut:]
    gaps.append(((prob(lr(1.0).fit(X.iloc[tr], y[tr]), X.iloc[te]) >= .5) == y[te]).mean())
acc_same_size = float(np.mean(gaps))
R["dev acc random 5-fold"] = float(acc_rand); R["dev acc grouped 5-fold"] = float(acc_grp); R["dev acc time-forward 60/40"] = float(acc_fwd); R["dev acc random 60/40"] = acc_same_size
verdict("random about equals grouped; time-forward is worse", abs(acc_rand - acc_grp) < .01 and acc_fwd < acc_same_size - .01, f"random 5-fold {acc_rand:.1%}, grouped 5-fold {acc_grp:.1%}; train-early/test-late {acc_fwd:.1%} against {acc_same_size:.1%} for a random 60/40 split of the same sizes (average of 20 draws).")
fig, ax = plt.subplots(figsize=(6.5, 3.6)); labs = ["random 5-fold", "grouped 5-fold", "random 60/40\n(20 draws)", "time-forward\n60/40"]; vals = [acc_rand, acc_grp, acc_same_size, acc_fwd]
ax.bar(labs, vals, color=[GREY, BLUE, GREY, NEG]); ax.set_ylim(min(vals) - .08, max(vals) + .04); ax.set_ylabel("accuracy")
for i, v in enumerate(vals): ax.text(i, v + .004, f"{v:.3f}", ha="center")
rep.fig(fig, "validation_schemes", f"Random and grouped 5-fold agree ({acc_rand:.3f} vs {acc_grp:.3f}), so near-copies hardly matter in this file. Training on the earliest 60% and testing on the latest 40% gives {acc_fwd:.3f} against {acc_same_size:.3f} for a random split of equal size: a gap of {(acc_same_size-acc_fwd)*100:.1f} points that shows how much the future differs from the past.", "2. Validation scheme")

# %%
res_w = []
for k in range(1, 5):
    a_, b_ = int(len(y) * (k - 1) / 5 + len(y) * .2), int(len(y) * (k) / 5 + len(y) * .2)
    tr = np.arange(0, a_); te = np.arange(a_, min(b_, len(y)))
    if len(te) < 20: continue
    p = prob(lr(1.0).fit(X.iloc[tr], y[tr]), X.iloc[te]); res_w.append((dv.t.iloc[te].min(), len(tr), len(te), ((p >= .5) == y[te]).mean(), y[te].mean()))
rw = pd.DataFrame(res_w, columns=["start", "ntrain", "ntest", "acc", "pos"])
lo, hi = wilson((rw.acc * rw.ntest).round(), rw.ntest)
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.errorbar(range(len(rw)), rw.acc, yerr=[rw.acc - lo, hi - rw.acc], fmt="o-", color=BLUE, capsize=3)
ax.set_xticks(range(len(rw))); ax.set_xticklabels([f"{s:%d %b}\ntrain {a}, test {b}" for s, a, b in zip(rw.start, rw.ntrain, rw.ntest)], fontsize=7); ax.set_ylabel("accuracy on the next block")
R["forward-chaining min acc"] = float(rw.acc.min()); R["forward-chaining max acc"] = float(rw.acc.max())
rep.fig(fig, "forward_chaining", f"Train on everything up to a date, test on the next block of {int(rw.ntest.min())}{'' if rw.ntest.min()==rw.ntest.max() else ' to ' + str(int(rw.ntest.max()))} reviews. Accuracy runs from {rw.acc.min():.2f} to {rw.acc.max():.2f} across {len(rw)} blocks (correlation with block number {np.corrcoef(range(len(rw)), rw.acc)[0,1]:+.2f}); each block is small, so the ranges are wide ({(hi-lo).mean()*100:.0f} points on average).", "2. Validation scheme")

# %% [markdown]
# ### The central question of this study: how fast does a review model go stale?
# Games change: new characters, new events, new slang. **Test:** fix one test block (the last 150 dev reviews). Train on a window of 300 reviews that ends `gap` reviews before the test block starts, for gaps from 0 to 300. If words drift, accuracy should fall and the share of test words never seen in training should rise as the gap grows.
# **Guess:** accuracy falls by at least 3 points from gap 0 to gap 300, and the unseen-word share rises.

# %%
nt = 150; te_ix = np.arange(len(y) - nt, len(y)); gaps = [0, 50, 100, 150, 200, 250, 300]; W = 300; dr = []
for g_ in gaps:
    end = len(y) - nt - g_; st = max(0, end - W); tr_ix = np.arange(st, end)
    if len(tr_ix) < 100: continue
    m_ = lr(1.0).fit(X.iloc[tr_ix], y[tr_ix]); acc_ = ((prob(m_, X.iloc[te_ix]) >= .5) == y[te_ix]).mean()
    seen = set(w for s_ in X.iloc[tr_ix] for w in tokens(s_)); tt = [w for s_ in X.iloc[te_ix] for w in tokens(s_)]
    dr.append((g_, len(tr_ix), acc_, np.mean([w not in seen for w in tt]), (dv.t.iloc[te_ix].min() - dv.t.iloc[end - 1]).days))
dr = pd.DataFrame(dr, columns=["gap", "ntrain", "acc", "oov", "days"])
lo, hi = wilson((dr.acc * nt).round(), nt)
R["drift accuracy at gap 0"] = float(dr.acc.iloc[0]); R["drift accuracy at largest gap"] = float(dr.acc.iloc[-1]); R["unseen word share at gap 0"] = float(dr.oov.iloc[0]); R["unseen word share at largest gap"] = float(dr.oov.iloc[-1])
verdict("accuracy falls 3+ points with the gap and unseen words rise", dr.acc.iloc[0] - dr.acc.iloc[-1] >= .03 and dr.oov.iloc[-1] > dr.oov.iloc[0], f"accuracy {dr.acc.iloc[0]:.1%} at gap 0 and {dr.acc.iloc[-1]:.1%} at gap {int(dr.gap.iloc[-1])}; unseen test-word share {dr.oov.iloc[0]:.1%} then {dr.oov.iloc[-1]:.1%}. The ranges are wide ({(hi-lo).mean()*100:.0f} points).")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.7)); axs[0].errorbar(dr.days, dr.acc, yerr=[dr.acc - lo, hi - dr.acc], fmt="o-", color=BLUE, capsize=3); axs[0].set_xlabel("days between end of training window and start of test block"); axs[0].set_ylabel("accuracy on the same 150 test reviews")
axs[1].plot(dr.days, dr.oov * 100, "o-", color=NEG); axs[1].set_ylim(0, max(10, dr.oov.max() * 150)); axs[1].set_xlabel("days between training window and test block"); axs[1].set_ylabel("test words never seen in training (%)")
rep.fig(fig, "drift_decay", f"Same test block, older and older training windows (300 reviews each): accuracy goes {dr.acc.iloc[0]:.1%} to {dr.acc.iloc[-1]:.1%} over {int(dr.days.iloc[-1])} days of gap, while the unseen-word share goes {dr.oov.iloc[0]:.1%} to {dr.oov.iloc[-1]:.1%}. {'The model does go stale.' if dr.acc.iloc[0] - dr.acc.iloc[-1] >= .03 else 'Staleness is within the noise at this sample size.'}", "2. Validation scheme")

# %%
half = len(y) // 2; early, late = X.iloc[:half], X.iloc[half:]
def df_share(txts): 
    c = collections.Counter(w for s_ in txts for w in set(tokens(s_))); return c, len(txts)
ce, ne = df_share(early); cl, nl = df_share(late)
drift = pd.DataFrame([(w, ce[w] / ne, cl[w] / nl, np.log((cl[w] + 1) / (nl + 2)) - np.log((ce[w] + 1) / (ne + 2))) for w in set(ce) | set(cl) if ce[w] + cl[w] >= 12], columns=["w", "early", "late", "lr"]).sort_values("lr")
fig, ax = plt.subplots(figsize=(7, 5.6)); show = pd.concat([drift.head(14), drift.tail(14)]); ax.barh(show.w, show.lr, color=[GREY] * 14 + [BLUE] * 14); ax.set_xlabel("log of (late share / early share): left fades, right rises")
R["fastest rising word"] = drift.w.iloc[-1]; R["fastest fading word"] = drift.w.iloc[0]
rep.fig(fig, "rising_fading_words", f"Words whose use changes most between the older half and the newer half of dev (used in 12+ reviews): rising '{drift.w.iloc[-1]}', '{drift.w.iloc[-2]}', '{drift.w.iloc[-3]}'; fading '{drift.w.iloc[0]}', '{drift.w.iloc[1]}', '{drift.w.iloc[2]}'. Vocabulary around updates and events moves with the game calendar.", "2. Validation scheme")

# %%
rng = np.random.default_rng(1); y_shuf = rng.permutation(y); accs = []
for s in SEEDS:
    P = np.zeros(len(y))
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=s).split(X, y_shuf, groups):
        P[te] = prob(lr(1.0).fit(X.iloc[tr], y_shuf[tr]), X.iloc[te])
    accs.append(((P >= .5) == y_shuf).mean())
base = max(y_shuf.mean(), 1 - y_shuf.mean())
R["shuffled-label control accuracy"] = float(np.mean(accs))
fig, ax = plt.subplots(figsize=(4.8, 3.4)); ax.bar(["real labels", "shuffled labels"], [acc_grp, np.mean(accs)], color=[POS, GREY]); ax.axhline(base, color=NEG, ls=":", label="majority share"); ax.legend(); ax.set_ylabel("accuracy")
rep.fig(fig, "shuffle_control", f"Control: with the labels shuffled the same pipeline scores {np.mean(accs):.1%}, close to the {base:.1%} you get by always guessing the bigger class. So the {acc_grp:.1%} on real labels is not leakage from the splitting code.", "2. Validation scheme")

# %% [markdown]
# ## 3. One change at a time on the vectorizer
# **Reasoning:** each row changes exactly one setting of the default (lowercase, sublinear TF-IDF, single words, min_df 2, English stop words kept, LR with C=1) and compares with it review by review. Bars show the difference in accuracy against the default with a 95% bootstrap range; a bar that crosses zero means I cannot tell the change from noise.
# **Guess:** adding two-word phrases helps by 1 to 2 points; removing stop words hurts (words like "not" matter); keeping apostrophes and "!" tokens helps a little.

# %%
base_name = "TF-IDF + LR (C=1)"
variants = {"no lowercasing": dict(lowercase=False), "remove English stop words": dict(stop_words="english"), "plain counts (no idf, no sublinear)": dict(use_idf=False, sublinear_tf=False),
            "binary presence": dict(binary=True, use_idf=False, sublinear_tf=False), "no idf weighting": dict(use_idf=False), "keep don't, ! and ? as words": dict(token_pattern=APOS),
            "min_df 1 (keep all words)": dict(min_df=1), "min_df 3": dict(min_df=3), "min_df 5": dict(min_df=5), "max_df 0.5": dict(max_df=.5),
            "words + 2-word phrases": dict(ngram_range=(1, 2)), "words + phrases up to 3": dict(ngram_range=(1, 3)), "only 2-word phrases": dict(ngram_range=(2, 2)),
            "strip accents": dict(strip_accents="unicode"), "cap vocabulary at 2000 words": dict(max_features=2000)}
for k, v in variants.items(): run(k, (lambda v=v: lr(1.0, vec_kw=v)))
c0 = correct(ALL[base_name][0], y)
dif = {k: boot_diff(correct(ALL[k][0], y), c0) for k in variants}
order = sorted(dif, key=lambda k: dif[k][0])
fig, ax = plt.subplots(figsize=(8, 5.4)); m = np.array([dif[k][0] for k in order]); lo = np.array([dif[k][1] for k in order]); hi = np.array([dif[k][2] for k in order])
ax.barh(order, m * 100, xerr=[(m - lo) * 100, (hi - m) * 100], color=[POS if (l > 0) else NEG if (h < 0) else GREY for l, h in zip(lo, hi)], capsize=2); ax.axvline(0, color="black", lw=.8); ax.set_xlabel("accuracy change against the default, in points (95% range)")
sig_up = [k for k in order if dif[k][1] > 0]; sig_dn = [k for k in order if dif[k][2] < 0]
R["vectorizer changes that clearly help"] = sig_up; R["vectorizer changes that clearly hurt"] = sig_dn
verdict("phrases help, stop-word removal hurts (both with ranges clear of zero)", dif["words + 2-word phrases"][1] > 0 and dif["remove English stop words"][2] < 0, f"2-word phrases {dif['words + 2-word phrases'][0]*100:+.1f} points (range {dif['words + 2-word phrases'][1]*100:+.1f} to {dif['words + 2-word phrases'][2]*100:+.1f}); stop-word removal {dif['remove English stop words'][0]*100:+.1f} ({dif['remove English stop words'][1]*100:+.1f} to {dif['remove English stop words'][2]*100:+.1f}); apostrophe/! tokens {dif[chr(107)+'eep don'+chr(39)+'t, ! and ? as words'][0]*100:+.1f}.")
rep.fig(fig, "vectorizer_ablation", f"Fifteen one-change tests against the default ({line(base_name)[0]:.3f}). Clear gains (range above zero): {', '.join(sig_up) or 'none'}. Clear losses: {', '.join(sig_dn) or 'none'}. Everything else is inside the noise (grey bars).", "3. Vectorizer experiments")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
mf = {"min_df 1": "min_df 1 (keep all words)", "min_df 2 (default)": base_name, "min_df 3": "min_df 3", "min_df 5": "min_df 5"}
ms = [line(v) for v in mf.values()]; ax.errorbar(range(4), [a[0] for a in ms], yerr=[[a[0] - a[1] for a in ms], [a[2] - a[0] for a in ms]], fmt="o-", color=BLUE, capsize=3); ax.set_xticks(range(4)); ax.set_xticklabels(list(mf)); ax.set_ylabel("accuracy")
rep.fig(fig, "min_df_curve", f"Dropping words seen in fewer than 1, 2, 3 or 5 reviews moves accuracy between {min(a[0] for a in ms):.3f} and {max(a[0] for a in ms):.3f}, a spread of {(max(a[0] for a in ms)-min(a[0] for a in ms))*100:.1f} points against a typical range width of {np.mean([a[2]-a[1] for a in ms])*100:.1f} points. {'Rare words matter little to a linear model with restraint.' if (max(a[0] for a in ms)-min(a[0] for a in ms)) < np.mean([a[2]-a[1] for a in ms]) else 'The choice shows up beyond the noise.'}", "3. Vectorizer experiments")

# %% [markdown]
# ## 4. How tightly should the model fit? (C and the model family)

# %%
Cs = [.03, .1, .3, 1, 3, 10, 30, 100]; tr_acc, va = [], []
for C in Cs:
    run(f"LR C={C}", (lambda C=C: lr(C)))
    P = ALL[f"LR C={C}"][0]; va.append(line(f"LR C={C}"))
    tr = []
    for tr_i, te_i in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, groups):
        m = lr(C).fit(X.iloc[tr_i], y[tr_i]); tr.append((prob(m, X.iloc[tr_i]) >= .5).mean() * 0 + ((prob(m, X.iloc[tr_i]) >= .5) == y[tr_i]).mean())
    tr_acc.append(np.mean(tr))
bestC = Cs[int(np.argmax([a[0] for a in va]))]
fig, ax = plt.subplots(figsize=(6.8, 3.8)); ax.semilogx(Cs, tr_acc, "o-", color=GREY, label="accuracy on the reviews it trained on"); ax.errorbar(Cs, [a[0] for a in va], yerr=[[a[0] - a[1] for a in va], [a[2] - a[0] for a in va]], fmt="o-", color=POS, capsize=3, label="accuracy on held-out reviews")
ax.set_xlabel("C (small = restrained, large = loose)"); ax.set_ylabel("accuracy"); ax.legend()
R["best C on dev"] = bestC; R["dev acc at best C"] = float(max(a[0] for a in va))
rep.fig(fig, "c_sweep", f"Held-out accuracy peaks at C={bestC} ({max(a[0] for a in va):.3f}); at C=100 the model gets {tr_acc[-1]:.1%} right on its own training reviews but {va[-1][0]:.1%} on new ones, which is overfitting. Very small C underfits ({va[0][0]:.1%}).", "4. Model family and strength")

# %%
fam = {"LR (L2, C=best)": lambda: lr(bestC), "LR (L1, C=10)": lambda: Pipeline([("v", vec()), ("m", LogisticRegression(penalty="l1", solver="liblinear", C=10))]),
       "linear SVM (C=0.3)": lambda: Pipeline([("v", vec()), ("m", LinearSVC(C=.3))]), "SGD (hinge, alpha 1e-4)": lambda: Pipeline([("v", vec()), ("m", SGDClassifier(alpha=1e-4, random_state=0))]),
       "Ridge classifier": lambda: Pipeline([("v", vec()), ("m", RidgeClassifier(alpha=1.0))]), "Multinomial NB": lambda: Pipeline([("v", vec()), ("m", MultinomialNB(alpha=.5))]),
       "Complement NB": lambda: Pipeline([("v", vec()), ("m", ComplementNB(alpha=.5))])}
for k, f in fam.items(): run(k, f)
fn = list(fam)
fig, ax = plt.subplots(figsize=(7.5, 3.8)); m = bars(ax, fn, ref=None)
rng_f = max(m) - min(m); winner = fn[int(np.argmax(m))]
R["model family best"] = winner; R["model family spread (points)"] = float(rng_f * 100)
rep.fig(fig, "model_family", f"Seven linear and count-based models on the same TF-IDF words span {min(m):.3f} to {max(m):.3f} (a spread of {rng_f*100:.1f} points); top is {winner}. Lowest: {fn[int(np.argmin(m))]}. {'The best five are within ' + format((sorted(m)[-1]-sorted(m)[-5])*100, '.1f') + ' points of each other, so the features set the ceiling more than the model does.'}", "4. Model family and strength")

# %%
fig, ax = plt.subplots(figsize=(6, 3.4))
speed = pd.DataFrame({"sec": [ALL[k][1] for k in fn], "acc": [line(k)[0] for k in fn]}, index=fn)
ax.scatter(speed.sec * 1000, speed.acc, color=BLUE)
for k, r in speed.iterrows(): ax.annotate(k, (r.sec * 1000, r.acc), fontsize=7, xytext=(3, 3), textcoords="offset points")
ax.set_xlabel("milliseconds to train one fold"); ax.margins(x=.2); ax.set_ylabel("accuracy")
R["slowest family fit (ms)"] = float(speed.sec.max() * 1000)
rep.fig(fig, "speed_vs_accuracy", f"Training one fold takes {speed.sec.min()*1000:.0f} to {speed.sec.max()*1000:.0f} ms across the seven models. Even the slowest is quick on {len(dv)} reviews, so cost never decides here; the accuracy range is {speed.acc.min():.3f} to {speed.acc.max():.3f}.", "4. Model family and strength")

# %% [markdown]
# ## 5. Different features: characters, a learned embedding, style counts
# **Guess:** character n-grams (pieces of 2 to 5 letters) help with typos but not enough to beat words. An SVD embedding with 100 dimensions loses a little accuracy against full TF-IDF. Adding style counts to the words adds under 1 point.

# %%
run("char 2-5 grams", lambda: Pipeline([("v", vec(analyzer="char_wb", ngram_range=(2, 5), max_features=60000, min_df=2)), ("m", LogisticRegression(C=bestC * 3, max_iter=3000))]))
run("words + char grams", lambda: Pipeline([("v", FeatureUnion([("w", vec()), ("c", vec(analyzer="char_wb", ngram_range=(3, 5), max_features=40000))])), ("m", LogisticRegression(C=bestC, max_iter=3000))]))
run("words + style counts", lambda: with_style(bestC), Xin=dv)
run("words + 2-word phrases (best C)", lambda: lr(bestC, vec_kw=dict(ngram_range=(1, 2))))
run("LR words (best C)", lambda: lr(bestC))
nm = ["LR words (best C)", "words + 2-word phrases (best C)", "char 2-5 grams", "words + char grams", "words + style counts", "style counts only (LR)"]
fig, ax = plt.subplots(figsize=(7.5, 3.6)); m = bars(ax, nm)
dch = boot_diff(correct(ALL["char 2-5 grams"][0], y), correct(ALL["LR words (best C)"][0], y)); dst = boot_diff(correct(ALL["words + style counts"][0], y), correct(ALL["LR words (best C)"][0], y))
verdict("characters do not beat words; style adds under 1 point", dch[0] <= .005 and dst[0] < .01, f"character grams vs words {dch[0]*100:+.1f} points (range {dch[1]*100:+.1f} to {dch[2]*100:+.1f}); adding style counts to words {dst[0]*100:+.1f} (range {dst[1]*100:+.1f} to {dst[2]*100:+.1f}).")
R["style counts added to words (points)"] = float(dst[0] * 100)
rep.fig(fig, "feature_sets", f"Words alone {line(nm[0])[0]:.3f}, with phrases {line(nm[1])[0]:.3f}, character grams alone {line(nm[2])[0]:.3f}, words plus character grams {line(nm[3])[0]:.3f}, words plus style counts {line(nm[4])[0]:.3f}, style alone {line(nm[5])[0]:.3f}. Style counts add {dst[0]*100:+.1f} points to the words.", "5. Features and embeddings")

# %%
ks = [5, 10, 25, 50, 100, 200, 400]; emb = []
for k in ks:
    run(f"LSA k={k}", (lambda k=k: lsa_lr(k, C=10.0))); emb.append(line(f"LSA k={k}"))
full = line("LR words (best C)")
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.errorbar(ks, [a[0] for a in emb], yerr=[[a[0] - a[1] for a in emb], [a[2] - a[0] for a in emb]], fmt="o-", color=BLUE, capsize=3, label="LR on the SVD embedding"); ax.axhline(full[0], color=POS, ls="--", label="LR on full TF-IDF words"); ax.set_xscale("log"); ax.set_xlabel("embedding size k (dimensions)"); ax.set_ylabel("accuracy"); ax.legend()
kbest = ks[int(np.argmax([a[0] for a in emb]))]
R["best LSA size"] = kbest; R["best LSA accuracy"] = float(max(a[0] for a in emb))
rep.fig(fig, "lsa_sweep", f"A small embedding learned from the reviews themselves (SVD of the TF-IDF table) reaches {max(a[0] for a in emb):.3f} at k={kbest}, against {full[0]:.3f} for the full word table. It is {'close to' if full[0]-max(a[0] for a in emb) < .02 else 'below'} the full-word model, and it uses {kbest} numbers per review where the full table uses thousands. No pretrained embedding was available offline.", "5. Features and embeddings")

# %%
from sklearn.decomposition import TruncatedSVD
Z = TruncatedSVD(2, random_state=0).fit_transform(vec().fit_transform(X)); Zn = Z
fig, ax = plt.subplots(figsize=(5.6, 4.6)); ax.scatter(Z[y == 0, 0], Z[y == 0, 1], s=7, color=NEG, alpha=.5, label="negative"); ax.scatter(Z[y == 1, 0], Z[y == 1, 1], s=7, color=POS, alpha=.5, label="positive"); ax.legend(); ax.set_xlabel("embedding axis 1"); ax.set_ylabel("embedding axis 2")
c1 = abs(np.corrcoef(Z[:, 0], y)[0, 1]); c2 = abs(np.corrcoef(Z[:, 1], y)[0, 1])
rep.fig(fig, "lsa_plane", f"The first two embedding axes alone, fitted on all dev reviews. Axis 1 correlates {c1:.2f} and axis 2 {c2:.2f} with the label (absolute values), so two numbers hold only part of the story and the classes overlap heavily here.", "5. Features and embeddings")

# %% [markdown]
# ## 6. Class imbalance and the old project's SMOTE
# The old notebook used SMOTE (it invents extra rare-class rows) on a 54/46 split. **Guess:** here it cannot help, because the classes are nearly even. To see when such tricks matter I also test a harsh case: keep only 15% of the negative training reviews.

# %%
def oversample(Xtr, ytr, s):
    rng = np.random.default_rng(s); idx = np.arange(len(ytr)); mi = idx[ytr == (0 if (ytr == 0).sum() < (ytr == 1).sum() else 1)]; ma = idx[ytr != ytr[mi[0]]]
    add = rng.choice(mi, len(ma) - len(mi)); keep = np.r_[idx, add]; return Xtr.iloc[keep], ytr[keep]
def squeeze(Xtr, ytr, s):
    rng = np.random.default_rng(s); neg = np.where(ytr == 0)[0]; keep = np.r_[np.where(ytr == 1)[0], rng.choice(neg, int(len(neg) * .15), replace=False)]; return Xtr.iloc[keep], ytr[keep]
def sq_over(Xtr, ytr, s):
    a, b = squeeze(Xtr, ytr, s); return oversample(a, b, s)
run("natural: none", lambda: lr(bestC)); run("natural: class weights", lambda: lr(bestC, cw="balanced")); run("natural: oversample", lambda: lr(bestC), transform_train=oversample)
run("15% negatives: none", lambda: lr(bestC), transform_train=squeeze); run("15% negatives: class weights", lambda: lr(bestC, cw="balanced"), transform_train=squeeze); run("15% negatives: oversample", lambda: lr(bestC), transform_train=sq_over)
f1 = lambda n: mean_metrics(ALL[n][0], y)["f1"]
labs = ["none", "class weights", "oversample"]; nat = [f1(f"natural: {k}") for k in labs]; sq = [f1(f"15% negatives: {k}") for k in labs]
fig, ax = plt.subplots(figsize=(6.5, 3.6)); xx = np.arange(3); ax.bar(xx - .2, nat, .38, color=BLUE, label="natural 46% negatives"); ax.bar(xx + .2, sq, .38, color=NEG, label="only 15% of negatives kept"); ax.set_xticks(xx); ax.set_xticklabels(labs); ax.set_ylim(0, 1.15); ax.set_ylabel("macro F1"); ax.legend()
for i, (a, b) in enumerate(zip(nat, sq)): ax.text(i - .2, a + .01, f"{a:.2f}", ha="center", fontsize=8); ax.text(i + .2, b + .01, f"{b:.2f}", ha="center", fontsize=8)
R["macro F1 natural, none"] = nat[0]; R["macro F1 squeezed, none"] = sq[0]; R["macro F1 squeezed, class weights"] = sq[1]
verdict("oversampling does nothing on the natural mix", abs(nat[2] - nat[0]) < .01, f"macro F1 on the natural mix: none {nat[0]:.3f}, class weights {nat[1]:.3f}, oversample {nat[2]:.3f}. With negatives cut to 15%: none {sq[0]:.3f}, class weights {sq[1]:.3f}, oversample {sq[2]:.3f}.")
rep.fig(fig, "imbalance_fixes", f"On the real 54/46 mix the three recipes score {nat[0]:.2f}, {nat[1]:.2f}, {nat[2]:.2f}: no difference worth a step. When I cut negatives to 15% the plain model falls to {sq[0]:.2f} and re-weighting recovers {sq[1]:.2f}. SMOTE-style fixes are for that case, which this file is not.", "6. Class imbalance")

# %% [markdown]
# ## 7. Learning curve and tuning grid

# %%
fr = [.1, .2, .35, .5, .75, 1.0]; lc = []
for f in fr:
    def sub(Xtr, ytr, s, f=f):
        rng = np.random.default_rng(s); keep = rng.choice(len(ytr), max(int(len(ytr) * f), 10), replace=False); return Xtr.iloc[keep], ytr[keep]
    run(f"learn {f}", (lambda: lr(bestC)), transform_train=sub); lc.append(line(f"learn {f}"))
ntrain = [int(len(y) * .8 * f) for f in fr]
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.errorbar(ntrain, [a[0] for a in lc], yerr=[[a[0] - a[1] for a in lc], [a[2] - a[0] for a in lc]], fmt="o-", color=BLUE, capsize=3); ax.set_xlabel("training reviews used"); ax.set_ylabel("held-out accuracy")
gain_last = lc[-1][0] - lc[3][0]
R["learning curve accuracy at 10% of training"] = float(lc[0][0]); R["learning curve accuracy at full training"] = float(lc[-1][0])
rep.fig(fig, "learning_curve", f"With {ntrain[0]} training reviews the model scores {lc[0][0]:.3f}; with {ntrain[-1]} it scores {lc[-1][0]:.3f}. The last doubling of data ({ntrain[3]} to {ntrain[-1]}) adds {(lc[-1][0]-lc[3][0])*100:+.1f} points, and the curve is {'still rising' if lc[-1][0]-lc[3][0] > .01 else 'flattening'}.", "7. Learning curve and tuning")

# %%
grid_C = [.3, 1, 3, 10, 30]; grid_n = [(1, 1), (1, 2)]; grid_m = [1, 2, 3]; G = np.zeros((len(grid_n) * len(grid_m), len(grid_C))); rows = []
for a, ng in enumerate(grid_n):
    for b, md in enumerate(grid_m):
        rows.append(f"{ng[0]}-{ng[1]} words, min_df {md}")
        for j, C in enumerate(grid_C):
            P, _ = cv_oof(lambda: lr(C, vec_kw=dict(ngram_range=ng, min_df=md)), X, y, groups, seeds=(0,)); G[a * len(grid_m) + b, j] = ((P[0] >= .5) == y).mean()
fig, ax = plt.subplots(figsize=(6.5, 4)); im = ax.imshow(G, cmap="viridis", aspect="auto"); ax.grid(False); ax.set_xticks(range(len(grid_C))); ax.set_xticklabels(grid_C); ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=8); ax.set_xlabel("C"); plt.colorbar(im, label="accuracy")
for (i, j), v in np.ndenumerate(G): ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7, color="white")
R["tuning grid best"] = float(G.max()); R["tuning grid worst"] = float(G.min())
rep.fig(fig, "tuning_grid", f"30 settings (C by phrase length by min_df, one shuffle): best {G.max():.3f}, worst {G.min():.3f}, a spread of {(G.max()-G.min())*100:.1f} points. {int((G >= G.max() - .01).sum())} cells are within one point of the best, so picking the single best cell is partly luck; I use the simplest setting within one standard error instead.", "7. Learning curve and tuning")

# %% [markdown]
# ## 8. Ensembles, calibration and the pick

# %%
Pw, Pc, Pn = ALL["LR words (best C)"][0], ALL["char 2-5 grams"][0], ALL["TF-IDF + Naive Bayes"][0]
ALL["average of word LR + char LR"] = ((Pw + Pc) / 2, 0); ALL["average of word LR + char LR + NB"] = ((Pw + Pc + Pn) / 3, 0)
nm = ["LR words (best C)", "char 2-5 grams", "TF-IDF + Naive Bayes", "average of word LR + char LR", "average of word LR + char LR + NB"]
fig, ax = plt.subplots(figsize=(7.5, 3.4)); m = bars(ax, nm)
dd = boot_diff(correct(ALL[nm[-1]][0], y), correct(ALL[nm[0]][0], y)); R["ensemble gain over word LR (points)"] = float(dd[0] * 100)
rep.fig(fig, "ensembles", f"Averaging word LR, character LR and naive Bayes gives {m[-1]:.3f} against {m[0]:.3f} for word LR alone: {dd[0]*100:+.1f} points (range {dd[1]*100:+.1f} to {dd[2]*100:+.1f}). {'The range covers zero, so the extra models are not worth the extra code.' if dd[1] <= 0 else 'The range is above zero, a small real gain.'}", "8. Calibration and the pick")

# %%
cands = ["LR words (best C)", "words + 2-word phrases (best C)", "words + style counts", "words + char grams", "LSA k=" + str(kbest)]
best = max(line(c)[0] for c in cands); se = lambda c: (line(c)[2] - line(c)[1]) / 3.92
pick = next(c for c in cands if line(c)[0] >= best - se(c))     # candidates are listed simplest first
R["chosen model"] = pick; R["chosen model dev accuracy"] = float(line(pick)[0]); R["chosen C"] = float(bestC)
cfg = {"pick": pick, "C": bestC, "lsa_k": kbest}; (PROJ / "reports" / "final_config.json").write_text(json.dumps(cfg))
tab = pd.DataFrame({k: line(k) for k in cands}, index=["acc", "lo", "hi"]).T; tab["fit ms"] = [ALL[k][1] * 1000 for k in cands]
fig, ax = plt.subplots(figsize=(7.5, 3.2)); ax.axis("off")
cell = [[k, f"{r.acc:.3f}", f"{r.lo:.3f} to {r.hi:.3f}", f"{r['fit ms']:.0f}", "PICKED" if k == pick else ""] for k, r in tab.iterrows()]
t = ax.table(cellText=cell, colLabels=["candidate (simplest first)", "accuracy", "95% range", "ms per fit", ""], loc="center", cellLoc="left"); t.auto_set_font_size(False); t.set_fontsize(8.5); t.scale(1, 1.5); t.auto_set_column_width(list(range(5)))
rep.fig(fig, "the_pick", f"Rule: take the simplest candidate whose accuracy is within one standard error of the best ({best:.3f}). That picks '{pick}' at {line(pick)[0]:.3f}. The rule is fixed before the exam is opened, so the exam cannot influence the choice.", "8. Calibration and the pick")

# %%
Pp = ALL[pick][0].mean(0); y_ = y
bins = np.linspace(.5, 1, 6); conf = np.maximum(Pp, 1 - Pp); hit = ((Pp >= .5) == y_)
bi = np.minimum(np.digitize(conf, bins) - 1, 4); rows = [(conf[bi == b].mean(), hit[bi == b].mean(), (bi == b).sum()) for b in range(5) if (bi == b).sum() > 0]
fig, ax = plt.subplots(figsize=(5.4, 4.4)); ax.plot([.5, 1], [.5, 1], color=GREY, ls=":"); ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", color=BLUE)
for r in rows: ax.annotate(f"n={r[2]}", (r[0], r[1]), fontsize=7, xytext=(3, -10), textcoords="offset points")
ax.set_xlabel("how sure the model says it is"); ax.set_ylabel("how often it is right")
e = ece(y_, Pp); R["dev ECE of chosen model"] = e
rep.fig(fig, "dev_calibration", f"Out-of-fold reliability on dev: the expected calibration error is {e:.3f}. On average the model says {np.mean(conf):.0%} sure and is right {np.mean(hit):.0%} of the time, so it is {'under-confident' if np.mean(hit) > np.mean(conf) + .03 else 'over-confident' if np.mean(hit) < np.mean(conf) - .03 else 'about right'}: a penalty-restrained linear model on {len(y)} reviews keeps its probabilities near the middle. Notebook 03 checks this on the exam and tries a one-line fix.", "8. Calibration and the pick")

# %%
oof = pd.DataFrame({"reviewId": dv.reviewId, "p": Pp, "y": y}); oof.to_csv(PROJ / "reports" / "dev_oof.csv", index=False)
agree = [(Pp >= .5).astype(int) == y]
wrong = (Pp >= .5).astype(int) != y
fig, ax = plt.subplots(figsize=(6.8, 3.6)); ax.hist(dv.teacher_conf[~wrong], bins=np.linspace(.5, 1, 26), alpha=.6, color=POS, label="model right", density=True); ax.hist(dv.teacher_conf[wrong], bins=np.linspace(.5, 1, 26), alpha=.6, color=NEG, label="model wrong", density=True); ax.set_yscale("log"); ax.legend(); ax.set_xlabel("teacher's confidence")
lowc = dv.teacher_conf < .99
R["dev error rate, teacher confidence under 0.99"] = float(wrong[lowc.values].mean()); R["dev error rate, teacher confidence 0.99 or more"] = float(wrong[~lowc.values].mean())
rep.fig(fig, "error_vs_teacher_conf", f"Where the teacher is less than 99% sure ({lowc.sum()} reviews) my model is wrong {wrong[lowc.values].mean():.0%} of the time; where the teacher is sure it is wrong {wrong[~lowc.values].mean():.0%}. {'The teacher is least sure exactly where my model also struggles.' if wrong[lowc.values].mean() > wrong[~lowc.values].mean() + .05 else 'Teacher doubt is only a mild warning light.'}", "8. Calibration and the pick")

# %%
tot = time.time() - T0
R["dev experiments seconds"] = float(tot)
say(f"**Part 2 in plain words.** Chosen model: **{pick}** at about **{line(pick)[0]:.1%}** on dev. Experiments took {tot:.0f} seconds. Next: open the sealed exam once.")
