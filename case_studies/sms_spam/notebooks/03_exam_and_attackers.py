# %% [markdown]
# # SMS spam, part 3: the exam, the spammer who changes wording, and what the models lean on
#
# This is the one notebook that opens the **locked exam**: 20% of the near-copy clusters, cut off in part 1. Rules I keep:
# * The four models are fitted on practice data only, and the flag thresholds come from part 2 (`results.json`, key "chosen threshold at 10-to-1"). Nothing is tuned on the exam.
# * Exam numbers come with 95% ranges from a bootstrap that redraws whole clusters (so copies of one template stay together).
#
# Then three tests beyond the exam:
# 1. **Calibration and weak spots**: do the scores mean what they say, and which kinds of message fail?
# 2. **The attack set.** Spammers adapt. I wrote 48 spam messages by hand in six styles (spaced-out digits, letter swaps, no pound sign or phone number, a friendly voice, new topics such as parcels and bank alerts, very short), plus 28 hard real messages (a friend's phone number, shouting, 'free' and 'call' in casual chat, links, real bank and booking texts). I wrote them after reading the spam patterns in part 1, and they are never used for training or tuning. I also rewrite the exam spam automatically, one habit at a time.
# 3. **Interpretation with two methods**: the weights each model learned, and what happens to the score when I delete a word from a message.
#
# Glossary: **Bootstrap** = redraw the exam again and again (with repeats) to see how much a number would wiggle. **Calibration** = whether a score of 0.8 means about 80% of such messages are spam. **Platt scaling** = fit a small logistic curve that maps raw scores to calibrated ones. **Hardened** = trained with extra rewritten spam copies added.

# %%
import sys, pathlib, warnings, re
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve, brier_score_loss
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, wilson, Results, NJOBS
import models as M, attack as A
from models import C_BLOCK, C_MISS
from data import load, split_exam, folds, prep, pct, SEED
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
HAM, SPAM = "#5c7c8a", "#c0504d"
COL = {"Naive Bayes": "#4c78a8", "Logistic regression": "#f58518", "Logistic regression (letters)": "#54a24b", "Boosted trees": "#b279a2"}
d = load(); dev_i, exam_i = split_exam(d)
dv = d.iloc[dev_i].reset_index(drop=True); ex = d.iloc[exam_i].reset_index(drop=True)
assert not set(dv.cluster) & set(ex.cluster), "a cluster sits on both sides"
F = folds(dv, 5)
zoo = M.zoo(NJOBS); names = list(zoo)
if rep.res.get("chosen threshold at 10-to-1") is None or not set(names) <= set(rep.res["chosen threshold at 10-to-1"]):
    raise SystemExit("run part 2 first (it saves the thresholds)")
TH = R["chosen threshold at 10-to-1"]; main = R["main model"]
fit = {k: clone(m).fit(dv.text, dv.y) for k, m in zoo.items()}
S = {k: M.score(fit[k], ex.text) for k in names}; yx = ex.y.values
print("smoke run" if SMOKE else "full run", "| exam rows", len(ex), "| exam spam", int(yx.sum()), "| main model:", main)

# %% [markdown]
# ## 1. The exam, opened once

# %%
fig, ax = plt.subplots(figsize=(7.5, 5))
for k in names:
    f_, t_, _ = roc_curve(yx, S[k]); ax.plot(np.clip(f_, 5e-4, 1), t_, color=COL[k], lw=2, label=f"{k} (AUC {roc_auc_score(yx, S[k]):.4f})")
    tp, fp, fn, tn = M.confusion(yx, S[k], TH[k]); ax.scatter([max(fp / (fp + tn), 5e-4)], [tp / (tp + fn)], color=COL[k], s=70, edgecolor="k", zorder=4)
ax.set_xscale("log"); ax.set_xlim(5e-4, 1); ax.set_ylim(.5, 1.01); ax.set_xlabel("false-block rate (log scale)"); ax.set_ylabel("catch rate"); ax.legend(fontsize=7, loc="lower right")
ex_auc = {k: float(roc_auc_score(yx, S[k])) for k in names}; R["exam AUC"] = ex_auc
rep.fig(fig, "exam_roc", f"Exam ROC curves on a log false-block axis; dots mark the frozen thresholds from part 2. Exam AUC: " + ", ".join(f"{k} {v:.4f}" for k, v in ex_auc.items()) + ".", "1. The exam")

# %%
rows = {}
for k in names:
    tp, fp, fn, tn = M.confusion(yx, S[k], TH[k]); rows[k] = dict(catch=tp / (tp + fn), block=fp / (fp + tn), cost=M.cost_per_1000(yx, S[k], TH[k]), tp=tp, fp=fp, fn=fn, tn=tn)
E_ = pd.DataFrame(rows).T
nospam_x = 1000 * C_MISS * yx.mean(); R["exam catch"] = E_.catch.to_dict(); R["exam false-block rate"] = E_.block.to_dict(); R["exam cost per 1,000"] = E_.cost.to_dict(); R["exam confusion (caught, blocked real, missed, passed real)"] = {k: [int(rows[k][c]) for c in ("tp", "fp", "fn", "tn")] for k in names}
R["exam cost per 1,000, block nothing"] = nospam_x; R["exam messages"] = len(ex); R["exam spam"] = int(yx.sum())
pcost = R["practice cost at chosen threshold"]
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
for ax, c, t in zip(axs, ["catch", "block", "cost"], ["spam caught", "real messages blocked", "cost per 1,000 messages"]):
    ax.barh(names, E_[c], color=[COL[k] for k in names]); ax.invert_yaxis(); ax.set_xlabel(t); ax.xaxis.set_major_locator(plt.MaxNLocator(4))
    for i, v in enumerate(E_[c]): ax.text(v, i, f" {v:.3f}" if c != "cost" else f" {v:.1f}", va="center", fontsize=8)
for ax in axs[1:]: ax.set_yticklabels([])
rep.fig(fig, "exam_scoreboard", f"At the frozen thresholds the exam catch rates are " + ", ".join(f"{k} {pct(v)}" for k, v in E_.catch.items()) + f"; cost per 1,000 ranges from {E_.cost.min():.1f} to {E_.cost.max():.1f}, against {nospam_x:.1f} for blocking nothing. Practice cost for the main model was {pcost[main]:.1f}.", "1. The exam")
verdict("the main model beats 'block nothing' on the exam", E_.cost[main] < nospam_x, f"{E_.cost[main]:.1f} against {nospam_x:.1f} per 1,000 messages.")

# %% [markdown]
# ## 2. How much would these numbers wiggle? Bootstrap over clusters

# %%
B = 100 if SMOKE else 400; rs = np.random.RandomState(SEED)
cl_ids = ex.cluster.values; uc, inv = np.unique(cl_ids, return_inverse=True)
def cl_counts(k):
    f = S[k] >= TH[k]; out = np.zeros((len(uc), 4))
    for j, m in enumerate([(yx == 1) & f, (yx == 0) & f, (yx == 1) & ~f, (yx == 0) & ~f]): out[:, j] = np.bincount(inv, weights=m, minlength=len(uc))
    return out
CC = {k: cl_counts(k) for k in names}; idx = rs.randint(len(uc), size=(B, len(uc)))
def boot(k):
    s = CC[k][idx].sum(1); tp, fp, fn, tn = s.T
    return tp / (tp + fn), fp / (fp + tn), 1000 * (C_BLOCK * fp + C_MISS * fn) / s.sum(1)
BT = {k: boot(k) for k in names}
rng = {k: [np.percentile(v, [2.5, 97.5]) for v in BT[k]] for k in names}
R["exam bootstrap 95% ranges (catch, false-block, cost)"] = {k: [[float(a) for a in r] for r in rng[k]] for k in names}
fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
for ci, (ax, t) in enumerate(zip(axs, ["spam caught", "real messages blocked", "cost per 1,000 messages"])):
    for i, k in enumerate(names):
        mid = [E_.catch, E_.block, E_.cost][ci][k]; lo, hi = rng[k][ci]; ax.errorbar(mid, i, xerr=[[max(mid - lo, 0)], [max(hi - mid, 0)]], fmt="o", color=COL[k], capsize=4)
    ax.set_yticks(range(len(names))); ax.set_yticklabels(names if ci == 0 else [], fontsize=8); ax.invert_yaxis(); ax.set_xlabel(t)
w_main = rng[main][2]
rep.fig(fig, "exam_ranges", f"95% ranges from {B} cluster-level bootstrap draws. Main model ({main}): catch {pct(E_.catch[main])} (range {pct(rng[main][0][0])} to {pct(rng[main][0][1])}), cost {E_.cost[main]:.1f} (range {w_main[0]:.1f} to {w_main[1]:.1f}). The exam is small, so the ranges are wide.", "2. Ranges")

# %%
diff = {k: BT[k][2] - BT[main][2] for k in names if k != main}
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, (k, v) in enumerate(diff.items()):
    lo, hi = np.percentile(v, [2.5, 97.5]); ax.errorbar(v.mean(), i, xerr=[[v.mean() - lo], [hi - v.mean()]], fmt="o", color=COL[k], capsize=4)
ax.axvline(0, color="k", lw=.8); ax.set_yticks(range(len(diff))); ax.set_yticklabels(list(diff)); ax.set_xlabel(f"cost per 1,000 of this model minus cost of {main} (positive = main is cheaper)"); ax.invert_yaxis()
sig = [k for k, v in diff.items() if np.percentile(v, 2.5) > 0]
R["models clearly worse than the main model on the exam (range above 0)"] = sig
rep.fig(fig, "paired_cost_gap", f"Paired cost gaps against {main} over the same bootstrap draws. " + (f"The range sits entirely above zero for: {', '.join(sig)}." if sig else "Every range crosses zero, so the exam cannot rank the main model above the others."), "2. Ranges")

# %% [markdown]
# ## 3. Calibration
# **Guess:** naive Bayes pushes scores to 0 and 1 (over-confident), the boosted model is closer to honest, and a Platt curve fitted on practice scores helps naive Bayes most.

# %%
PO = {k: M.oof(zoo[k], dv.text, dv.y.values, F)[0] for k in names}
def logit(p): p = np.clip(p, 1e-6, 1 - 1e-6); return np.log(p / (1 - p)).reshape(-1, 1)
plat = {k: LogisticRegression(C=1e6, max_iter=500).fit(logit(PO[k]), dv.y.values) for k in names}
Sc = {k: plat[k].predict_proba(logit(S[k]))[:, 1] for k in names}
bs0 = {k: brier_score_loss(yx, S[k]) for k in names}; bs1 = {k: brier_score_loss(yx, Sc[k]) for k in names}
R["exam Brier score raw"] = bs0; R["exam Brier score after Platt scaling"] = bs1
fig, axs = plt.subplots(1, 4, figsize=(14, 3.6), sharey=True); bins = np.linspace(0, 1, 11)
for ax, k in zip(axs, names):
    b = np.digitize(S[k], bins[1:-1]); xs, ys, ns = [], [], []
    for j in range(10):
        m = b == j
        if m.sum() >= 3: xs.append(S[k][m].mean()); ys.append(yx[m].mean()); ns.append(m.sum())
    ax.plot([0, 1], [0, 1], "k--", lw=.8); ax.scatter(xs, ys, s=np.sqrt(ns) * 8, color=COL[k]); ax.plot(xs, ys, color=COL[k]); ax.set_title(k, fontsize=8); ax.set_xlabel("mean score in bin")
axs[0].set_ylabel("share of the bin that is spam")
rep.fig(fig, "calibration_raw", f"Reliability on the exam (dot size shows how many messages sit in the bin; bins with under 3 messages are hidden). Brier score (lower is better): " + ", ".join(f"{k} {v:.4f}" for k, v in bs0.items()) + ".", "3. Calibration")

# %%
fig, ax = plt.subplots(figsize=(8, 3.8)); xx = np.arange(len(names)); w = .38
ax.bar(xx - w/2, [bs0[k] for k in names], w, color="#9aa5ab", label="raw scores"); ax.bar(xx + w/2, [bs1[k] for k in names], w, color="#2f4858", label="after Platt scaling fitted on practice scores")
ax.set_xticks(xx); ax.set_xticklabels([k.replace(" ", "\n") for k in names], fontsize=8); ax.set_ylabel("Brier score on the exam (lower is better)"); ax.legend(fontsize=8)
gain = {k: bs0[k] - bs1[k] for k in names}; gb = max(gain, key=gain.get)
rep.fig(fig, "calibration_fix", f"Platt scaling changes the exam Brier score by " + ", ".join(f"{k} {-v:+.4f}" for k, v in gain.items()) + f" (negative means better). The biggest improvement is for {gb}.", "3. Calibration")
verdict("Platt scaling helps naive Bayes most", gb == "Naive Bayes", f"largest improvement is {gb} ({gain[gb]:.4f}); naive Bayes improved by {gain['Naive Bayes']:.4f}.")

# %% [markdown]
# ## 4. Where does the main model fail?
# Everything in this section uses the main model's frozen threshold, and 95% Wilson ranges because the groups are small.

# %%
tm = TH[main]; flag = S[main] >= tm; txt = ex.text
def rate(mask, cls):
    m = mask & (yx == cls); k = int((flag & m).sum()); n = int(m.sum()); lo, hi = wilson(k, n); return k / max(n, 1), float(lo), float(hi), n
bands = [(0, 30), (30, 60), (60, 100), (100, 140), (140, 10000)]
L = txt.str.len().values; lab = ["under 30", "30-59", "60-99", "100-139", "140+"]
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharex=True)
for ax, cls, t, c in [(axs[0], 1, "spam caught", SPAM), (axs[1], 0, "real messages blocked", HAM)]:
    res = [rate((L >= a) & (L < b), cls) for a, b in bands]; p = np.array([r[0] for r in res]); lo = np.array([r[1] for r in res]); hi = np.array([r[2] for r in res])
    ax.bar(range(len(bands)), p, color=c, yerr=[np.clip(p - lo, 0, None), np.clip(hi - p, 0, None)], capsize=3)
    for i, r in enumerate(res): ax.text(i, 0.02, f"n={r[3]}", ha="center", fontsize=7, color="white" if p[i] > .15 else "black")
    ax.set_xticks(range(len(bands))); ax.set_xticklabels(lab); ax.set_xlabel("message length in characters"); ax.set_ylabel(t)
R["exam: catch by length band"] = {l: float(rate((L >= a) & (L < b), 1)[0]) for l, (a, b) in zip(lab, bands)}; R["exam: false-block by length band"] = {l: float(rate((L >= a) & (L < b), 0)[0]) for l, (a, b) in zip(lab, bands)}
rep.fig(fig, "length_bands", f"Main model by message length. Spam catch ranges from {pct(min(R['exam: catch by length band'].values()))} to {pct(max(R['exam: catch by length band'].values()))} across bands, and the false-block rate from {pct(min(R['exam: false-block by length band'].values()))} to {pct(max(R['exam: false-block by length band'].values()))}.", "4. Weak spots")

# %%
tl = pd.DataFrame({"long number": txt.str.contains(r"\d{5,}"), "money sign": txt.str.contains(r"[£$€]|(?<!\w)\?\d"), "link": txt.str.contains(r"https?://|www\.|\.com|\.co\.uk"), "shouting word": txt.str.contains(r"\b[A-Z]{4,}\b")})
nt = tl.sum(1).values
res = [rate(nt == i, 1) for i in range(5)]; p = np.array([r[0] for r in res]); lo = np.array([r[1] for r in res]); hi = np.array([r[2] for r in res]); ns_ = [r[3] for r in res]
fig, ax = plt.subplots(figsize=(7.5, 3.8)); ax.bar(range(5), p, color=SPAM, yerr=[np.clip(p - lo, 0, None), np.clip(hi - p, 0, None)], capsize=3)
for i, n in enumerate(ns_): ax.text(i, .02, f"n={n}", ha="center", fontsize=7)
ax.set_xlabel("number of tells in the spam message (long number, money sign, link, shouting)"); ax.set_ylabel("spam caught"); ax.set_xticks(range(5))
R["exam: spam catch by number of tells"] = [float(v) for v in p]
rep.fig(fig, "catch_by_tells", f"Spam with no tell is caught {pct(p[0])} of the time (n={ns_[0]}); spam with two tells {pct(p[2])} (n={ns_[2]}). Where n is tiny the range is wide, so read the bars with the ranges.", "4. Weak spots")

# %%
low = txt.str.lower().str.findall(r"[a-zü']+").map(lambda s: bool(set(s) & set(M.SLANG))).values
groups = {"has a long number": tl["long number"].values, "shouts": tl["shouting word"].values, "has a link": tl["link"].values, "20 characters or fewer": L <= 20, "uses slang": low, "plain (none of these)": ~(tl.any(axis=1).values | (L <= 20) | low)}
res = {g: rate(m, 0) for g, m in groups.items()}
fig, ax = plt.subplots(figsize=(8.5, 4)); yy = np.arange(len(res)); p = np.array([r[0] for r in res.values()]); lo = np.array([r[1] for r in res.values()]); hi = np.array([r[2] for r in res.values()])
ax.barh(yy, p, color=HAM, xerr=[np.clip(p - lo, 0, None), np.clip(hi - p, 0, None)], capsize=3); ax.set_yticks(yy); ax.set_yticklabels([f"{g} (n={r[3]})" for g, r in res.items()], fontsize=8); ax.invert_yaxis(); ax.set_xlabel("real messages blocked")
R["exam: false-block rate by kind of real message"] = {g: float(r[0]) for g, r in res.items()}
worst = max(res, key=lambda g: res[g][0])
_hi = max(r[0] for r in res.values())
rep.fig(fig, "false_blocks_by_kind", ("False-block rate among real messages, by kind. " + (f"Highest: '{worst}' at {pct(res[worst][0])} (n={res[worst][3]}). Lowest: '{min(res, key=lambda g: res[g][0])}' at {pct(min(r[0] for r in res.values()))}." if _hi > 0 else "The main model blocked no real exam message of any of these kinds, so every bar is empty; the group sizes are in the labels.")), "4. Weak spots")

# %%
miss = ex[(yx == 1) & ~flag].assign(score=S[main][(yx == 1) & ~flag]).sort_values("score").head(8); fb = ex[(yx == 0) & flag].assign(score=S[main][(yx == 0) & flag]).sort_values("score", ascending=False).head(8)
fig, axs = plt.subplots(2, 1, figsize=(11, 6.2))
for ax, tab, ttl in [(axs[0], miss, f"Missed spam, lowest score first ({int(((yx==1)&~flag).sum())} in all)"), (axs[1], fb, f"Blocked real messages, highest score first ({int(((yx==0)&flag).sum())} in all)")]:
    ax.axis("off"); ax.set_title(ttl, fontsize=9, loc="left")
    if not len(tab): ax.text(0.01, 0.5, "none on the exam", fontsize=9)
    if len(tab): t = ax.table(cellText=[[f"{s:.2f}", x[:120] + ("..." if len(x) > 120 else "")] for s, x in zip(tab.score, tab.text)], colLabels=["score", "text"], loc="center", cellLoc="left", colWidths=[.06, .94]); t.auto_set_font_size(False); t.set_fontsize(7); t.scale(1, 1.3)
R["exam: missed spam (main model)"] = int(((yx == 1) & ~flag).sum()); R["exam: blocked real messages (main model)"] = int(((yx == 0) & flag).sum())
rep.fig(fig, "mistakes_read", f"The mistakes of the main model on the exam, read in full: {R['exam: missed spam (main model)']} missed spam and {R['exam: blocked real messages (main model)']} blocked real messages. The longest lists are cut to 8 rows.", "4. Weak spots")

# %% [markdown]
# ## 5. The attack set: spammers change wording
# **Guess:** a filter trained on 2004-style spam loses a lot of catch rate when the spam avoids the old habits, and the letter-groups model resists letter swaps better than the word models.

# %%
hw = pd.DataFrame(A.handwritten(), columns=["habit", "y", "text"]); hs = {k: M.score(fit[k], hw.text) for k in names}
R["attack set size (spam, real)"] = [int((hw.y == 1).sum()), int((hw.y == 0).sum())]
sp_ = hw[hw.y == 1]; styles = list(dict.fromkeys(sp_.habit)); hstyles = list(dict.fromkeys(hw[hw.y == 0].habit))
cat = pd.DataFrame({k: [((hs[k] >= TH[k]) & (hw.y == 1) & (hw.habit == s)).sum() / ((hw.y == 1) & (hw.habit == s)).sum() for s in styles] for k in names}, index=styles)
fig, ax = plt.subplots(figsize=(8, 4.4)); im = ax.imshow(cat.values, cmap="RdYlGn", vmin=0, vmax=1); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8, rotation=30, ha="right"); ax.set_yticks(range(len(styles))); ax.set_yticklabels(styles)
for i in range(len(styles)):
    for j in range(len(names)): ax.text(j, i, f"{cat.values[i,j]:.0%}", ha="center", va="center", fontsize=9)
fig.colorbar(im, ax=ax, label="share of the 8 spam messages caught")
R["attack: hand-written spam catch by style"] = {k: [float(v) for v in cat[k]] for k in names}
allc = {k: float(((hs[k] >= TH[k]) & (hw.y == 1)).sum() / (hw.y == 1).sum()) for k in names}; R["attack: hand-written spam catch overall"] = allc
rep.fig(fig, "attack_by_style", f"Share of the hand-written spam each model catches at its frozen threshold. Overall: " + ", ".join(f"{k} {pct(v)}" for k, v in allc.items()) + f"; the exam catch rates were {pct(E_.catch.min())} to {pct(E_.catch.max())}. Hardest style for {main}: '{cat[main].idxmin()}' at {pct(cat[main].min())}.", "5. The attack set")
verdict("attack spam is caught clearly less often than exam spam (main model)", allc[main] < E_.catch[main] - .1, f"{pct(allc[main])} against {pct(E_.catch[main])}.")

# %%
fbh = pd.DataFrame({k: [((hs[k] >= TH[k]) & (hw.y == 0) & (hw.habit == s)).sum() / ((hw.y == 0) & (hw.habit == s)).sum() for s in hstyles] for k in names}, index=hstyles)
fig, ax = plt.subplots(figsize=(8, 3.8)); im = ax.imshow(fbh.values, cmap="Reds", vmin=0, vmax=1); ax.set_xticks(range(len(names))); ax.set_xticklabels([k.replace(" ", "\n") for k in names], fontsize=8); ax.set_yticks(range(len(hstyles))); ax.set_yticklabels(hstyles, fontsize=8)
for i in range(len(hstyles)):
    for j in range(len(names)): ax.text(j, i, f"{fbh.values[i,j]:.0%}", ha="center", va="center", fontsize=9)
fig.colorbar(im, ax=ax, label="share of these real messages blocked")
fb_all = {k: float(((hs[k] >= TH[k]) & (hw.y == 0)).sum() / (hw.y == 0).sum()) for k in names}; R["attack: hard real messages blocked overall"] = fb_all
R["attack: hard real messages blocked by style"] = {k: [float(v) for v in fbh[k]] for k in names}
rep.fig(fig, "hard_real_blocked", f"Share of the 28 hard real messages each model blocks. Overall: " + ", ".join(f"{k} {pct(v)}" for k, v in fb_all.items()) + f". On the exam the same models block {pct(E_.block.min())} to {pct(E_.block.max())} of real messages.", "5. The attack set")

# %%
fig, ax = plt.subplots(figsize=(8.5, 4)); xx = np.arange(len(names)); w = .27
ax.bar(xx - w, E_.catch, w, color="#2f4858", label="exam spam"); ax.bar(xx, [allc[k] for k in names], w, color=SPAM, label="hand-written attack spam"); ax.bar(xx + w, [fb_all[k] for k in names], w, color=HAM, label="hard real messages blocked")
ax.set_xticks(xx); ax.set_xticklabels([k.replace(" ", "\n") for k in names], fontsize=8); ax.set_ylabel("share"); ax.legend(fontsize=7)
drop = {k: E_.catch[k] - allc[k] for k in names}
rep.fig(fig, "attack_summary", f"Catch rate falls from the exam to the attack set by " + ", ".join(f"{k} {100*v:.0f} points" for k, v in drop.items()) + ". The attack set is small (48 spam, 28 real), so differences of a few messages are noise.", "5. The attack set")

# %%
rw = dict(A.REWRITES); chain = lambda t: A.chatty(A.no_punct(A.lower_all(A.no_money(A.no_number(A.leet(t))))))
rw["all combined"] = chain
exs = ex[ex.y == 1].text
mech = pd.DataFrame({k: [(M.score(fit[k], exs.map(f)) >= TH[k]).mean() for f in rw.values()] for k in names}, index=list(rw))
mech.loc["no change"] = [(S[k][yx == 1] >= TH[k]).mean() for k in names]; mech = mech.loc[["no change"] + list(rw)]
fig, ax = plt.subplots(figsize=(8.5, 5)); im = ax.imshow(mech.values, cmap="RdYlGn", vmin=0, vmax=1); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8, rotation=30, ha="right"); ax.set_yticks(range(len(mech))); ax.set_yticklabels(mech.index)
for i in range(len(mech)):
    for j in range(len(names)): ax.text(j, i, f"{mech.values[i,j]:.0%}", ha="center", va="center", fontsize=8)
fig.colorbar(im, ax=ax, label="share of exam spam still caught")
R["attack: automatic rewrites, catch rate"] = {k: [float(v) for v in mech[k]] for k in names}; R["attack: rewrite rows"] = list(mech.index)
_m1 = mech.drop(["no change", "all combined"]); _r, _c = np.unravel_index(_m1.values.argmin(), _m1.shape)
rep.fig(fig, "attack_rewrites", f"Exam spam after one automatic rewrite at a time. The most damaging single rewrite is '{_m1.index[_r]}' against {_m1.columns[_c]}, which keeps only {pct(_m1.values.min())} caught. All rewrites together leave {pct(mech.loc['all combined', main])} for {main}.", "5. The attack set")

# %%
fig, ax = plt.subplots(figsize=(8, 4)); bb = np.linspace(0, 1, 26)
ax.hist(S[main][yx == 1], bins=bb, color="#2f4858", alpha=.6, density=True, label="exam spam"); ax.hist(hs[main][hw.y.values == 1], bins=bb, color=SPAM, alpha=.6, density=True, label="attack spam"); ax.hist(hs[main][hw.y.values == 0], bins=bb, color=HAM, alpha=.6, density=True, label="hard real")
ax.axvline(TH[main], color="k", ls="--"); ax.set_xlabel(f"spam score from {main}"); ax.set_ylabel("density"); ax.legend(fontsize=8)
rep.fig(fig, "attack_scores", f"Score distribution of the main model. Median score: exam spam {np.median(S[main][yx==1]):.2f}, attack spam {np.median(hs[main][hw.y.values==1]):.2f}, hard real messages {np.median(hs[main][hw.y.values==0]):.2f}; the dashed line is the frozen threshold {TH[main]:.2f}.", "5. The attack set")

# %% [markdown]
# ## 6. Hardening: train on rewritten spam, then test on the hand-written set
# For each practice spam message I add two rewritten copies (a random mix of the automatic rewrites). The copies are only ever added to training folds. The thresholds are chosen again from out-of-fold scores of the hardened model. The **hand-written** attack set was never used, so it stays a fair test. The automatic rewrites are in training now, so the automatic-rewrite row is no longer a fair test.

# %%
fns = list(A.REWRITES.values()); rs2 = np.random.RandomState(SEED)
def augment(texts, labels, copies=2):
    t2, y2 = list(texts), list(labels)
    for t, l in zip(texts, labels):
        if l == 1:
            for _ in range(copies):
                s = t
                for f in rs2.choice(len(fns), size=rs2.randint(1, 4), replace=False): s = fns[f](s)
                t2.append(s); y2.append(1)
    return pd.Series(t2), np.array(y2)
def fit_aug(m, texts, labels):
    a, b = augment(list(texts), list(labels)); return clone(m).fit(a, b)
Xd, yd = dv.text.reset_index(drop=True), dv.y.values
HP, HFIT, HTH = {}, {}, {}
with stage("hardened training", 900):
    for k in names:
        p = np.zeros(len(yd))
        for a, b in F: p[b] = M.score(fit_aug(zoo[k], Xd.iloc[a], yd[a]), Xd.iloc[b])
        HTH[k] = M.best_threshold(yd, p, C_BLOCK)[0]; HFIT[k] = fit_aug(zoo[k], Xd, yd)
Sh = {k: M.score(HFIT[k], ex.text) for k in names}; hh = {k: M.score(HFIT[k], hw.text) for k in names}
h_catch = {k: float((hh[k][hw.y.values == 1] >= HTH[k]).mean()) for k in names}; h_fb = {k: float((hh[k][hw.y.values == 0] >= HTH[k]).mean()) for k in names}
e_catch = {k: float((Sh[k][yx == 1] >= HTH[k]).mean()) for k in names}; e_block = {k: float((Sh[k][yx == 0] >= HTH[k]).mean()) for k in names}
e_cost = {k: M.cost_per_1000(yx, Sh[k], HTH[k]) for k in names}
R["hardened: threshold"] = HTH; R["hardened: exam catch"] = e_catch; R["hardened: exam false-block rate"] = e_block; R["hardened: exam cost per 1,000"] = e_cost
R["hardened: attack spam catch"] = h_catch; R["hardened: hard real blocked"] = h_fb
fig, axs = plt.subplots(1, 2, figsize=(12, 4)); xx = np.arange(len(names)); w = .38
axs[0].bar(xx - w/2, [allc[k] for k in names], w, color="#9aa5ab", label="original"); axs[0].bar(xx + w/2, [h_catch[k] for k in names], w, color="#2f4858", label="hardened")
axs[0].set_title("hand-written attack spam caught", fontsize=9)
axs[1].bar(xx - w/2, [fb_all[k] for k in names], w, color="#9aa5ab", label="original"); axs[1].bar(xx + w/2, [h_fb[k] for k in names], w, color="#2f4858", label="hardened")
axs[1].set_title("hard real messages blocked", fontsize=9)
for ax in axs: ax.set_xticks(xx); ax.set_xticklabels([k.replace(" ", "\n") for k in names], fontsize=8); ax.legend(fontsize=8)
gain = {k: h_catch[k] - allc[k] for k in names}
rep.fig(fig, "hardening_effect", f"Hardening changes the hand-written attack catch rate by " + ", ".join(f"{k} {100*v:+.0f} points" for k, v in gain.items()) + f", and the hard-real false-block rate of the main model from {pct(fb_all[main])} to {pct(h_fb[main])}.", "6. Hardening")

# %%
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), layout="constrained")
for ax, o, hv, t in [(axs[0], dict(E_.catch), e_catch, "exam spam caught"), (axs[1], dict(E_.block), e_block, "exam real messages blocked"), (axs[2], dict(E_.cost), e_cost, "exam cost per 1,000")]:
    ax.bar(xx - w/2, [o[k] for k in names], w, color="#9aa5ab", label="original"); ax.bar(xx + w/2, [hv[k] for k in names], w, color="#2f4858", label="hardened"); ax.set_xticks(xx); ax.set_xticklabels([k.replace(" ", "\n") for k in names], fontsize=7); ax.set_ylabel(t)
axs[0].legend(fontsize=8)
cost_up = {k: e_cost[k] - E_.cost[k] for k in names}
R["hardening: exam cost change"] = cost_up
rep.fig(fig, "hardening_price", f"What hardening costs on the clean exam: cost per 1,000 changes by " + ", ".join(f"{k} {v:+.1f}" for k, v in cost_up.items()) + ".", "6. Hardening")
verdict("hardening lifts the main model's attack catch rate without raising its exam cost by more than 2 per 1,000", gain[main] > 0 and cost_up[main] <= 2, f"attack catch {100*gain[main]:+.0f} points, exam cost {cost_up[main]:+.1f}.")

# %% [markdown]
# ## 7. What does each model lean on? Method 1: the weights it learned
# For naive Bayes I use the log of how much likelier a word is in spam than in real messages. For logistic regression the weight of each word. For the boosted model the total gain of every split on that word. For the letter-group model the weights of letter groups (a leading or trailing space shows as a word edge).

# %%
vec_nb = fit["Naive Bayes"][0]; nb_names = vec_nb.get_feature_names_out(); nb_w = fit["Naive Bayes"][1].feature_log_prob_[1] - fit["Naive Bayes"][1].feature_log_prob_[0]
vec_lr = fit["Logistic regression"][0]; lr_names = vec_lr.get_feature_names_out(); lr_w = fit["Logistic regression"][1].coef_[0]
vec_ch = fit["Logistic regression (letters)"][0]; ch_names = vec_ch.get_feature_names_out(); ch_w = fit["Logistic regression (letters)"][1].coef_[0]
un = fit["Boosted trees"][0]; bw_names = np.r_[un.transformer_list[0][1].get_feature_names_out(), M.Handmade.names]; bw = fit["Boosted trees"][1].booster_.feature_importance("gain")
W = {"Naive Bayes": (nb_names, nb_w, "log-ratio"), "Logistic regression": (lr_names, lr_w, "weight"), "Logistic regression (letters)": (ch_names, ch_w, "weight"), "Boosted trees": (bw_names, bw / bw.sum(), "share of total gain")}
TOP = {k: list(W[k][0][np.argsort(-np.abs(W[k][1]) if k == "Boosted trees" else -W[k][1])[:12]]) for k in names}
R["top spam features by model (method 1)"] = TOP
fig, axs = plt.subplots(1, 4, figsize=(16, 4.4))
for ax, k in zip(axs, names):
    nm, w_, lab_ = W[k]; o = np.argsort(-np.abs(w_) if k == "Boosted trees" else -w_)[:12][::-1]
    ax.barh([repr(x) if k.endswith("(letters)") else x for x in nm[o]], w_[o], color=COL[k]); ax.set_title(k, fontsize=9); ax.set_xlabel(lab_); ax.tick_params(axis="y", labelsize=8)
fig.subplots_adjust(wspace=.7)
rep.fig(fig, "top_words_by_model", "The 12 features each model leans on most (spam side). Naive Bayes, logistic regression and the boosted model read words and number shapes (longnum, shortcode, moneytoken, urltoken, smallnum stand for long numbers, 5-digit codes, money amounts, links and short numbers). The letter model reads letter groups. Top five: " + "; ".join(f"{k}: {', '.join(str(x) for x in TOP[k][:5])}" for k in names) + ".", "7. Interpretation")

# %%
top30 = {k: set(list(W[k][0][np.argsort(-np.abs(W[k][1]) if k == "Boosted trees" else -W[k][1])[:30]])) for k in names[:2] + names[3:]}
nm3 = list(top30); J = np.array([[len(top30[a] & top30[b]) / len(top30[a] | top30[b]) for b in nm3] for a in nm3])
fig, ax = plt.subplots(figsize=(5.8, 4.8)); im = ax.imshow(J, cmap="Blues", vmin=0, vmax=1); ax.set_xticks(range(3)); ax.set_xticklabels([k.replace(" ", "\n") for k in nm3], fontsize=8); ax.set_yticks(range(3)); ax.set_yticklabels(nm3, fontsize=8)
for i in range(3):
    for j in range(3): ax.text(j, i, f"{J[i,j]:.2f}", ha="center", va="center", color="white" if J[i, j] > .5 else "black")
fig.colorbar(im, ax=ax, label="overlap of top-30 lists (1 = same list)")
R["top-30 overlap (word models)"] = {f"{a} / {b}": float(J[i, j]) for i, a in enumerate(nm3) for j, b in enumerate(nm3) if i < j}
shared = set.intersection(*top30.values())
rep.fig(fig, "top_overlap", f"Overlap of the three word models' top-30 lists. Lowest pair: {nm3[np.unravel_index(np.where(np.eye(3,dtype=bool),9,J).argmin(), J.shape)[0]]} and {nm3[np.unravel_index(np.where(np.eye(3,dtype=bool),9,J).argmin(), J.shape)[1]]} at {np.where(np.eye(3,dtype=bool),9,J).min():.2f}. Features in all three lists: {len(shared)}" + (f" ({', '.join(sorted(shared)[:6])})." if shared else "."), "7. Interpretation")

# %% [markdown]
# ## 8. Method 2: delete the word and watch the score
# For each candidate word I delete it from every exam spam message that contains it and record how far the model's spam score drops on average. A word the model really leans on makes a big drop. The candidates are the strongest word features from method 1, plus the number shapes (which I delete with a pattern).

# %%
cand = []
for k in ["Naive Bayes", "Logistic regression", "Boosted trees"]:
    for w_ in TOP[k]:
        if re.fullmatch(r"[a-z]+", str(w_)) and w_ not in cand and w_ not in ("longnum", "moneytoken", "urltoken", "shortcode", "smallnum", "poundsign"): cand.append(w_)
cand = cand[:18]
pats = {w_: re.compile(r"\b" + re.escape(w_) + r"\b", re.I) for w_ in cand}
pats.update({"[long number]": re.compile(r"\b\d{9,}\b"), "[5-digit code]": re.compile(r"\b\d{5}\b"), "[money amount]": re.compile(r"(?:[£$€]|(?<!\w)\?(?=\d))\s?\d[\d,.]*|\b\d+\s?p\b"), "[link]": re.compile(r"(?:https?://|www\.)\S+|\b\S+\.(?:com|co\.uk)\b\S*")})
spx = ex[ex.y == 1].text.reset_index(drop=True); base = {k: M.score(fit[k], spx) for k in names}
drop_tab = pd.DataFrame(np.nan, index=list(pats), columns=names); cnt_ = {}
for w_, rx in pats.items():
    has = spx.map(lambda t: bool(rx.search(t))).values; cnt_[w_] = int(has.sum())
    if has.sum() >= 3:
        mod = spx[has].map(lambda t: re.sub(r"\s{2,}", " ", rx.sub(" ", t)))
        for k in names: drop_tab.loc[w_, k] = (base[k][has] - M.score(fit[k], mod)).mean()
drop_tab = drop_tab.dropna(how="all"); R["word deletion: mean score drop"] = {k: {w_: float(drop_tab.loc[w_, k]) for w_ in drop_tab.index} for k in names}
o = drop_tab.mean(axis=1).sort_values(ascending=False).index; drop_tab = drop_tab.loc[o]
fig, ax = plt.subplots(figsize=(8, 0.34 * len(drop_tab) + 1.6)); im = ax.imshow(drop_tab.values, cmap="Reds", vmin=0, vmax=max(.05, np.nanmax(drop_tab.values))); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, fontsize=8, rotation=30, ha="right")
ax.set_yticks(range(len(drop_tab))); ax.set_yticklabels([f"{w_} (n={cnt_[w_]})" for w_ in drop_tab.index], fontsize=8); fig.colorbar(im, ax=ax, label="mean fall in spam score when the word is deleted")
for i in range(len(drop_tab)):
    for j in range(len(names)):
        v = drop_tab.values[i, j]
        if not np.isnan(v): ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7)
rep.fig(fig, "word_deletion", f"Mean fall in spam score on the exam spam that contains the word. Biggest average drop across models: '{drop_tab.index[0]}' ({drop_tab.mean(axis=1).iloc[0]:.2f}); the model most sensitive to deleting words overall is {drop_tab.mean().idxmax()}.", "8. Interpretation")

# %%
comp = pd.DataFrame({"weight": pd.Series(lr_w, index=lr_names)}).reindex([w_ for w_ in drop_tab.index if w_ in set(lr_names)]); comp["drop"] = drop_tab.loc[comp.index, "Logistic regression"]; comp = comp.dropna()
rho = comp.weight.rank().corr(comp["drop"].rank()) if len(comp) > 2 else np.nan
fig, ax = plt.subplots(figsize=(6.2, 4.6)); ax.scatter(comp.weight, comp["drop"], color=COL["Logistic regression"])
for w_, r_ in comp.iterrows(): ax.annotate(w_, (r_.weight, r_["drop"]), xytext=(3, 3), textcoords="offset points", fontsize=7)
ax.set_xlabel("method 1: logistic regression weight"); ax.set_ylabel("method 2: mean score drop when deleted")
R["rank agreement of the two methods (logistic regression, Spearman)"] = float(rho)
rep.fig(fig, "methods_agree", f"For logistic regression the two methods agree with a rank correlation of {rho:.2f} over {len(comp)} words. A word with a large weight can still cause a small drop when other words in the message carry the same signal.", "8. Interpretation")

# %%
topspam = [w_ for w_ in lr_names[np.argsort(-lr_w)[:25]] if " " not in w_]
def has_n(t): s = set(vec_lr.build_analyzer()(t)); return len(s & set(topspam))
cov = {"exam spam": spx.map(has_n).mean()}
for s in styles: cov[s] = hw[(hw.y == 1) & (hw.habit == s)].text.map(has_n).mean()
cov["hard real"] = hw[hw.y == 0].text.map(has_n).mean()
fig, ax = plt.subplots(figsize=(8, 4)); ax.barh(list(cov), list(cov.values()), color=[SPAM if k not in ("hard real",) else HAM for k in cov]); ax.invert_yaxis(); ax.set_xlabel(f"mean number of the {len(topspam)} strongest spam words in a message")
R["strong spam words per message"] = {k: float(v) for k, v in cov.items()}
lowst = min(styles, key=lambda s: cov[s])
rep.fig(fig, "strong_words_in_attacks", f"An exam spam message holds {cov['exam spam']:.2f} of the {len(topspam)} strongest spam words on average. The attack style with fewest is '{lowst}' with {cov[lowst]:.2f}; the hard real messages hold {cov['hard real']:.2f}.", "8. Interpretation")

# %%
Xt = un.transform(ex.text).tocsc(); gb = fit["Boosted trees"][-1]; nw = Xt.shape[1] - len(M.Handmade.names)
base_auc = roc_auc_score(yx, gb.predict_proba(Xt)[:, 1]); rs3 = np.random.RandomState(SEED); pi = {}
for j, nme in enumerate(M.Handmade.names):
    drops = []
    for _ in range(5):
        Xp = Xt.tolil(copy=True) if False else Xt.copy().tocsr(); col = Xp[:, nw + j].toarray().ravel(); Xp = Xp.tolil(); Xp[:, nw + j] = rs3.permutation(col).reshape(-1, 1)
        drops.append(base_auc - roc_auc_score(yx, gb.predict_proba(Xp.tocsr())[:, 1]))
    pi[nme] = float(np.mean(drops))
pi = pd.Series(pi).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.barh(pi.index, pi.values, color=COL["Boosted trees"]); ax.set_xlabel("fall in exam AUC when this count is shuffled across messages (mean of 5 shuffles)")
R["boosted trees: permutation importance of handmade counts"] = pi.to_dict()
rep.fig(fig, "boosted_permutation", f"Shuffling one handmade count at a time in the exam. Largest fall in AUC: '{pi.idxmax()}' ({pi.max():.4f}); counts that barely matter: {', '.join(pi.index[:3])}. Baseline AUC is {base_auc:.4f}.", "8. Interpretation")

# %% [markdown]
# ## 9. Limits and what did not work
# * **Era and place.** The messages are from about 2004 to 2012, spam mostly from the UK and real messages largely from Singapore students. The exam says nothing about how modern phishing texts (parcel notices, bank alerts) look to the same models beyond the small hand-written set.
# * **The attack set is small and written by one person after reading the data.** 48 spam and 28 real messages mean one message moves a catch rate by about 2 points, and the styles are my guesses at what a spammer would try. A real spammer who can test against the filter would find weaker spots.
# * **Prices.** The 10-to-1 price is an assumption. Part 2 shows how the best threshold moves for other prices.
# * **Near copies.** Clusters use a 0.7 word-similarity link. A looser or tighter link would move some messages across the exam boundary.
# * **Small exam.** About 1,000 messages with about 140 spam, so ranges are wide.
R["nb03 figures cumulative"] = rep.count()
