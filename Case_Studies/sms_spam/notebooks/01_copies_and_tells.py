# %% [markdown]
# # SMS spam, part 1: near copies and the tells in the text
#
# Part 0 showed that spam is sent in bulk. Before I model anything, two audits:
# 1. **Near copies.** Spammers reuse one template and change a number or a name. If copies of one template land on both sides of a train/test split, the test score is flattering, because the model has already seen the answer. So I group near copies into **clusters** and always split by cluster.
# 2. **Tells.** What do spam messages have that real messages lack (long numbers, money signs, links, shouting), and how many spam messages carry no tell at all?
#
# Method for the hypotheses: **I write each guess before the check, and the verdict is computed from the numbers.** If a guess fails, it says so.
#
# **The seal.** Right after clustering I lock away 20% of the clusters as the **final exam**. Everything after this point in parts 1 and 2 uses only the other 80% (called the *practice* data). Part 3 opens the exam once.
#
# Glossary: **Cluster** = messages whose word-count cosine similarity to another member is at least 0.7 (so they are near copies). **Tell** = a visible habit that spam has more than real messages do. **Wilson range** = a 95% range for a share that behaves well on small counts.

# %%
import sys, pathlib, warnings, re
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit
from reportkit import Report, stage
from nbutil import SMOKE, paths, say, verdict, wilson, Results
from data import load, clusters, split_exam, prep, norm, pct, SEED
from models import Handmade
PROJ, OUT = paths(HERE)
rep = Report(OUT); R = Results(rep)
HAM, SPAM = "#5c7c8a", "#c0504d"
d = load()
dev_i, exam_i = split_exam(d)
dv = d.iloc[dev_i].reset_index(drop=True)          # practice data: the only rows used from here until part 3
R["rows after removing exact repeats"] = len(d); R["practice rows"] = len(dv); R["exam rows"] = len(exam_i)
R["clusters"] = int(d.cluster.nunique()); R["practice spam share"] = float(dv.y.mean())
print("smoke run" if SMOKE else "full run", "| messages", len(d), "| practice", len(dv), "| sealed exam", len(exam_i))

# %% [markdown]
# ## 1. Near copies
# **Guess:** spam falls into a few hundred templates, so spam clusters are much bigger than real-message clusters. Real chat is mostly one-off.

# %%
cl = d.groupby("cluster").agg(n=("y", "size"), spam=("y", "sum"))
cl["kind"] = np.where(cl.spam == cl.n, "spam", np.where(cl.spam == 0, "real", "mixed"))
sz = cl.groupby("kind").n.agg(["count", "mean", "max"])
big_spam = (cl[cl.kind == "spam"].n >= 2).mean(); big_ham = (cl[cl.kind == "real"].n >= 2).mean()
R["share of spam clusters with 2+ messages"] = float(big_spam); R["share of real clusters with 2+ messages"] = float(big_ham)
R["mixed-label clusters"] = int((cl.kind == "mixed").sum())
fig, ax = plt.subplots(figsize=(7.5, 4))
mx = int(min(cl.n.max(), 12))
for k, c in [("real", HAM), ("spam", SPAM)]:
    v = cl[cl.kind == k].n.clip(upper=mx).value_counts().sort_index(); ax.plot(v.index, v.values, "o-", color=c, label=k)
ax.set_yscale("log"); ax.set_xlabel(f"messages in the cluster ({mx} means {mx} or more)"); ax.set_ylabel("number of clusters (log scale)"); ax.legend()
rep.fig(fig, "cluster_sizes", f"{pct(big_spam)} of spam clusters hold two or more messages, against {pct(big_ham)} of real-message clusters. The biggest spam cluster has {int(sz.loc['spam','max'])} messages.", "1. Near copies")
verdict("spam clusters are much bigger than real-message clusters", big_spam > 3 * big_ham, f"mean cluster size {sz.loc['spam','mean']:.2f} for spam and {sz.loc['real','mean']:.2f} for real messages.")

# %%
links = [.5, .6, .7, .8, .9, .95]
rows = []
for l in links:
    c = clusters(d.text, l); t = pd.DataFrame({"c": c, "y": d.y.values}).groupby("c").y.agg(["size", "sum"])
    rows.append((l, len(t), int(((t["sum"] > 0) & (t["sum"] < t["size"])).sum())))
sw = pd.DataFrame(rows, columns=["link", "clusters", "mixed"])
fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
axs[0].plot(sw.link, sw.clusters, "o-", color="#555"); axs[0].set_xlabel("similarity needed to call two messages near copies"); axs[0].set_ylabel("clusters")
axs[1].plot(sw.link, sw.mixed, "o-", color=SPAM); axs[1].set_xlabel("similarity needed to call two messages near copies"); axs[1].set_ylabel("clusters holding both labels")
for a in axs: a.axvline(.7, color="#aaa", ls="--")
R["clusters by link"] = dict(zip(sw.link.astype(str), sw.clusters.astype(int)))
rep.fig(fig, "link_sweep", f"At the chosen link of 0.7 the file has {int(sw.clusters[2]):,} clusters. Loosening it to 0.5 merges them down to {int(sw.clusters[0]):,}, " + (f"and the number of clusters holding both labels goes from {int(sw.mixed[5])} at 0.95 to {int(sw.mixed[0])} at 0.5." if sw.mixed.max() > 0 else "and no cluster holds both labels at any link tried (the exact repeats were already removed)."), "1. Near copies")

# %%
spam_cl = dv[dv.y == 1].groupby("cluster").agg(n=("y", "size"), text=("text", "first")).sort_values("n", ascending=False).head(10)
fig, ax = plt.subplots(figsize=(10, 4.2))
ax.barh([t[:70] + "..." for t in spam_cl.text], spam_cl.n, color=SPAM); ax.invert_yaxis(); ax.tick_params(axis="y", labelsize=7); ax.set_xlabel("messages in the cluster (practice data)")
top3 = int(spam_cl.n.head(3).sum()); nsp = int(dv.y.sum())
R["spam in the 3 biggest practice clusters"] = top3
rep.fig(fig, "top_templates", f"The ten biggest spam templates in the practice data hold {int(spam_cl.n.sum())} of {nsp} spam messages ({pct(spam_cl.n.sum()/nsp)}). A filter that memorises these ten already looks good; that is why the exam has to hold out whole clusters.", "1. Near copies")

# %% [markdown]
# ## 2. How much does a random split let the model peek?
# **Guess:** with a random 80/20 split, most spam test messages have a near copy in the training half, and most real test messages do not.

# %%
def peek(split):
    out = []
    for s in range(5):
        a, b = next(split(s).split(dv, dv.y, dv.cluster))
        seen = np.isin(dv.cluster.values[b], dv.cluster.values[a])
        out.append([seen[dv.y.values[b] == 1].mean(), seen[dv.y.values[b] == 0].mean()])
    return np.array(out)
class _R:
    def __init__(s, seed): s.seed = seed
    def split(s, X, y, g): return ShuffleSplit(1, test_size=.2, random_state=s.seed).split(X)
class _G:
    def __init__(s, seed): s.seed = seed
    def split(s, X, y, g): return GroupShuffleSplit(1, test_size=.2, random_state=s.seed).split(X, y, g)
pr, pg = peek(_R).mean(0), peek(_G).mean(0)
R["random split: spam test share with a near copy in train"] = float(pr[0]); R["random split: real test share with a near copy in train"] = float(pr[1])
fig, ax = plt.subplots(figsize=(7, 4)); x = np.arange(2); w = .36
ax.bar(x - w/2, [pr[1], pr[0]], w, color="#9aa5ab", label="random split"); ax.bar(x + w/2, [pg[1], pg[0]], w, color="#2f4858", label="split by cluster")
ax.set_xticks(x); ax.set_xticklabels(["real test messages", "spam test messages"]); ax.set_ylabel("share with a near copy in training"); ax.legend()
rep.fig(fig, "random_split_peek", f"With a random split, {pct(pr[0])} of spam test messages and {pct(pr[1])} of real test messages have a near copy in training (5 repeats, practice data). Splitting by cluster brings them down to {pct(pg[0])} and {pct(pg[1])}.", "1. Near copies")
verdict("a random split lets many spam messages peek", pr[0] > 0.3 and pr[0] > 2 * pr[1], f"{pct(pr[0])} of spam against {pct(pr[1])} of real messages.")

# %% [markdown]
# ## 3. Tells: guesses first
# **Written before looking:**
# * **H1.** At least half of spam carries a long digit run (phone number or code of 5+ digits); under 5% of real messages do.
# * **H2.** Spam has a higher share of capital letters than real messages.
# * **H3.** No single word catches half of the spam on its own.
# * **H4.** Real messages use more chat slang ('u', 'ur', 'lor', 'gonna') than spam does, which would let a model guess the source of a message and score it from that guess.
# * **H5.** A fair share of spam has no tell at all (no long number, money sign, link or shouting).

# %%
H = pd.DataFrame(Handmade().transform(dv.text).toarray(), columns=Handmade.names)
y = dv.y.values
tells = pd.DataFrame({"has a long number (5+ digits)": H["long numbers"] > 0, "has a money sign": (H["has money sign"] > 0).values | dv.text.str.contains(r"(?<!\w)\?\d").values,
                      "has a link": H["has link"] > 0, "shouts (a word of 4+ capitals)": dv.text.str.contains(r"\b[A-Z]{4,}\b").values,
                      "has an exclamation mark": H["exclamation marks"] > 0})
rows = []
for c in tells:
    for lab, m in (("real", y == 0), ("spam", y == 1)):
        k = int(tells[c][m].sum()); lo, hi = wilson(k, m.sum()); rows.append((c, lab, k / m.sum(), lo, hi))
tl = pd.DataFrame(rows, columns=["tell", "class", "p", "lo", "hi"])
fig, ax = plt.subplots(figsize=(8.5, 4.2)); yy = np.arange(len(tells.columns)); w = .38
for j, (lab, c) in enumerate([("real", HAM), ("spam", SPAM)]):
    t = tl[tl["class"] == lab]; ax.barh(yy + (j - .5) * w, t.p, w, xerr=[np.clip(t.p - t.lo, 0, None), np.clip(t.hi - t.p, 0, None)], color=c, label=lab, error_kw=dict(lw=1))
ax.set_yticks(yy); ax.set_yticklabels(tells.columns); ax.invert_yaxis(); ax.set_xlabel("share of messages in the class (95% Wilson range)"); ax.legend()
sp_long = tl.query("tell=='has a long number (5+ digits)' and `class`=='spam'").p.iloc[0]; hm_long = tl.query("tell=='has a long number (5+ digits)' and `class`=='real'").p.iloc[0]
R["practice: spam with a long number"] = float(sp_long); R["practice: real with a long number"] = float(hm_long)
rep.fig(fig, "tell_shares", f"A long number appears in {pct(sp_long)} of spam and {pct(hm_long)} of real messages. Other tells, spam against real: " + "; ".join(f"{c} {pct(tl[(tl.tell==c)&(tl['class']=='spam')].p.iloc[0])} against {pct(tl[(tl.tell==c)&(tl['class']=='real')].p.iloc[0])}" for c in list(tells.columns)[1:]) + ".", "2. Tells")
verdict("H1: at least half of spam has a long number and under 5% of real messages do", sp_long >= .5 and hm_long < .05, f"{pct(sp_long)} of spam and {pct(hm_long)} of real messages.")

# %%
fig, ax = plt.subplots(figsize=(7.5, 3.8)); b = np.linspace(0, 1, 26)
for lab, c, m in [("real", HAM, y == 0), ("spam", SPAM, y == 1)]:
    ax.hist(H["capital share"][m], bins=b, color=c, alpha=.6, density=True, label=lab)
ax.set_xlabel("share of letters that are capitals"); ax.set_ylabel("density"); ax.legend()
cs = H.groupby(y)["capital share"].median()
R["median capital share ham"] = float(cs[0]); R["median capital share spam"] = float(cs[1])
rep.fig(fig, "capital_share", f"Median capital-letter share is {pct(cs[1])} for spam and {pct(cs[0])} for real messages.", "2. Tells")
verdict("H2: spam has a higher share of capitals", cs[1] > cs[0], f"median {pct(cs[1])} against {pct(cs[0])}.")

# %%
cv = CountVectorizer(preprocessor=prep, binary=True, min_df=5, token_pattern=r"(?u)\b\w\w+\b"); B = cv.fit_transform(dv.text).tocsc(); vocab = np.array(cv.get_feature_names_out())
ns, nh = int((y == 1).sum()), int((y == 0).sum())
ps = np.asarray(B[y == 1].sum(0)).ravel(); phm = np.asarray(B[y == 0].sum(0)).ravel()
ask = ["free", "call", "txt", "claim", "win", "urgent", "stop", "reply", "prize", "now", "to", "you", "your", "longnum", "moneytoken", "urltoken"]
kw = pd.DataFrame({"word": vocab, "spam": ps, "real": phm}).set_index("word").loc[[a for a in ask if a in vocab]]
kw["precision"] = kw.spam / (kw.spam + kw.real); kw["recall"] = kw.spam / ns
lo, hi = wilson(kw.spam, kw.spam + kw.real)
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
yy = np.arange(len(kw)); axs[0].barh(yy, kw.precision, xerr=[np.clip(kw.precision - lo, 0, None), np.clip(hi - kw.precision, 0, None)], color="#8a8a8a", error_kw=dict(lw=1))
axs[0].set_yticks(yy); axs[0].set_yticklabels(kw.index); axs[0].invert_yaxis(); axs[0].set_xlabel("share of messages containing the word that are spam")
axs[1].barh(yy, kw.recall, color=SPAM); axs[1].set_xlabel("share of all spam containing the word")
best_single = kw.recall.max(); R["best single word recall"] = float(best_single); R["best single word"] = kw.recall.idxmax()
rep.fig(fig, "keyword_ladder", f"Left: how often a message with the word is spam. Right: how much of all spam contains the word. The widest single word is '{kw.recall.idxmax()}' at {pct(best_single)} of spam.", "2. Tells")

# %%
Bs = B[np.where(y == 1)[0]].tocsc(); Bh = B[np.where(y == 0)[0]].tocsc()
covered = np.zeros(ns, bool); hit_h = np.zeros(nh, bool); chosen = []; cum_s = []; cum_h = []
cand = np.where((ps >= 10) & (ps / np.maximum(ps + phm, 1) >= .9))[0]      # words that are at least 90% spam and appear in 10+ spam
for _ in range(30):
    gain = [(~covered & (Bs[:, j].toarray().ravel() > 0)).sum() for j in cand]
    j = cand[int(np.argmax(gain))]
    if max(gain) == 0: break
    covered |= Bs[:, j].toarray().ravel() > 0; hit_h |= Bh[:, j].toarray().ravel() > 0; chosen.append(vocab[j]); cum_s.append(covered.mean()); cum_h.append(hit_h.mean())
fig, ax = plt.subplots(figsize=(7.5, 4)); k = np.arange(1, len(chosen) + 1)
ax.plot(k, cum_s, "o-", color=SPAM, label="spam hit"); ax.plot(k, cum_h, "o-", color=HAM, label="real messages hit (false blocks)")
ax.set_xlabel("number of words in the rule (added greedily)"); ax.set_ylabel("share of the class"); ax.legend()
R["greedy word rule: words"] = chosen[:10]; R["greedy word rule: spam hit with 10 words"] = float(cum_s[min(9, len(cum_s)-1)]); R["greedy word rule: real hit with 10 words"] = float(cum_h[min(9, len(cum_h)-1)])
rep.fig(fig, "greedy_word_rule", f"Picking words that are 90%+ spam, one rule of {min(10,len(cum_s))} words ({', '.join(chosen[:5])} ...) reaches {pct(cum_s[min(9,len(cum_s)-1)])} of spam and blocks {pct(cum_h[min(9,len(cum_h)-1)])} of real messages. With {len(cum_s)} words the rule reaches {pct(cum_s[-1])} of spam and blocks {pct(cum_h[-1])} of real messages.", "2. Tells")
verdict("H3: no single word catches half of the spam", best_single < .5, f"the widest single word, '{kw.recall.idxmax()}', covers {pct(best_single)}.")

# %%
slang = ["u", "ur", "lor", "gonna", "wat", "da", "ok", "lol", "hor", "leh", "dun", "wif", "n", "k"]
low = dv.text.str.lower().str.findall(r"[a-zü']+").map(set)
sl = pd.DataFrame({w: low.map(lambda s: w in s) for w in slang})
sh = pd.DataFrame({"real": sl[y == 0].mean(), "spam": sl[y == 1].mean()}).sort_values("real", ascending=False)
any_real = sl[y == 0].any(axis=1).mean(); any_spam = sl[y == 1].any(axis=1).mean()
R["practice: real with any slang word"] = float(any_real); R["practice: spam with any slang word"] = float(any_spam)
fig, ax = plt.subplots(figsize=(8.5, 4)); xx = np.arange(len(sh)); w = .4
ax.bar(xx - w/2, sh.real, w, color=HAM, label="real"); ax.bar(xx + w/2, sh.spam, w, color=SPAM, label="spam")
ax.set_xticks(xx); ax.set_xticklabels(sh.index); ax.set_ylabel("share of messages containing the word"); ax.legend()
rep.fig(fig, "slang_gap", f"{pct(any_real)} of real messages contain at least one of these slang words, against {pct(any_spam)} of spam. Part 2 removes these words and measures how much the score changes.", "2. Tells")
verdict("H4: real messages use more slang than spam", any_real > any_spam, f"{pct(any_real)} against {pct(any_spam)}.")

# %%
stealth = tells[["has a long number (5+ digits)", "has a money sign", "has a link", "shouts (a word of 4+ capitals)"]].sum(1)
cnt = stealth[y == 1].value_counts().sort_index().reindex(range(5), fill_value=0); cnt_h = stealth[y == 0].value_counts().sort_index().reindex(range(5), fill_value=0)
fig, ax = plt.subplots(figsize=(7.5, 4)); xx = np.arange(5); w = .4
ax.bar(xx - w/2, cnt_h / cnt_h.sum(), w, color=HAM, label="real"); ax.bar(xx + w/2, cnt / cnt.sum(), w, color=SPAM, label="spam")
ax.set_xlabel("number of tells present (long number, money sign, link, shouting)"); ax.set_ylabel("share of the class"); ax.legend()
zero = cnt[0] / cnt.sum(); R["practice: spam with zero tells"] = float(zero); R["practice: real with zero tells"] = float(cnt_h[0] / cnt_h.sum())
rep.fig(fig, "tells_per_message", f"{pct(zero)} of spam carries none of the four tells, and {pct(cnt_h[0]/cnt_h.sum())} of real messages carry none. Spam with no tell is the part a rule list cannot see.", "2. Tells")
verdict("H5: a fair share (at least 10%) of spam has no tell at all", zero >= .10, f"{pct(zero)} of practice spam has zero tells.")

# %% [markdown]
# ## 4. First words, punctuation and length

# %%
fw = dv.text.str.lower().str.split().str[0].str.replace(r"\W", "", regex=True)
t = pd.DataFrame({"fw": fw, "y": y}).groupby("fw").y.agg(["size", "mean"]).query("size >= 15").sort_values("size", ascending=False).head(16)
fig, ax = plt.subplots(figsize=(8.5, 4.4)); lo, hi = wilson(t["mean"] * t["size"], t["size"])
ax.barh(t.index, t["mean"], xerr=[np.clip(t["mean"] - lo, 0, None), np.clip(hi - t["mean"], 0, None)], color="#8a8a8a", error_kw=dict(lw=1)); ax.invert_yaxis()
ax.set_xlabel("share of messages starting with this word that are spam (95% Wilson range)")
R["spam share by first word (top)"] = {k: float(v) for k, v in t["mean"].head(8).items()}
top_sp = t["mean"].idxmax()
rep.fig(fig, "first_words", f"Among the 16 most common first words, '{top_sp}' is spam {pct(t['mean'].max())} of the time ({int(t.loc[top_sp,'size'])} messages); '{t['mean'].idxmin()}' is spam {pct(t['mean'].min())} of the time.", "3. First words, punctuation, length")

# %%
punct = {"!": r"!", "?": r"\?", "...": r"\.\.", "£ or ?": r"[£]|(?<!\w)\?\d", ":)": r":\)|:-\)|:D", "&": r"&"}
pc = pd.DataFrame({k: dv.text.str.contains(v) for k, v in punct.items()})
pp = pd.DataFrame({"real": pc[y == 0].mean(), "spam": pc[y == 1].mean()})
fig, ax = plt.subplots(figsize=(8, 3.8)); xx = np.arange(len(pp)); w = .4
ax.bar(xx - w/2, pp.real, w, color=HAM, label="real"); ax.bar(xx + w/2, pp.spam, w, color=SPAM, label="spam"); ax.set_xticks(xx); ax.set_xticklabels(pp.index)
ax.set_ylabel("share of messages containing it"); ax.legend()
big = (pp.spam / pp.real.clip(lower=1e-3)).idxmax()
rep.fig(fig, "punctuation", f"Share of messages containing each mark. The biggest gap in relative terms is for '{big}': {pct(pp.loc[big,'spam'])} of spam against {pct(pp.loc[big,'real'])} of real messages.", "3. First words, punctuation, length")

# %%
dec = pd.qcut(dv.text.str.len(), 10, duplicates="drop"); g = dv.groupby(dec).y.agg(["mean", "size"])
fig, ax = plt.subplots(figsize=(8.5, 3.8)); ax.bar(range(len(g)), g["mean"], color="#8a8a8a")
ax.set_xticks(range(len(g))); ax.set_xticklabels([f"{int(i.left)}-{int(i.right)}" for i in g.index], rotation=35, ha="right", fontsize=8); ax.set_xlabel("message length in characters (decile bands)"); ax.set_ylabel("spam share in the band")
R["spam share in the longest length decile"] = float(g["mean"].iloc[-1]); R["spam share in the shortest length decile"] = float(g["mean"].iloc[0])
rep.fig(fig, "length_deciles", f"Spam share runs from {pct(g['mean'].iloc[0])} in the shortest tenth of messages to {pct(g['mean'].iloc[-1])} in the longest tenth. The AUC of length alone is {roc_auc_score(y, dv.text.str.len()):.3f}.", "3. First words, punctuation, length")

# %% [markdown]
# ## 5. Which words separate the classes most?
# I rank words by a smoothed log-odds (add 0.5 to each count so rare words do not dominate), for words that appear in at least 8 practice messages.

# %%
cv2 = CountVectorizer(preprocessor=prep, binary=True, min_df=8, token_pattern=r"(?u)\b\w\w+\b"); B2 = cv2.fit_transform(dv.text); v2 = np.array(cv2.get_feature_names_out())
a = np.asarray(B2[y == 1].sum(0)).ravel(); b = np.asarray(B2[y == 0].sum(0)).ravel()
lo_ = np.log((a + .5) / (ns - a + .5)) - np.log((b + .5) / (nh - b + .5)); order = np.argsort(lo_)
pick = list(order[:12]) + list(order[-12:])
fig, ax = plt.subplots(figsize=(8, 6)); ax.barh(v2[pick], lo_[pick], color=[HAM] * 12 + [SPAM] * 12); ax.set_xlabel("log-odds of the word being in spam (right) or in real messages (left)"); ax.tick_params(axis="y", labelsize=8)
R["top spam words by log-odds"] = list(v2[order[::-1][:10]]); R["top real words by log-odds"] = list(v2[order[:10]])
rep.fig(fig, "log_odds_words", f"Strongest spam words: {', '.join(v2[order[::-1][:6]])}. Strongest real-message words: {', '.join(v2[order[:6]])}. Compare the real-message list with the slang gap shown earlier.", "4. Words")

# %% [markdown]
# ## 6. Handmade counts: how strong is each on its own, and how do they overlap?

# %%
auc1 = pd.Series({c: roc_auc_score(y, H[c]) for c in H.columns}).sort_values()
fig, ax = plt.subplots(figsize=(7.5, 4)); ax.barh(auc1.index, auc1.values, color="#8a8a8a"); ax.axvline(.5, color="k", lw=.8); ax.set_xlabel("AUC of the single count (0.5 = no better than a coin)")
R["best single handmade count"] = auc1.idxmax(); R["best single handmade AUC"] = float(auc1.max())
rep.fig(fig, "single_count_auc", f"The best single count is '{auc1.idxmax()}' with AUC {auc1.max():.3f}; the weakest is '{auc1.idxmin()}' at {auc1.min():.3f}.", "5. Handmade counts")

# %%
fig, ax = plt.subplots(figsize=(6.5, 5.5)); C = H.corr(method="spearman"); im = ax.imshow(C, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(C))); ax.set_xticklabels(C.columns, rotation=60, ha="right", fontsize=7); ax.set_yticks(range(len(C))); ax.set_yticklabels(C.columns, fontsize=7); fig.colorbar(im, ax=ax, label="Spearman correlation")
tri = C.where(np.triu(np.ones(C.shape, bool), 1)); pair = tri.stack().abs().idxmax()
rep.fig(fig, "count_correlations", f"The most tangled pair is '{pair[0]}' and '{pair[1]}' (correlation {C.loc[pair]:.2f}). Pairs this tight carry nearly the same information.", "5. Handmade counts")

# %% [markdown]
# ## 7. One-line rules, priced
# Before any model, what does a one-line rule achieve? A rule flags a message as spam when it is true. The catch rate is the share of spam flagged; the false-block rate is the share of real messages flagged.

# %%
rules = {"has a long number": tells["has a long number (5+ digits)"], "has a money sign": tells["has a money sign"], "has a link": tells["has a link"],
         "shouts (4+ capitals)": tells["shouts (a word of 4+ capitals)"], "longer than 100 characters": dv.text.str.len() > 100,
         "long number or money sign": tells["has a long number (5+ digits)"] | tells["has a money sign"],
         "any of the four tells": stealth > 0}
rr = pd.DataFrame({k: [v[y == 1].mean(), v[y == 0].mean()] for k, v in rules.items()}, index=["catch", "block"]).T
fig, ax = plt.subplots(figsize=(7.5, 4.6)); ax.scatter(rr.block, rr.catch, color=SPAM, zorder=3)
for k, r_ in rr.iterrows(): ax.annotate(k, (r_.block, r_.catch), xytext=(5, -3), textcoords="offset points", fontsize=7)
ax.set_xlabel("false-block rate (real messages flagged)"); ax.set_ylabel("catch rate (spam flagged)"); ax.set_xlim(-.01, max(rr.block.max() * 1.6, .1)); ax.set_ylim(0, 1.03)
bestrule = rr.assign(score=rr.catch - 10 * rr.block).score.idxmax()
R["one-line rules"] = {k: [float(a), float(b)] for k, (a, b) in rr.iterrows()}
rep.fig(fig, "one_line_rules", f"One-line rules catch between {pct(rr.catch.min())} and {pct(rr.catch.max())} of spam while blocking {pct(rr.block.min())} to {pct(rr.block.max())} of real messages. Best on 'catch minus 10 times block': '{bestrule}'.", "6. One-line rules")

# %% [markdown]
# ## What this part decided for the rest
# * Split by near-copy cluster everywhere (link 0.7); a random split lets many spam test messages peek at a near copy in training (figure 'random_split_peek').
# * Words matter more than any single count, but counts (length, long numbers) are cheap extra input for the boosted model.
# * Slang separates the sources, so part 2 removes slang words to see how much the score depends on them.
# * Spam with no tell exists, so the final test needs spam that avoids every habit listed here (the attack set in part 3).
R["nb01 figures cumulative"] = rep.count()
