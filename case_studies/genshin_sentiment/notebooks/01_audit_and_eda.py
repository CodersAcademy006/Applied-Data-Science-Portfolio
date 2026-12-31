# %% [markdown]
# # Genshin reviews, part 1: audit, clean, and look for patterns
#
# **The job of this notebook.** Before fitting anything I want to know what in the text separates a happy review from an unhappy one, and where a simple word counter is likely to be fooled (mixed reviews, sarcasm, game slang). Every claim below starts as a **guess written before the check**; the verdict line is computed from the data right after.
#
# **Rule I follow.** Only the earlier 80% of reviews (the dev data) is used. The latest 20% stays sealed until notebook 03, so nothing I notice here can be tuned against the exam.
#
# Plain-word glossary: **positive/negative** = the teacher's label. **Log-odds** = a score for how much more a word is used in one class than the other (0 = equal use). **Wilson interval** = an honest range for a share measured on a small group.

# %%
import sys, pathlib, warnings, re, collections
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import say, verdict, wilson, mwu, pfmt, Results, NEG, POS, GREY, BLUE
from data import load, split_exam, tokens, POS_WORDS, NEG_WORDS, GAME_WORDS, ENGLISH_STOP_WORDS
rep = Report(PROJ); R = Results(rep)
d = load(); dev_i, exam_i = split_exam(d)
dv = d.iloc[dev_i].reset_index(drop=True)          # the exam rows are never read in this notebook
P, N = dv[dv.y == 1], dv[dv.y == 0]
print("dev rows", len(dv), "| positive share", round(dv.y.mean(), 3))

def rate_pair(ax, mask, label, x0):
    """Bar pair (positive, negative) of the share of reviews where mask is true, with Wilson ranges. Returns the two shares."""
    out = []
    for k, (grp, col) in enumerate([(P, POS), (N, NEG)]):
        m = mask(grp); k_, n_ = int(m.sum()), len(grp); lo, hi = wilson(k_, n_); p = k_ / n_
        ax.bar(x0 + k * .38, p, .36, color=col, yerr=[[p - lo], [hi - p]], capsize=2)
        out.append(p)
    return out

# %% [markdown]
# ## 1. Cleaning audit: what in the text could break a word counter?
# **Why:** TF-IDF (term frequency weighting) treats each distinct word as a column. Typos, capitals and emoji make new columns, so I count them first.

# %%
alltoks = [t for s in dv.text for t in tokens(s)]
cnt = collections.Counter(alltoks)
vocab = len(cnt); hap = sum(1 for c in cnt.values() if c == 1)
raw_vocab = len(set(w for s in dv.text for w in re.findall(r"\S+", s)))
R["dev vocabulary (lowercased words)"] = vocab; R["share of words seen once"] = hap / vocab; R["dev vocabulary raw tokens"] = raw_vocab
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
freq = np.array(sorted(cnt.values(), reverse=True)); axs[0].loglog(np.arange(1, len(freq) + 1), freq, color=BLUE); axs[0].set_xlabel("word rank"); axs[0].set_ylabel("times used")
axs[1].bar(["seen once", "seen 2 to 4", "seen 5+"], [hap, sum(1 for c in cnt.values() if 2 <= c <= 4), sum(1 for c in cnt.values() if c >= 5)], color=BLUE); axs[1].set_ylabel("distinct words")
rep.fig(fig, "zipf_vocab", f"The dev reviews use {vocab:,} distinct lowercase words and {hap/vocab:.0%} of them appear only once. A model cannot learn from a word it has seen once, so rare words will mostly be noise, and a min-count rule is worth testing in notebook 02.", "1. Audit and cleaning")

# %%
chk = {"has a capital letter word (3+ letters, all caps)": (dv.n_allcaps > 0).mean(), "has an emoji or symbol": (dv.n_emoji > 0).mean(), "has stretched letters (sooo)": (dv.n_stretch > 0).mean(),
       "has a digit": (dv.n_digits > 0).mean(), "uses a lowercase i": (dv.n_lower_i > 0).mean(), "starts with a lowercase letter": dv.starts_lower.mean(), "has '...'": (dv.n_ellipsis > 0).mean()}
fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.barh(list(chk), list(chk.values()), color=BLUE); ax.invert_yaxis(); ax.set_xlabel("share of dev reviews")
rep.fig(fig, "messy_text", f"Messiness is common: {chk['uses a lowercase i']:.0%} write a lowercase 'i', {chk['has a digit']:.0%} contain a digit, {chk['has an emoji or symbol']:.0%} an emoji or symbol, {chk['has stretched letters (sooo)']:.0%} stretch letters. The word vectorizer lowercases and its default word pattern drops emoji and punctuation, so this noise costs little; notebook 02 tests it.", "1. Audit and cleaning")
say("**Cleaning decision.** I keep the review text as written and let the vectorizer lowercase it. No stop-word removal by default (words like 'not' and 'but' carry sentiment); notebook 02 tests removing them. Spelling is left alone because fixing it would need a model I do not have.")

# %% [markdown]
# ## 2. Hypotheses, one at a time
# ### H1. Unhappy players write longer reviews (they have more to explain).

# %%
w1, w0 = P.n_words, N.n_words
p1 = mwu(w1, w0)
verdict("negative reviews are longer than positive ones", N.n_words.median() > P.n_words.median() and p1 < .05, f"median words: negative {N.n_words.median():.0f}, positive {P.n_words.median():.0f} ({pfmt(p1)}, Mann-Whitney, which compares ranks and needs no bell curve).")
R["H1 median words negative"] = float(N.n_words.median()); R["H1 median words positive"] = float(P.n_words.median())
fig, ax = plt.subplots(figsize=(5.5, 3.6))
bp = ax.boxplot([P.n_words, N.n_words], tick_labels=["positive", "negative"], patch_artist=True, widths=.5)
for b, c in zip(bp["boxes"], [POS, NEG]): b.set_facecolor(c); b.set_alpha(.6)
ax.set_ylabel("words in review")
rep.fig(fig, "h1_length", f"Median length is {N.n_words.median():.0f} words for negative and {P.n_words.median():.0f} for positive reviews ({pfmt(p1)}). Length alone is a {'usable but weak' if abs(N.n_words.median()-P.n_words.median())<15 else 'useful'} signal.", "2. Hypotheses")

# %% [markdown]
# ### H2. Negative reviews collect more thumbs-up (people agree with complaints).

# %%
p2 = mwu(P.thumbs, N.thumbs)
mp, mn = P.thumbs.median(), N.thumbs.median()
verdict("negative reviews get more thumbs-up", N.thumbs.mean() > P.thumbs.mean() and p2 < .05, f"median thumbs: negative {mn:.0f}, positive {mp:.0f}; mean: negative {N.thumbs.mean():.1f}, positive {P.thumbs.mean():.1f} ({pfmt(p2)}).")
fig, ax = plt.subplots(figsize=(5.5, 3.6))
bins = [0, 1, 2, 4, 8, 16, 32, 100, 10000]
labs_ = ["0", "1", "2-3", "4-7", "8-15", "16-31", "32-99", "100+"]; bins[-1] = np.inf   # equal-width bars, so the long tail stays visible
for k_, (grp, c, nm) in enumerate([(P, POS, "positive"), (N, NEG, "negative")]):
    ax.bar(np.arange(8) + (k_ - .5) * .4, np.histogram(grp.thumbs, bins=bins)[0] / len(grp), .4, color=c, label=nm)
ax.set_xticks(range(8), labs_); ax.legend(); ax.set_xlabel("thumbs up"); ax.set_ylabel("share of that group's reviews")
rep.fig(fig, "h2_thumbs", f"Thumbs-up medians are {mn:.0f} (negative) and {mp:.0f} (positive), means {N.thumbs.mean():.1f} and {P.thumbs.mean():.1f} ({pfmt(p2)}). The mean is pulled up by a few very popular reviews.", "2. Hypotheses")

# %% [markdown]
# ### H3. The share of negative reviews rises over time as the game ages and updates land.

# %%
dv["period"] = pd.cut(dv.t, 6, labels=False)
g = dv.groupby("period").agg(n=("y", "size"), neg=("y", lambda s: (s == 0).sum()), start=("t", "min"))
lo, hi = wilson(g.neg, g.n); share = g.neg / g.n
slope = np.polyfit(np.arange(len(g)), share, 1)[0]
first, last = share.iloc[0], share.iloc[-1]
verdict("the negative share rises over time", slope > 0 and last > first, f"six equal time slices: negative share goes {first:.0%} -> {last:.0%}, fitted slope {slope*100:+.1f} points per slice. The first slice has only {int(g.n.iloc[0])} reviews, so its range is wide.")
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.errorbar(range(len(g)), share, yerr=[share - lo, hi - share], fmt="o-", color=NEG, capsize=3)
ax.set_xticks(range(len(g))); ax.set_xticklabels([x.strftime("%d %b") for x in g.start]); ax.set_ylabel("negative share"); ax.set_xlabel("slice starting"); ax.axhline(1 - dv.y.mean(), color=GREY, ls=":")
R["H3 slope per slice (points)"] = float(slope * 100)
rep.fig(fig, "h3_trend", f"The negative share {'falls' if slope < 0 else 'rises'} from {first:.0%} to {last:.0%} across six time slices (slope {slope*100:+.1f} points per slice). The first slice holds only {int(g.n.iloc[0])} reviews, so its range is wide; the last slice holds {int(g.n.iloc[-1])}. The dotted line is the overall share.", "2. Hypotheses")

# %% [markdown]
# ### H4. The word "but" is a trap: it appears in both happy and unhappy reviews, so it will not separate them.

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
a = rate_pair(ax, lambda g: g.has_but == 1, "but", 0)
b = rate_pair(ax, lambda g: g.n_negation > 0, "negation", 1.2)
c = rate_pair(ax, lambda g: g.n_contrast > 1, "2+ contrast words", 2.4)
ax.set_xticks([.19, 1.39, 2.59]); ax.set_xticklabels(["has 'but'", "has a negation\n(not, no, never...)", "2+ contrast words\n(but, however, though...)"]); ax.set_ylabel("share of reviews")
ax.bar([0], [0], color=POS, label="positive"); ax.bar([0], [0], color=NEG, label="negative"); ax.legend()
verdict("'but' is used about equally in happy and unhappy reviews", abs(a[0] - a[1]) < .08, f"'but' appears in {a[0]:.0%} of positive and {a[1]:.0%} of negative reviews. Negation words: {b[0]:.0%} vs {b[1]:.0%}.")
R["H4 share with but, positive"] = a[0]; R["H4 share with but, negative"] = a[1]
rep.fig(fig, "h4_but_negation", f"'But' shows up in {a[0]:.0%} of positive and {a[1]:.0%} of negative reviews, so it is not a clean signal. Negation words differ more ({b[0]:.0%} vs {b[1]:.0%}). Whiskers are 95% Wilson ranges.", "2. Hypotheses")

# %% [markdown]
# ### H5. Happy reviews use more exclamation marks, emoji and informal writing than unhappy ones.

# %%
fig, ax = plt.subplots(figsize=(8, 3.6))
e = rate_pair(ax, lambda g: g.n_exclaim > 0, "!", 0)
m = rate_pair(ax, lambda g: g.n_emoji > 0, "emoji", 1.2)
f = rate_pair(ax, lambda g: g.informal == 1, "informal", 2.4)
q = rate_pair(ax, lambda g: g.n_question > 0, "?", 3.6)
ax.set_xticks([.19, 1.39, 2.59, 3.79]); ax.set_xticklabels(["has '!'", "has an emoji", "informal writing*", "has '?'"]); ax.set_ylabel("share of reviews")
ax.bar([0], [0], color=POS, label="positive"); ax.bar([0], [0], color=NEG, label="negative"); ax.legend()
ok = e[0] > e[1] and m[0] > m[1] and f[0] > f[1]
verdict("happy reviews have more '!', emoji and informal writing", ok, f"'!' {e[0]:.0%} vs {e[1]:.0%}; emoji {m[0]:.0%} vs {m[1]:.0%}; informal {f[0]:.0%} vs {f[1]:.0%} (positive vs negative). *Informal = lowercase 'i', lowercase start, stretched letters or an emoji.")
R["H5 exclamation share positive"] = e[0]; R["H5 exclamation share negative"] = e[1]
rep.fig(fig, "h5_style", f"Exclamation marks: {e[0]:.0%} of positive vs {e[1]:.0%} of negative reviews. Emoji: {m[0]:.0%} vs {m[1]:.0%}. Informal writing: {f[0]:.0%} vs {f[1]:.0%}. Question marks: {q[0]:.0%} vs {q[1]:.0%}. The gaps point {'the guessed way in all three' if ok else 'different ways for different cues'}, and the informal-writing gap is the smallest.", "2. Hypotheses")

# %% [markdown]
# ### H6. Game-money words (gacha, pull, pity, rates, spend...) skew negative.

# %%
gm = {w: (sum(w in set(tokens(s)) for s in P.text), sum(w in set(tokens(s)) for s in N.text)) for w in ["gacha", "pity", "pull", "pulls", "rates", "primogems", "events", "update", "storage", "bug", "lag", "server", "free", "money", "spend", "pay", "resin"]}
tab = pd.DataFrame(gm, index=["pos", "neg"]).T; tab["neg share"] = tab.neg / (tab.pos + tab.neg); tab["n"] = tab.pos + tab.neg
tab = tab[tab.n >= 8].sort_values("neg share")
mean_neg = float((N.n_game > 0).mean()); mean_pos = float((P.n_game > 0).mean())
m2 = lambda g: g.n_game.mean()
verdict("game-money and technical words skew negative", m2(N) > m2(P), f"average count of game words per review: negative {m2(N):.2f}, positive {m2(P):.2f}. Words most tilted to negative reviews: {', '.join(tab.index[-3:][::-1])}.")
fig, ax = plt.subplots(figsize=(6.5, 4.4))
ax.barh(tab.index, tab["neg share"], color=[NEG if v > dv.y.eq(0).mean() else POS for v in tab["neg share"]]); ax.axvline(1 - dv.y.mean(), color=GREY, ls=":"); ax.set_xlabel("share of reviews using the word that are negative")
R["H6 game words per review negative"] = float(m2(N)); R["H6 game words per review positive"] = float(m2(P))
rep.fig(fig, "h6_game_words", f"Words tied to money and technical trouble lean negative: {tab.index[-1]} ({tab['neg share'].iloc[-1]:.0%} of its reviews are negative) and {tab.index[-2]} ({tab['neg share'].iloc[-2]:.0%}). Other game words ('{tab.index[0]}': {tab['neg share'].iloc[0]:.0%}) lean positive. The dotted line is the overall negative share.", "2. Hypotheses")

# %% [markdown]
# ### H7. The studio replies mostly to negative reviews.

# %%
rp, rn = P.has_reply.mean(), N.has_reply.mean()
kp, kn = int(P.has_reply.sum()), int(N.has_reply.sum())
lo_p, hi_p = wilson(kp, len(P)); lo_n, hi_n = wilson(kn, len(N))
overlap = not (hi_p < lo_n or hi_n < lo_p)
verdict("replies go mostly to negative reviews", rn > rp * 1.5, f"{kn} of {len(N)} negative reviews ({rn:.1%}) and {kp} of {len(P)} positive ones ({rp:.1%}) got a reply; the 95% ranges {'overlap' if overlap else 'do not overlap'}. Replies are rare either way.")
fig, ax = plt.subplots(figsize=(4.8, 3.4))
ax.bar(["positive", "negative"], [rp, rn], color=[POS, NEG], yerr=[[rp - lo_p, rn - lo_n], [hi_p - rp, hi_n - rn]], capsize=3); ax.set_ylabel("share with a studio reply")
rep.fig(fig, "h7_replies", f"Only {rp:.1%} of positive and {rn:.1%} of negative dev reviews have a studio reply ({kp + kn} replies in total). Too few to be a signal for a model, and a reply would not exist when a review first arrives, so I do not use it as a feature.", "2. Hypotheses")

# %% [markdown]
# ### H8. A cue phrase for sarcasm ("wow", "thanks for", "great job", "sure", "lol") flags a review that is more likely negative.
# There are no human sarcasm labels. The cue list in `src/data.py` is a rough proxy, so I only trust broad patterns.

# %%
sc = dv[dv.has_sarcasm_cue == 1]; nsc = dv[dv.has_sarcasm_cue == 0]
ns = len(sc); neg_sc = (sc.y == 0).mean(); neg_ns = (nsc.y == 0).mean()
lo, hi = wilson(int((sc.y == 0).sum()), ns)
verdict("a cue phrase marks a review as more likely negative", neg_sc > neg_ns and lo > neg_ns, f"{ns} dev reviews ({ns/len(dv):.1%}) contain a cue; {neg_sc:.0%} of them are negative against {neg_ns:.0%} of the rest (95% range for cue reviews {lo:.0%} to {hi:.0%}).")
cue_hits = collections.Counter(m.group(0).lower() for s in dv.text for m in __import__("data").SARC_RE.finditer(s)).most_common(8)
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
axs[0].bar(["no cue", "cue phrase"], [neg_ns, neg_sc], color=[GREY, NEG], yerr=[[0, neg_sc - lo], [0, hi - neg_sc]], capsize=3); axs[0].set_ylabel("negative share")
axs[1].barh([c[0] for c in cue_hits][::-1], [c[1] for c in cue_hits][::-1], color=BLUE); axs[1].set_xlabel("hits in dev reviews")
R["H8 cue reviews share"] = ns / len(dv); R["H8 negative share with cue"] = float(neg_sc)
rep.fig(fig, "h8_sarcasm_cue", f"{ns/len(dv):.1%} of dev reviews carry a sarcasm cue; {neg_sc:.0%} of them are negative against {neg_ns:.0%} without a cue. The most common cues are '{cue_hits[0][0]}' and '{cue_hits[1][0]}', which are also plain words in honest reviews, so this proxy is noisy.", "2. Hypotheses")

# %% [markdown]
# ## 3. Which words carry the label?
# **Method:** smoothed log-odds with a +1 count for every word. A value of +1 means the word is about 2.7 times more common in positive reviews. Words used fewer than 8 times are skipped.

# %%
def logodds(docs_pos, docs_neg, ngram=1, minc=8, stop=False):
    def toks_(s):
        t = tokens(s)
        if stop: t = [w for w in t if w not in ENGLISH_STOP_WORDS]
        return t if ngram == 1 else [" ".join(t[i:i + ngram]) for i in range(len(t) - ngram + 1)]
    cp = collections.Counter(w for s in docs_pos for w in set(toks_(s))); cn = collections.Counter(w for s in docs_neg for w in set(toks_(s)))
    rows = [(w, cp[w], cn[w], np.log((cp[w] + 1) / (len(docs_pos) + 2)) - np.log((cn[w] + 1) / (len(docs_neg) + 2))) for w in set(cp) | set(cn) if cp[w] + cn[w] >= minc]
    return pd.DataFrame(rows, columns=["w", "pos", "neg", "lo"]).sort_values("lo")
lo1 = logodds(P.text, N.text, 1, 8, True)
top_n, top_p = lo1.head(15), lo1.tail(15)
fig, ax = plt.subplots(figsize=(7.5, 6))
show = pd.concat([top_n, top_p]); ax.barh(show.w, show.lo, color=[NEG] * 15 + [POS] * 15); ax.set_xlabel("log-odds (positive minus negative)")
R["top positive word"] = top_p.w.iloc[-1]; R["top negative word"] = top_n.w.iloc[0]
rep.fig(fig, "logodds_words", f"Strongest positive words: {', '.join(top_p.w.iloc[::-1][:5])}. Strongest negative: {', '.join(top_n.w.iloc[:5])}. Stop words are dropped for this chart and words used under 8 times are skipped.{' Note that a past-tense praise word (loved) leans negative: players look back fondly before complaining.' if 'loved' in top_n.w.tolist() else ''}", "3. Words and phrases")

# %%
lo2 = logodds(P.text, N.text, 2, 6, False)
fig, ax = plt.subplots(figsize=(7.5, 5.2))
show = pd.concat([lo2.head(12), lo2.tail(12)]); ax.barh(show.w, show.lo, color=[NEG] * 12 + [POS] * 12); ax.set_xlabel("log-odds (positive minus negative)")
rep.fig(fig, "logodds_bigrams", f"Two-word phrases that lean negative include '{lo2.w.iloc[0]}' and '{lo2.w.iloc[1]}'; positive ones include '{lo2.w.iloc[-1]}' and '{lo2.w.iloc[-2]}'. Only phrases used 6+ times are shown, so this list is shorter and noisier than the single-word chart.", "3. Words and phrases")

# %%
cpos = collections.Counter(w for s in P.text for w in set(tokens(s))); cneg = collections.Counter(w for s in N.text for w in set(tokens(s)))
common = [w for w in set(cpos) | set(cneg) if cpos[w] + cneg[w] >= 40]
xp = np.array([cpos[w] / len(P) for w in common]); xn = np.array([cneg[w] / len(N) for w in common])
fig, ax = plt.subplots(figsize=(6, 5.2))
ax.scatter(xn, xp, s=12, color=BLUE, alpha=.6); ax.plot([0, 1], [0, 1], color=GREY, ls=":"); ax.set_xlabel("share of negative reviews using the word"); ax.set_ylabel("share of positive reviews using the word")
off = np.abs(np.log((xp + .01) / (xn + .01))); stopish = [i for i in np.argsort(-off) if common[i] not in ENGLISH_STOP_WORDS][:9]
for above, tx, ty in ((True, .02, .55), (False, .5, .04)):   # names go to empty corners with a thin line back to the dot
    for j, i in enumerate(sorted((i for i in stopish if (xp[i] > xn[i]) == above), key=lambda i: xp[i])):
        ax.annotate(common[i], (xn[i], xp[i]), xytext=(tx, ty + .048 * j), fontsize=8, arrowprops=dict(arrowstyle="-", color=GREY, lw=.5))
corr = np.corrcoef(xp, xn)[0, 1]
R["word use correlation between classes"] = float(corr)
rep.fig(fig, "word_use_scatter", f"Among {len(common)} common words, use in positive and negative reviews is correlated at {corr:.2f}: most vocabulary is shared. The labelled words sit far from the diagonal and are the ones that separate the classes.", "3. Words and phrases")

# %% [markdown]
# ## 4. Mixed reviews: praise and complaint in one text
# **Guess:** many reviews contain both praise words and complaint words (from my hand lists in `src/data.py`). Those mixed reviews will have a less confident teacher label and will be harder for simple models.

# %%
dv["mixed"] = ((dv.n_pos > 0) & (dv.n_neg > 0)).astype(int)
mix_share = dv.mixed.mean()
conf_mixed, conf_clean = dv[dv.mixed == 1].teacher_conf.median(), dv[dv.mixed == 0].teacher_conf.median()
low = lambda g: (g.teacher_conf < .99).mean()
pm = mwu(dv[dv.mixed == 1].teacher_conf, dv[dv.mixed == 0].teacher_conf)
verdict("mixed reviews get a less confident teacher label", conf_mixed < conf_clean and pm < .05, f"{mix_share:.0%} of dev reviews hold both a praise and a complaint word. Median teacher confidence: mixed {conf_mixed:.4f}, others {conf_clean:.4f} ({pfmt(pm)}); share under 0.99: mixed {low(dv[dv.mixed==1]):.1%}, others {low(dv[dv.mixed==0]):.1%}.")
R["mixed review share (dev)"] = float(mix_share)
ct = pd.crosstab(np.clip(dv.n_pos, 0, 4), np.clip(dv.n_neg, 0, 4), values=dv.y, aggfunc="mean")
fig, ax = plt.subplots(figsize=(5.8, 4.6))
im = ax.imshow(ct.values, cmap="RdYlGn", vmin=0, vmax=1, origin="lower"); plt.colorbar(im, label="positive share")
ax.set_xticks(range(5)); ax.set_xticklabels(["0", "1", "2", "3", "4+"]); ax.set_yticks(range(5)); ax.set_yticklabels(["0", "1", "2", "3", "4+"])
ax.set_xlabel("complaint words in the review"); ax.set_ylabel("praise words in the review"); ax.grid(False)
for (i, j), v in np.ndenumerate(ct.values):
    if not np.isnan(v): ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=8)
rep.fig(fig, "praise_vs_complaint", f"Positive share by count of praise words (up) and complaint words (right). With no complaint word the positive share is {(dv[dv.n_neg==0].y.mean()):.0%}; with 2+ complaint words and no praise word it is {(dv[(dv.n_neg>=2)&(dv.n_pos==0)].y.mean()):.0%}; in mixed reviews (both kinds) it is {dv[dv.mixed==1].y.mean():.0%}. {mix_share:.0%} of reviews are mixed.", "4. Mixed reviews")

# %%
fig, ax = plt.subplots(figsize=(7, 3.6))
bins = np.linspace(.5, 1, 26)
ax.hist(dv[dv.mixed == 0].teacher_conf.clip(lower=.5), bins=bins, alpha=.55, color=BLUE, density=True, label="not mixed"); ax.hist(dv[dv.mixed == 1].teacher_conf.clip(lower=.5), bins=bins, alpha=.55, color=NEG, density=True, label="mixed"); ax.set_yscale("log"); ax.legend(); ax.set_xlabel("teacher confidence")
rep.fig(fig, "conf_mixed", f"The teacher is above 0.99 on {(dv.teacher_conf>.99).mean():.0%} of dev reviews, so confidence is nearly flat. Share under 0.99: {low(dv[dv.mixed==1]):.1%} for mixed reviews and {low(dv[dv.mixed==0]):.1%} for the rest, with the same median confidence. The teacher is rarely unsure, which makes it a poor warning light.", "4. Mixed reviews")

# %% [markdown]
# ## 5. Do the pieces fit together? Correlations and length bands

# %%
cols = ["y", "n_words", "n_exclaim", "n_emoji", "n_pos", "n_neg", "n_negation", "n_contrast", "n_game", "caps_ratio", "informal", "thumbs", "has_sarcasm_cue", "type_token"]
C = dv[cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(C, cmap="coolwarm", vmin=-1, vmax=1); ax.set_xticks(range(len(cols))); ax.set_yticks(range(len(cols))); ax.set_xticklabels(cols, rotation=75, ha="right", fontsize=8); ax.set_yticklabels(cols, fontsize=8); ax.grid(False); plt.colorbar(im)
yc = C["y"].drop("y"); best = yc.abs().sort_values(ascending=False)
R["strongest style correlate with label"] = best.index[0]; R["strongest style correlation"] = float(yc[best.index[0]])
rep.fig(fig, "style_correlation", f"Rank correlations among style counts and the label (y = 1 means positive). The strongest link with the label is `{best.index[0]}` ({yc[best.index[0]]:+.2f}), then `{best.index[1]}` ({yc[best.index[1]]:+.2f}). Everything else is weak, so no single style count will classify well.", "5. Joint patterns")

# %%
dv["lenq"] = pd.qcut(dv.n_words, 4, labels=["shortest 25%", "25-50%", "50-75%", "longest 25%"])
q = dv.groupby("lenq").y.agg(["mean", "size"]); lo, hi = wilson((q["mean"] * q["size"]).round(), q["size"])
fig, ax = plt.subplots(figsize=(6, 3.6))
ax.bar(q.index.astype(str), q["mean"], color=BLUE, yerr=[q["mean"] - lo, hi - q["mean"]], capsize=3); ax.set_ylabel("positive share"); ax.axhline(dv.y.mean(), color=GREY, ls=":")
spread = q["mean"].max() - q["mean"].min()
rep.fig(fig, "length_quartiles", f"Positive share by length band runs from {q['mean'].min():.0%} to {q['mean'].max():.0%} (a spread of {spread*100:.0f} points); the ranges {'mostly overlap' if spread < .12 else 'separate somewhat'}. Short here means under {dv.n_words.quantile(.25):.0f} words, since the shortest review in the file is {dv.n_words.min()} words.", "5. Joint patterns")

# %%
dv["month"] = dv.t.dt.strftime("%b")
vm = dv.groupby("version").y.agg(["mean", "size"]); vm = vm[vm["size"] >= 20]
lo, hi = wilson((vm["mean"] * vm["size"]).round(), vm["size"])
fig, ax = plt.subplots(figsize=(5.5, 3.5))
ax.bar(vm.index, vm["mean"], color=BLUE, yerr=[vm["mean"] - lo, hi - vm["mean"]], capsize=3); ax.set_ylabel("positive share"); ax.axhline(dv.y.mean(), color=GREY, ls=":")
rep.fig(fig, "version_labels", f"Positive share by game version (versions with 20+ dev reviews): {', '.join(f'{k} {v:.0%} (n={int(n)})' for k, v, n in zip(vm.index, vm['mean'], vm['size']))}. The dev data holds only {int((dv.version=='4.5.0').sum())} of the {int((d.version=='4.5.0').sum())} reviews of version 4.5.0, so that bar is thin.", "5. Joint patterns")

# %% [markdown]
# ## 6. Summary of the guesses
# %%
say("**Part 1 in plain words.** The label is related to style (length, punctuation, negation) only weakly and to words strongly. Mixed reviews with both praise and complaint exist in large numbers. The teacher is almost always very confident, so its confidence cannot tell us which reviews are hard. Notebook 02 builds the simple rule and the models.")
