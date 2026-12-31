# %% [markdown]
# # Genshin reviews, part 0: what do we actually have?
#
# **The job.** Players of a mobile game write short reviews on Google Play. A studio wants to read thousands of them quickly, so it asks a program to say whether each review is happy or unhappy. This study asks: **how well can the words of a review predict that sentiment, and what do the mistakes look like?** The mistakes I care about are sarcasm, short reviews, the language used, and the game version the review was written for.
#
# **What I thought I had.** The question mentions a star rating. Before building anything, this notebook checks whether the file has one. (Spoiler written after the check: it does not, and the rest of the study is shaped by that.)
#
# Nothing is modelled here. I only look, count and write down what is odd.
#
# Plain-word glossary: **teacher** = the pretrained sentiment model whose output sits in the file as the label. **Confidence** = how sure the teacher says it is (0.5 to 1). **Dev data** = the earlier 80% of reviews I may study freely. **Exam** = the latest 20%, locked until notebook 03.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from reportkit import Report, stage
from nbutil import say, verdict, wilson, Results, NEG, POS, GREY, BLUE
from data import load_raw, load, split_exam, near_dup_groups, ROOT
rep = Report(PROJ); R = Results(rep)
raw = load_raw(); d = load()
print(raw.shape)

# %% [markdown]
# ## 1. Five rows as they sit in the file
# **Why:** charts hide strange values, so I read raw rows first.

# %%
pd.set_option("display.max_colwidth", 70, "display.width", 200)
show = raw.sample(6, random_state=3)[["reviewId", "content", "score", "thumbsUpCount", "appVersion", "at", "sentiment"]]
show

# %%
n_rows, n_cols = raw.shape
R["raw rows"] = n_rows; R["raw columns"] = n_cols
fig, ax = plt.subplots(figsize=(12, 3.2)); ax.axis("off")
cell = show.assign(reviewId=show.reviewId.str.slice(0, 8), content=show.content.str.slice(0, 55) + "...", appVersion=show.appVersion.str.slice(0, 5), score=show.score.round(4))
t = ax.table(cellText=cell.values, colLabels=list(cell.columns), loc="center", cellLoc="left")
t.auto_set_font_size(False); t.set_fontsize(7.5); t.scale(1, 1.4); t.auto_set_column_width(list(range(cell.shape[1])))
rep.fig(fig, "raw_rows", f"Six raw rows out of {n_rows} (the file has {n_cols} columns). The review text is in `content`, the label in `sentiment`, and a number called `score` sits next to them.", "0. What we have")

# %% [markdown]
# ## 2. Is `score` the star rating?
# **Guess written before looking:** `score` is the 1 to 5 star rating the player gave, because that is what Google Play reviews carry and the column is called `score`.

# %%
sc = raw.score
is_star = bool(sc.between(1, 5).all() and (sc == sc.round()).all())
verdict("`score` is a 1 to 5 star rating", is_star, f"it ranges from {sc.min():.3f} to {sc.max():.3f}, has {sc.nunique()} distinct values and its median is {sc.median():.4f}. Whole stars would be 1, 2, 3, 4, 5. So it is not a star rating.")
R["score min"] = float(sc.min()); R["score median"] = float(sc.median()); R["score distinct values"] = int(sc.nunique())
fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
axs[0].hist(sc, bins=40, color=BLUE); axs[0].set_xlabel("`score` as given in the file"); axs[0].set_ylabel("reviews")
axs[1].hist(np.log10(1 - sc.clip(upper=1 - 1e-6) + 1e-6), bins=40, color=BLUE); axs[1].set_xlabel("log10 of (1 - score): -3 means 99.9% sure")
rep.fig(fig, "score_not_stars", f"`score` runs from {sc.min():.2f} to {sc.max():.4f} with {sc.nunique()} distinct values, and {(sc > .99).mean():.0%} of rows are above 0.99. Whole stars would be five values. It looks like a model's confidence, and the next check confirms it.", "0. What we have")

# %%
res = raw.result.apply(lambda s: __import__("ast").literal_eval(s)[0])
lab = res.apply(lambda r: r["label"]); cf = res.apply(lambda r: r["score"])
same_label = float((lab == raw.sentiment).mean()); same_conf = float(np.isclose(cf, raw.score).mean())
R["share where result label equals sentiment"] = same_label; R["share where result score equals score"] = same_conf
say(f"The `result` column holds a small list like `[{{'label': 'POSITIVE', 'score': 0.9977}}]`. Its label equals `sentiment` in **{same_label:.1%}** of rows and its number equals `score` in **{same_conf:.1%}**. So `sentiment` is the output of a pretrained text classifier and `score` is its confidence.")
fig, ax = plt.subplots(figsize=(6, 3.4))
ax.bar(["label matches `sentiment`", "number matches `score`"], [same_label, same_conf], color=BLUE); ax.set_ylim(0, 1.05); ax.set_ylabel("share of 944 rows")
for i, v in enumerate([same_label, same_conf]): ax.text(i, v + .01, f"{v:.1%}", ha="center")
rep.fig(fig, "result_matches", f"The raw model output in `result` matches `sentiment` in {same_label:.1%} of rows and `score` in {same_conf:.1%}. The label is a machine's answer, so this study measures how well cheap text models copy it. It cannot say how well text predicts what a player felt.", "0. What we have")

# %% [markdown]
# ## 3. How many of each label?
# **Guess:** close to a 50/50 mix, since the old README says it used SMOTE (a trick for lopsided classes), which only matters if the classes are lopsided.

# %%
vc = d.sentiment.value_counts()
pos_share = float(d.y.mean())
verdict("close to 50/50", abs(pos_share - .5) < .1, f"{vc['POSITIVE']} positive and {vc['NEGATIVE']} negative, a positive share of {pos_share:.1%}. That is mildly uneven at most.")
R["positive share"] = pos_share
fig, ax = plt.subplots(figsize=(4.6, 3.2))
ax.bar(vc.index, vc.values, color=[POS if i == "POSITIVE" else NEG for i in vc.index])
for i, v in enumerate(vc.values): ax.text(i, v + 5, f"{v}", ha="center")
ax.set_ylabel("reviews")
rep.fig(fig, "class_balance", f"The file holds {vc['POSITIVE']} positive and {vc['NEGATIVE']} negative reviews ({pos_share:.1%} positive) and no neutral class, although the old README lists one. A split this even does not need oversampling tricks; notebook 02 tests that.", "0. What we have")

# %% [markdown]
# ## 4. How long are the reviews?
# **Why:** the file name says "MostRelevant", so I expect Google's ranking to favour long, informative reviews. The shortest review tells me whether "short reviews" can even be studied here.

# %%
ch = d.n_chars
R["min characters"] = int(ch.min()); R["max characters"] = int(ch.max()); R["median characters"] = float(ch.median()); R["median words"] = float(d.n_words.median())
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.hist(ch, bins=50, color=BLUE); ax.axvline(500, color=NEG, ls="--"); ax.set_xlabel("characters per review"); ax.set_ylabel("reviews")
cut500 = int((ch >= 495).sum())
rep.fig(fig, "length_hist", f"Every review is between {ch.min()} and {ch.max()} characters (median {ch.median():.0f}, about {d.n_words.median():.0f} words). {cut500} reviews are within 5 characters of 500, so 500 acts as a ceiling and the file holds no truly short reviews. Here 'short' will mean the shortest quarter, under {ch.quantile(.25):.0f} characters.", "0. What we have")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.scatter(d.n_chars, d.n_words, s=7, alpha=.5, color=BLUE); ax.set_xlabel("characters"); ax.set_ylabel("words")
r = np.corrcoef(d.n_chars, d.n_words)[0, 1]
rep.fig(fig, "chars_vs_words", f"Characters and words move together (correlation {r:.2f}), so one length measure is enough. I use words below because a person reads in words.", "0. What we have")

# %% [markdown]
# ## 5. When were the reviews written, and for which game version?
# **Why:** games change every six weeks. If the text of complaints changes with the version, a model trained early can fail later. The timeline also decides how I cut the exam.

# %%
fig, ax = plt.subplots(figsize=(9, 3.6))
wk = d.assign(week=d.t.dt.to_period("W").dt.start_time).groupby(["week", "version"]).size().unstack(fill_value=0)
wk.plot(kind="bar", stacked=True, ax=ax, width=.9, colormap="viridis"); ax.set_ylabel("reviews per week")
ax.set_xticklabels([x.strftime("%d %b") for x in wk.index], rotation=60, fontsize=7); ax.set_xlabel("week starting")
span = (d.t.max() - d.t.min()).days
R["first review"] = str(d.t.min().date()); R["last review"] = str(d.t.max().date())
rep.fig(fig, "timeline", f"Reviews run from {d.t.min():%d %b %Y} to {d.t.max():%d %b %Y} ({span} days). Half of them are dated after {d.t.median():%d %b}, and version 4.5.0 only appears from {d[d.version=='4.5.0'].t.min():%d %b}.", "0. What we have")

# %%
vv = d.version.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(5.2, 3.2))
ax.bar(vv.index, vv.values, color=BLUE)
for i, v in enumerate(vv.values): ax.text(i, v + 5, str(v), ha="center")
ax.set_ylabel("reviews"); ax.set_xlabel("game version at time of review")
same_ver = float((raw.reviewCreatedVersion == raw.appVersion).mean())
R["share where reviewCreatedVersion equals appVersion"] = same_ver
rep.fig(fig, "versions", f"Five game versions appear, but {vv['4.4.0']} reviews are 4.4.0 and {vv['4.5.0']} are 4.5.0; the other three have {int(vv.drop(['4.4.0','4.5.0']).sum())} reviews together. The two version columns are the same in {same_ver:.0%} of rows, so one is redundant.", "0. What we have")

# %% [markdown]
# ## 6. Health check of every column

# %%
health = pd.DataFrame({"missing %": 100 * raw.isna().mean(), "distinct": raw.nunique()}).sort_values("missing %", ascending=False)
fig, ax = plt.subplots(figsize=(7.5, 4))
health["missing %"].plot(kind="barh", ax=ax, color=BLUE); ax.invert_yaxis(); ax.set_xlabel("missing (%)")
mc = health[health["missing %"] > 0]
R["columns with missing values"] = int(len(mc))
rep.fig(fig, "missing", f"Only {len(mc)} of {n_cols} columns have gaps: {', '.join(mc.index)}. The reply columns are empty for {raw.replyContent.isna().mean():.0%} of rows because the studio answers few reviews. The text and the label are never missing.", "0. What we have")

# %%
fig, ax = plt.subplots(figsize=(6.5, 3.6))
ax.hist(np.log10(raw.thumbsUpCount + 1), bins=40, color=BLUE); ax.set_xlabel("log10 (thumbs up + 1)"); ax.set_ylabel("reviews")
top = raw.thumbsUpCount.nlargest(5).tolist()
rep.fig(fig, "thumbs_tail", f"Thumbs-up counts are very lopsided: median {raw.thumbsUpCount.median():.0f}, mean {raw.thumbsUpCount.mean():.0f}, maximum {raw.thumbsUpCount.max():,}. A few popular reviews hold most of the votes, so I use ranks or logs when I compare groups.", "0. What we have")

# %% [markdown]
# ## 7. Copies and repeat authors
# **Why:** if the same review appears twice, a random split puts one copy in training and one in test, and the score looks better than it is.

# %%
g, S = near_dup_groups(d.text, 0.5)
sizes = np.bincount(g)
pairs_hi = int((S.data >= 0.5).sum() // 2)
mx = float(S.max())
R["exact duplicate reviews"] = int(raw.content.duplicated().sum()); R["near-duplicate pairs at cosine 0.5"] = pairs_hi; R["largest near-duplicate group"] = int(sizes.max())
fig, ax = plt.subplots(figsize=(6.5, 3.4))
sims = S.max(axis=1).toarray().ravel()
ax.hist(sims, bins=40, color=BLUE); ax.axvline(.5, color=NEG, ls="--"); ax.set_xlabel("similarity to the most similar other review (1 = same words)"); ax.set_ylabel("reviews")
rep.fig(fig, "nearest_similarity", f"No exact duplicates ({raw.content.duplicated().sum()}). {pairs_hi} pair(s) of near copies (similarity 0.5 or more; the closest pair is {mx:.2f}), and {int((sims>=.3).sum())} reviews have a neighbour above 0.3. Cheap to guard: I keep near copies on the same side of every split.", "0. What we have")

# %%
an = raw.userName.value_counts()
dev_i, exam_i = split_exam(d)
R["dev rows"] = int(len(dev_i)); R["exam rows"] = int(len(exam_i)); R["exam starts"] = str(d.t.iloc[exam_i].min().date())
fig, ax = plt.subplots(figsize=(8, 3.2))
ax.scatter(d.t.iloc[dev_i], np.zeros(len(dev_i)), s=6, color=BLUE, label=f"dev ({len(dev_i)})"); ax.scatter(d.t.iloc[exam_i], np.ones(len(exam_i)), s=6, color=NEG, label=f"sealed exam ({len(exam_i)})")
ax.set_yticks([0, 1]); ax.set_yticklabels(["dev", "exam"]); ax.legend(loc="center left"); ax.grid(False)
rep.fig(fig, "exam_cut", f"The exam is the latest 20% of reviews: {len(exam_i)} reviews written from {d.t.iloc[exam_i].min():%d %b} on. This mimics real use (train on the past, face the future). {an[an>1].shape[0]} author name(s) repeat, which is too few to matter.", "0. What we have")

# %% [markdown]
# ## 8. What did the old project claim?
# The old README reports about 85% accuracy and mentions three classes. The old notebook's own output shows accuracy 0.842 on a test set of 95 reviews. How wide is the uncertainty on 95 reviews?

# %%
lo, hi = wilson(80, 95)
R["old notebook accuracy"] = 80 / 95; R["old notebook test rows"] = 95; R["old accuracy 95% low"] = float(lo); R["old accuracy 95% high"] = float(hi)
fig, ax = plt.subplots(figsize=(6, 2.6))
ax.errorbar([80 / 95], [0], xerr=[[80 / 95 - lo], [hi - 80 / 95]], fmt="o", color=BLUE, capsize=4); ax.set_yticks([]); ax.set_xlim(.6, 1); ax.set_xlabel("accuracy"); ax.axvline(.85, color=GREY, ls=":")
rep.fig(fig, "old_claim_range", f"The old notebook scored {80/95:.1%} on 95 reviews, which really means anywhere from {lo:.0%} to {hi:.0%}. The README's 'about 85%' and its neutral class do not match the file (two labels). This study uses a larger, time-ordered exam and gives ranges.", "0. What we have")
say(f"**Takeaway of part 0.** The file is {n_rows} English Google Play reviews with a machine-made two-class label and no star rating. The question 'predict the star rating' cannot be answered from it, so the study answers: how well do simple text models copy the teacher's label, and where do they disagree?")

# %%
d[["reviewId", "t", "version", "y", "teacher_conf", "n_chars", "n_words"]].head(3)
rep.count()
