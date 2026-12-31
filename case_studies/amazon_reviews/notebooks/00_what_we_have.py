# %% [markdown]
# # Amazon Fine Food Reviews, part 0: what is in this file?
#
# This is the first look, before any cleaning or modelling. I read raw rows, count the obvious things and write down what looks odd.
#
# **The data.** About half a million food reviews from Amazon, 1999 to 2012. Each row is one review: who wrote it (an anonymous user id), which product, how many stars (1 to 5), the date, the review text, a short summary line, and two vote counts (how many people clicked "helpful" and how many people voted at all).
#
# **Two questions this project asks.**
# * **Task A, sentiment.** From the text alone, can we tell a positive review (4 or 5 stars) from a negative one (1 or 2 stars)? Three-star reviews are left out because they are mixed by nature.
# * **Task B, helpfulness.** Among reviews that got at least 5 votes, what share of voters said "helpful"? And is that share just a story about how long the review is and how old it is?
#
# **Words I use**
# * **Skew**: one answer is far more common than the others. Here most reviews are 5 stars.
# * **Accuracy**: share of reviews we label correctly. When one class is huge, a model that always says "positive" already scores high, so accuracy alone can fool us.
# * **Majority baseline**: the accuracy of always guessing the most common answer.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, textwrap
from IPython.display import display, Markdown
from reportkit import Report, stage
from data import load_raw, audit, SMOKE, RAW
pd.set_option("display.width", 170, "display.max_columns", 30, "display.max_colwidth", 90)
rep = Report("/tmp/amazon_smoke" if SMOKE else PROJ); BLUE, RED, GREY = "#2f6db5", "#c0504d", "#8c8c8c"
with stage("load", 900): raw = load_raw()
print(RAW.name, raw.shape)
if SMOKE: print("SMOKE MODE: this is a made-up table that mimics the columns. Numbers below only check the code path.")

# %% [markdown]
# ## 1. Eyeball eight raw rows
# **Why:** numbers hide oddities that rows show at once: html tags, shouting, a review that says one thing and scores another.

# %%
look = raw.sample(8, random_state=1)[["score", "date", "h_num", "h_den", "user", "item", "text"]].copy()
look["date"] = look.date.dt.date; look["text"] = look.text.str.slice(0, 80)
display(look)
fig, ax = plt.subplots(figsize=(11, 4.2)); ax.axis("off")
y = 1.0
for _, r in look.iterrows():
    ax.text(0, y, f"{int(r.score)} stars | votes {r.h_num:.0f}/{r.h_den:.0f}", fontsize=9, fontweight="bold", va="top")
    ax.text(.17, y, textwrap.shorten(str(r.text), 105), fontsize=9, va="top"); y -= .12
ax.set_title("Eight random raw rows (cut to 80 characters)")
tags = int(look.text.str.contains("<").sum()); shout = int(((look.text.str.count(r"[A-Z]") / look.text.str.count(r"[A-Za-z]").clip(lower=1)) > .5).sum())
rep.fig(fig, "raw_rows_table", f"Raw rows as they sit in the file. In the {len(look)} rows shown, {tags} contain html-like tags and {shout} are mostly capitals (cut to 80 characters, so tags past that point are not counted), which is why the text gets cleaned before any word counting.", "0. What we have")

# %% [markdown]
# ## 2. Stars: how skewed are they?
# **Hypothesis written before looking:** most reviews will be 5 stars, and the next biggest bar will be 4. If so, the 4 and 5 stars together will cover well over half of the reviews.

# %%
sc = raw.score.value_counts().sort_index(); share = sc / sc.sum()
fig, ax = plt.subplots(figsize=(7, 3.6)); ax.bar(sc.index.astype(str), share.values * 100, color=[RED, RED, GREY, BLUE, BLUE])
for i, v in enumerate(share.values): ax.text(i, v * 100, f"{v*100:.1f}%", ha="center", va="bottom")
ax.set_xlabel("stars"); ax.set_ylabel("% of reviews"); ax.set_title("Star ratings")
top = share.idxmax(); pos_share = share[[4, 5]].sum() if {4, 5} <= set(share.index) else np.nan
rep.fig(fig, "star_counts", f"{int(top)} stars is the biggest bar at {share.max()*100:.1f}% of reviews, and 4 plus 5 stars together are {pos_share*100:.1f}%: " + ("the stars are heavily skewed to the top." if share.max() > .5 else "the stars are fairly spread out."), "0. What we have")
rep.result("share of reviews that are 5 stars %", round(share.get(5, np.nan) * 100, 2)); rep.result("share of reviews that are 4 or 5 stars %", round(pos_share * 100, 2))
verdict = "confirmed" if (top == 5 and share.sort_values().index[-2] == 4 and pos_share > .5) else "not confirmed"
display(Markdown(f"**Hypothesis (5 stars biggest, 4 second, together over half): {verdict}.** 5 stars = {share.get(5, np.nan)*100:.1f}%, 4 stars = {share.get(4, np.nan)*100:.1f}%."))

# %% [markdown]
# ## 3. What does skew do to accuracy?
# Task A keeps only the 1-2 star and 4-5 star reviews. A model that ignores the text and always says "positive" gets the majority baseline.

# %%
t = raw[raw.score != 3]; y = (t.score >= 4).astype(int); base = y.mean(); neg_share = 1 - base
fig, ax = plt.subplots(figsize=(7, 3.4))
ax.barh(["Always say positive"], [base * 100], color=BLUE); ax.barh(["Coin flip"], [50], color=GREY)
ax.text(base * 100, 0, f" {base*100:.1f}%", va="center"); ax.text(50, 1, " 50.0%", va="center")
ax.set_xlim(0, 105); ax.set_xlabel("accuracy %"); ax.set_title("Task A: what a model that reads nothing already scores")
rep.fig(fig, "always_positive_accuracy", f"Saying 'positive' for every review is already right {base*100:.1f}% of the time while catching 0 of the {int((1-y).sum()):,} negative reviews: a model only adds value above {base*100:.1f}%, so a model scoring {(base+.02)*100:.0f}% has gained 2 points.", "0. What we have")
rep.result("task A majority baseline accuracy %", round(base * 100, 2)); rep.result("task A negative reviews", int((1 - y).sum()))

# %% [markdown]
# ## 4. How long are the reviews, and does length differ between happy and unhappy writers?

# %%
words = raw.text.fillna("").str.split().str.len(); raw["n_words"] = words
fig, ax = plt.subplots(figsize=(8, 3.8)); bins = np.logspace(0, np.log10(max(words.max(), 10)), 50)
for lab, m, c in [("negative (1-2 stars)", raw.score <= 2, RED), ("positive (4-5 stars)", raw.score >= 4, BLUE)]:
    ax.hist(words[m].clip(lower=1), bins=bins, alpha=.55, density=True, label=f"{lab}, median {int(words[m].median())} words", color=c)
ax.set_xscale("log"); ax.set_xlabel("words in review (log scale: each step multiplies by 10)"); ax.set_ylabel("share of reviews"); ax.legend(); ax.set_title("Review length")
mn, mp = words[raw.score <= 2].median(), words[raw.score >= 4].median()
rep.fig(fig, "length_hist", f"Median length is {int(mn)} words for negative and {int(mp)} for positive reviews ({'negative reviews run longer' if mn > 1.1 * mp else 'positive reviews run longer' if mp > 1.1 * mn else 'about equal, within 10%'}); the longest review has {int(words.max()):,} words, so a log axis is needed.", "0. What we have")

# %% [markdown]
# ## 5. When were the reviews written?

# %%
yc = raw.groupby("year").size()
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.bar(yc.index.astype(str), yc.values, color=BLUE)
ax.set_ylabel("reviews"); ax.set_title("Reviews per year"); plt.xticks(rotation=45)
rep.fig(fig, "reviews_by_year", f"Years run from {yc.index.min()} to {yc.index.max()}; {yc.idxmax()} has the most reviews ({yc.max():,}) and the first year has {yc.iloc[0]:,}, {'so early years are thin and ' if yc.iloc[0] < .2 * yc.max() else ''}the last year is {'partial' if raw.date.max().month < 12 else 'complete'} (ends {raw.date.max().date()}).", "0. What we have")

# %% [markdown]
# ## 6. Votes: who gets any?
# Helpfulness only exists when somebody voted. If most reviews have no votes, the helpfulness task describes a special group of reviews, so I count it.

# %%
den = raw.h_den; any_v = (den > 0).mean(); five = (den >= 5).mean()
fig, axs = plt.subplots(1, 2, figsize=(10, 3.5))
axs[0].bar(["no vote", "1-4 votes", "5 or more"], [(den == 0).mean() * 100, ((den > 0) & (den < 5)).mean() * 100, five * 100], color=[GREY, BLUE, RED])
axs[0].set_ylabel("% of reviews"); axs[0].set_title("Share of reviews by number of voters")
axs[1].hist(den[den > 0].clip(upper=60), bins=40, color=BLUE); axs[1].set_yscale("log"); axs[1].set_xlabel("voters per review (clipped at 60)"); axs[1].set_title("Voters among reviews with any vote")
rep.fig(fig, "votes_overview", f"Only {any_v*100:.1f}% of reviews have any vote and {five*100:.1f}% have 5 or more, so Task B covers a small, special slice ({int((den>=5).sum()):,} reviews).", "0. What we have")
rep.result("share of reviews with 5 or more votes %", round(five * 100, 2))

# %% [markdown]
# ## 7. Oddities spotted in the raw text
# I count a few things I saw: html tags, web links, all-caps shouting, very short or very long text. The cleaning rules come in part 1.

# %%
t = raw.text.fillna("")
odd = {"html tags (<br /> and friends)": t.str.contains(r"<[^>]+>", regex=True).sum(), "web links": t.str.contains(r"http|www\.", regex=True).sum(),
       "mostly capital letters": ((t.str.count(r"[A-Z]") / t.str.count(r"[A-Za-z]").clip(lower=1)) > .5).sum(), "under 3 words": (raw.n_words < 3).sum(),
       "over 500 words": (raw.n_words > 500).sum(), "no letters at all": (t.str.count(r"[A-Za-z]") == 0).sum()}
fig, ax = plt.subplots(figsize=(8, 3.4)); ax.barh(list(odd)[::-1], list(odd.values())[::-1], color=RED)
for i, v in enumerate(list(odd.values())[::-1]): ax.text(v, i, f" {int(v):,} ({v/len(raw)*100:.2f}%)", va="center")
ax.set_xlabel("reviews"); ax.set_title("Oddities in the raw text")
worst = max(odd, key=odd.get)
rep.fig(fig, "text_oddities", f"The most common oddity is '{worst}' ({int(odd[worst]):,} reviews, {odd[worst]/len(raw)*100:.1f}% of rows); html tags and shouting will distort word counts if left alone.", "0. What we have")
rep.result("rows in raw file", len(raw))
print("figures so far:", rep.count())
