# %% [markdown]
# # Amazon Fine Food Reviews, part 1: audit, clean, explore
#
# Part 0 was a first look. Now each oddity becomes a counted rule, and I check my guesses about how reviews, users and products behave.
#
# **How this notebook works**
# 1. **Audit and clean on the whole file.** Every rule prints how many rows it touches.
# 2. **Who writes the reviews?** One user can write hundreds of reviews and one review can be posted under several products. This matters later, because a model that sees a user in training and again in testing can cheat by memorising that user's style.
# 3. **Hypotheses before charts.** I write down guesses with numbers first, then test each one and say if I was right. A scoreboard at the end lists every verdict.
# 4. **Stars, length, style and time.** What do positive and negative reviews look like, and how does that change over the years?
# 5. **Helpfulness votes.** Who gets votes at all, and does the vote share track anything but length and age?
#
# **Words I use**
# * **Repeat copy**: the same user, at the same second, with the same text, under a different product. It is one review counted several times.
# * **Log-odds of a word**: how many times more likely the word is in positive reviews than in negative ones, on a log scale. Zero means equally likely, +1 means about 2.7 times as likely in positive reviews.
# * **Lorenz curve**: sort users from the busiest down and plot the running share of all reviews they wrote. A bowed-out curve means a few users write most reviews.
# * **Jaccard overlap**: of all the words in two lists, the share that are in both. 1 means identical lists.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd(); PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt, seaborn as sns
from scipy import stats
from IPython.display import display, Markdown
from sklearn.feature_extraction.text import CountVectorizer
from reportkit import Report, stage
from data import load_raw, audit, clean, pool, sentiment, SMOKE, FRAC, MIN_VOTES
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/amazon_smoke" if SMOKE else PROJ); BLUE, RED, GREY, GREEN = "#2f6db5", "#c0504d", "#8c8c8c", "#4f9d69"
SEC = {"a": "1. Audit and cleaning", "b": "2. Users, products and repeat copies", "c": "3. Stars, length and style", "d": "4. Time", "e": "5. Helpfulness votes", "f": "6. Hypothesis scoreboard"}
HYP = []
def verdict(tag, ok, text):
    HYP.append((tag, "confirmed" if ok else "not confirmed", text)); display(Markdown(f"**{tag}: {'confirmed' if ok else 'not confirmed'}.** {text}"))
with stage("load", 900): raw = load_raw()
print(raw.shape)

# %% [markdown]
# ## Hypotheses, written before any chart in this notebook
# * **H1** Repeat copies exist and are at least 1% of rows.
# * **H2** All copies of one review carry the same star rating (it is one review).
# * **H3** The busiest 1% of users write more than 5% of all reviews.
# * **H4** Negative reviews (1-2 stars) have a longer median length than positive ones (4-5 stars).
# * **H5** 5-star reviews use more exclamation marks per 100 words than 1-star reviews.
# * **H6** The positive share moved by more than 2 points between the first and last 3 years with enough data.
# * **H7** Users with 10 or more reviews give higher average stars than users with a single review.
# * **H8** Older reviews have more voters (they had longer to collect votes).
# * **H9** Reviews that get votes are longer than reviews that get none.

# %% [markdown]
# ## 1. Audit on the whole file

# %%
a = audit(raw); display(pd.Series(a, name="rows").to_frame())
iss = {k: v for k, v in a.items() if k != "rows"}
fig, ax = plt.subplots(figsize=(9.5, 4)); ax.barh(list(iss)[::-1], [max(v, .5) for v in list(iss.values())[::-1]], color=RED); ax.set_xscale("log")
for i, v in enumerate(list(iss.values())[::-1]): ax.text(max(v, .5), i, f" {v:,}", va="center")
ax.set_xlabel("rows (log scale)"); ax.set_title("Problems found in the raw table")
big = max(iss, key=iss.get)
rep.fig(fig, "audit_counts", f"The biggest finding is '{big}' with {iss[big]:,} rows ({iss[big]/a['rows']*100:.1f}% of {a['rows']:,}); the second is '{sorted(iss, key=iss.get)[-2]}' with {sorted(iss.values())[-2]:,}.", SEC["a"])

# %%
dup_cols = ["user", "time", "text"]
g = raw.groupby(dup_cols).agg(n=("item", "size"), n_item=("item", "nunique"), n_score=("score", "nunique")).reset_index(drop=True)
copies = g[g.n > 1]
fig, ax = plt.subplots(figsize=(7, 3.5)); vc = copies.n.clip(upper=8).value_counts().sort_index()
ax.bar(vc.index.astype(str).str.replace("8", "8+"), vc.values, color=BLUE); ax.set_yscale("log"); ax.set_xlabel("copies of one review"); ax.set_ylabel("reviews (log)")
ax.set_title("How many copies does one repeated review have?")
share_dup = a["same user + same second + same text (repeat copies)"] / a["rows"]
rep.fig(fig, "copy_group_sizes", f"{len(copies):,} reviews were posted more than once; the largest has {int(copies.n.max())} copies. Extra copies are {share_dup*100:.1f}% of rows.", SEC["b"])
agree = (copies.n_score == 1).mean() if len(copies) else np.nan
verdict("H1", share_dup >= .01, f"repeat copies are {share_dup*100:.2f}% of rows (guess was at least 1%).")
verdict("H2", agree >= .999, f"{agree*100:.2f}% of repeated reviews carry one star value across all copies.")

# %%
tx = raw.groupby("text").user.nunique(); reuse = tx[tx > 1]
lab = pd.cut(reuse, [1, 2, 3, 5, 10, 10**9], labels=["2 users", "3 users", "4-5 users", "6-10 users", "11+ users"])
fig, ax = plt.subplots(figsize=(7, 3.4)); vc = lab.value_counts().reindex(["2 users", "3 users", "4-5 users", "6-10 users", "11+ users"])
ax.bar(vc.index, vc.values.astype(float), color=GREEN); ax.set_ylabel("distinct texts"); ax.set_title("The same text written by different users")
top_t = reuse.sort_values(ascending=False).head(1)
rep.fig(fig, "same_text_many_users", f"{len(reuse):,} distinct texts appear under 2 or more different users; the most reused text has {int(top_t.iloc[0]) if len(top_t) else 0} users. {'Even after removing repeat copies, a random split can put the same words in train and test.' if len(reuse) else 'No text is shared across users in this table.'}", SEC["b"])
rep.result("distinct texts used by 2+ users", len(reuse))

# %% [markdown]
# ## 2. Clean and take the modelling pool
# Rules: drop empty text, blank out impossible vote counts, remove repeat copies (keep the first), turn html tags into spaces. Then keep a fixed share of users (all of their reviews) so the later notebooks run in a minute.

# %%
cl, log = clean(raw); display(log)
fig, ax = plt.subplots(figsize=(8.5, 3.2)); ax.barh(log.rule[::-1], log.rows[::-1].clip(lower=.5), color=RED); ax.set_xscale("log")
for i, v in enumerate(log.rows[::-1]): ax.text(max(v, .5), i, f" {v:,}", va="center")
ax.set_xlabel("rows touched (log scale)"); ax.set_title("Cleaning rules and rows touched")
rep.fig(fig, "cleaning_log", f"Cleaning removes {len(raw)-len(cl):,} of {len(raw):,} rows ({(len(raw)-len(cl))/len(raw)*100:.1f}%) and rewrites html in {int(log.rows.iloc[-1]):,} reviews.", SEC["a"])
rep.result("rows after cleaning", len(cl))
d = pool(cl); print(f"modelling pool: {len(d):,} reviews of {d.user.nunique():,} users ({FRAC*100:.0f}% of users)")
rep.result("pool reviews", len(d)); rep.result("pool user share", FRAC)
d["n_words"] = d.text.str.split().str.len().clip(lower=1)
d["excl100"] = 100 * d.text.str.count("!") / d.n_words
d["caps"] = d.text.str.count(r"[A-Z]") / d.text.str.count(r"[A-Za-z]").clip(lower=1)
s = sentiment(d); print("sentiment table:", len(s), "| positive share", round(s.y.mean(), 3))

# %% [markdown]
# ## 3. Users and products

# %%
up = cl.groupby("user").size(); ip = cl.groupby("item").size()
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
for ax, v, nm, c in [(axs[0], up, "user", BLUE), (axs[1], ip, "product", GREEN)]:
    vc = v.value_counts().sort_index(); ax.scatter(vc.index, vc.values, s=10, color=c); ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel(f"reviews per {nm}"); ax.set_ylabel(f"number of {nm}s"); ax.set_title(f"Reviews per {nm}")
rep.fig(fig, "reviews_per_user_and_product", f"Most users write 1 review (median {int(up.median())}) but the busiest wrote {int(up.max()):,}; the busiest product has {int(ip.max()):,} reviews (median {int(ip.median())}).", SEC["b"])
srt = np.sort(up.values)[::-1]; cum = np.cumsum(srt) / srt.sum(); top1 = cum[max(int(len(srt) * .01) - 1, 0)]
fig, ax = plt.subplots(figsize=(5.5, 4)); x = np.arange(1, len(srt) + 1) / len(srt)
ax.plot(x * 100, cum * 100, color=BLUE); ax.plot([0, 100], [0, 100], color=GREY, ls="--"); ax.axvline(1, color=RED, ls=":")
ax.set_xlabel("busiest users, % of all users"); ax.set_ylabel("% of all reviews"); ax.set_title("Who writes the reviews?")
rep.fig(fig, "user_lorenz", f"The busiest 1% of users ({max(int(len(srt)*.01),1):,} people) wrote {top1*100:.1f}% of reviews; {(up==1).mean()*100:.0f}% of users wrote exactly one.", SEC["b"])
verdict("H3", top1 > .05, f"the busiest 1% of users wrote {top1*100:.1f}% of reviews (guess: more than 5%).")
multi = cl.groupby("user").score.agg(["size", "nunique", "mean"]); m3 = multi[multi["size"] >= 3]
same = (m3["nunique"] == 1).mean() if len(m3) else np.nan
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.hist(m3["mean"], bins=40, color=BLUE); ax.set_xlabel("a user's average stars (users with 3+ reviews)"); ax.set_ylabel("users")
ax.set_title("Users have habits")
habit_txt = ("Users have strong habits, so a user seen in training can make that same user's test reviews easier." if same > .2 else "Such rigid habits are rare, but milder habits still show in the average-star spread.")
rep.fig(fig, "user_star_habit", f"Of users with 3 or more reviews, {same*100:.1f}% always give the same star rating. {habit_txt}", SEC["b"])
rep.result("share of users with 3+ reviews who always give the same stars %", round(same * 100, 2))
bucket = pd.cut(cl.groupby("user").score.transform("size"), [0, 1, 4, 9, 10**9], labels=["1 review", "2-4", "5-9", "10+"])
sb = cl.assign(b=bucket).groupby("b", observed=True).score.agg(["mean", "size"]); pb = cl[cl.score != 3].assign(b=bucket).groupby("b", observed=True).score.apply(lambda x: (x >= 4).mean())
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.bar(sb.index.astype(str), sb["mean"], color=GREEN)
for i, (m, n) in enumerate(zip(sb["mean"], sb["size"])): ax.text(i, m, f"{m:.2f}\nn={n:,}", ha="center", va="bottom", fontsize=8)
ax.set_ylim(1, 5.4); ax.set_ylabel("average stars"); ax.set_xlabel("how many reviews the user wrote"); ax.set_title("Heavy users give different stars")
one, ten = sb["mean"].get("1 review", np.nan), sb["mean"].get("10+", np.nan)
rep.fig(fig, "stars_by_user_activity", f"One-review users average {one:.2f} stars and users with 10 or more average {ten:.2f}: a gap of {ten-one:+.2f}.", SEC["b"])
verdict("H7", ten > one, f"10+ review users average {ten:.2f} stars against {one:.2f} for one-review users.")

# %% [markdown]
# ## 4. Stars, length and style

# %%
st = d.groupby("score").agg(n=("score", "size"), words=("n_words", "median"), excl=("excl100", "mean"), caps=("caps", "mean"))
display(st)
d["lenb"] = pd.qcut(d.n_words, 6, duplicates="drop"); lb = d.groupby("lenb", observed=True).score.value_counts(normalize=True).unstack().reindex(columns=[1, 2, 3, 4, 5]).fillna(0)
fig, ax = plt.subplots(figsize=(8, 3.8)); bot = np.zeros(len(lb)); cols = [RED, "#e49a96", GREY, "#8fb3df", BLUE]
for k, c in zip(lb.columns, cols): ax.bar(range(len(lb)), lb[k].values * 100, bottom=bot, color=c, label=f"{k} stars"); bot += lb[k].values * 100
ax.set_xticks(range(len(lb))); ax.set_xticklabels([f"{int(i.left)}-{int(i.right)}" for i in lb.index], rotation=20); ax.set_xlabel("review length in words (equal-size groups)"); ax.set_ylabel("% of reviews"); ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(.5, -.28)); ax.set_title("Star mix by review length")
p5 = lb[5]
rep.fig(fig, "stars_by_length", f"The 5-star share is {p5.iloc[0]*100:.0f}% in the shortest length group and {p5.iloc[-1]*100:.0f}% in the longest, so length {'carries a clear signal' if abs(p5.iloc[0]-p5.iloc[-1]) > .05 else 'carries little signal on its own (gap under 5 points)'}.", SEC["c"])
mn, mp = d.n_words[d.score <= 2].median(), d.n_words[d.score >= 4].median()
verdict("H4", mn > mp, f"median words: {mn:.0f} for negative, {mp:.0f} for positive reviews.")
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
axs[0].bar(st.index.astype(str), st.excl, color=BLUE); axs[0].set_title("Exclamation marks per 100 words"); axs[0].set_xlabel("stars")
axs[1].bar(st.index.astype(str), st.caps * 100, color=GREEN); axs[1].set_title("Capital letters, % of letters"); axs[1].set_xlabel("stars")
rep.fig(fig, "style_by_star", f"Exclamation marks per 100 words: {st.excl.loc[1]:.2f} at 1 star and {st.excl.loc[5]:.2f} at 5 stars; capitals {st.caps.loc[1]*100:.1f}% and {st.caps.loc[5]*100:.1f}% of letters.", SEC["c"])
verdict("H5", st.excl.loc[5] > st.excl.loc[1], f"{st.excl.loc[5]:.2f} exclamation marks per 100 words at 5 stars against {st.excl.loc[1]:.2f} at 1 star.")

# %%
sw = s.sample(min(len(s), 60000), random_state=0)
cv = CountVectorizer(binary=True, stop_words="english", min_df=max(20, len(sw) // 3000), max_features=20000); X = cv.fit_transform(sw.text); yy = sw.y.to_numpy()
pp = (np.asarray(X[yy == 1].sum(0)).ravel() + 1) / (yy == 1).sum(); nn = (np.asarray(X[yy == 0].sum(0)).ravel() + 1) / (yy == 0).sum()
lo = pd.Series(np.log(pp / nn), index=cv.get_feature_names_out()).sort_values()
show = pd.concat([lo.head(15), lo.tail(15)])
fig, ax = plt.subplots(figsize=(7, 6.5)); ax.barh(show.index, show.values, color=[RED] * 15 + [BLUE] * 15); ax.axvline(0, color="k", lw=.8)
ax.set_xlabel("log-odds: positive minus negative (right = positive reviews)"); ax.set_title("Words that separate positive from negative reviews")
rep.fig(fig, "top_words_logodds", f"Strongest negative words: {', '.join(lo.index[:4])}; strongest positive words: {', '.join(lo.index[::-1][:4])}. The gap runs from {lo.min():.1f} to {lo.max():+.1f}.", SEC["c"])
rep.result("most negative words", ", ".join(lo.index[:8])); rep.result("most positive words", ", ".join(lo.index[::-1][:8]))

# %% [markdown]
# ## 5. Time

# %%
yc = d.groupby("year").size(); ok_years = yc[yc >= max(50, yc.max() * .02)].index
ys = d[d.year.isin(ok_years)].groupby("year").score.value_counts(normalize=True).unstack().reindex(columns=[1, 2, 3, 4, 5]).fillna(0)
fig, ax = plt.subplots(figsize=(8.5, 3.8)); bot = np.zeros(len(ys))
for k, c in zip(ys.columns, cols): ax.bar(ys.index.astype(str), ys[k].values * 100, bottom=bot, color=c, label=f"{k}"); bot += ys[k].values * 100
ax.set_ylabel("% of reviews"); ax.legend(title="stars", ncol=5, fontsize=8); ax.set_title("Star mix by year")
rep.fig(fig, "stars_by_year", f"5-star share by year ranges from {ys[5].min()*100:.0f}% to {ys[5].max()*100:.0f}%; years shown have at least {int(yc[ok_years].min()):,} reviews.", SEC["d"])
ps = s[s.year.isin(ok_years)].groupby("year").y.mean()
fig, ax = plt.subplots(figsize=(8.5, 3.4)); ax.plot(ps.index.astype(str), ps.values * 100, marker="o", color=BLUE); ax.set_ylabel("% positive (Task A rows)"); ax.set_title("Positive share by year")
k = min(3, len(ps) // 2); first, last = ps.iloc[:k].mean(), ps.iloc[-k:].mean()
rep.fig(fig, "positive_share_by_year", f"Positive share averages {first*100:.1f}% over the first {k} years and {last*100:.1f}% over the last {k} ({(last-first)*100:+.1f} points).", SEC["d"])
verdict("H6", abs(last - first) > .02, f"positive share moved {(last-first)*100:+.1f} points between the first and last {k} years.")
rep.result("positive share first years %", round(first * 100, 2)); rep.result("positive share last years %", round(last * 100, 2))

# %%
cvy = CountVectorizer(stop_words="english", max_features=20000, min_df=3); Xy = cvy.fit_transform(d.text); vocab = np.array(cvy.get_feature_names_out())
yrs = [y for y in ok_years if (d.year == y).sum() >= 300]
tops = {}
for y in yrs: tops[y] = set(vocab[np.argsort(-np.asarray(Xy[(d.year == y).to_numpy()].sum(0)).ravel())[:300]])
if len(yrs) >= 3:
    J = pd.DataFrame([[len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for b in yrs] for a in yrs], index=yrs, columns=yrs)
    fig, ax = plt.subplots(figsize=(6, 5)); sns.heatmap(J, annot=True, fmt=".2f", cmap="Blues", ax=ax, cbar=False, annot_kws={"size": 7}); ax.set_title("Overlap of each year's 300 most used words")
    off = J.values[~np.eye(len(yrs), dtype=bool)]
    rep.fig(fig, "vocab_overlap_by_year", f"Overlap between any two years' top-300 word lists runs from {off.min():.2f} to {off.max():.2f}; the pair furthest apart ({yrs[0]} vs {yrs[-1]}) shares {J.loc[yrs[0], yrs[-1]]:.2f}.", SEC["d"])
else: print("fewer than 3 years with 300+ reviews: vocabulary overlap figure skipped")

# %% [markdown]
# ## 6. Helpfulness votes

# %%
d["has_vote"] = (d.h_den > 0).astype(int); d["has5"] = (d.h_den >= MIN_VOTES).astype(int)
vy = d[d.year.isin(ok_years)].groupby("year").agg(any_vote=("has_vote", "mean"), five=("has5", "mean"), voters=("h_den", "mean"))
fig, ax = plt.subplots(figsize=(8.5, 3.6)); ax.plot(vy.index.astype(str), vy.any_vote * 100, marker="o", color=BLUE, label="any vote"); ax.plot(vy.index.astype(str), vy.five * 100, marker="o", color=RED, label="5+ votes")
ax.set_ylabel("% of reviews"); ax.legend(); ax.set_title("Share of reviews that got votes, by year of the review")
older = vy.five.iloc[0]; newer = vy.five.iloc[-1]; rho_age = stats.spearmanr(d.age_days, d.h_den.fillna(0))[0]
rep.fig(fig, "votes_by_year", f"Share with 5+ votes is {older*100:.1f}% for reviews from {vy.index[0]} and {newer*100:.1f}% for {vy.index[-1]}; rank correlation between age and voters is {rho_age:+.2f}.", SEC["e"])
verdict("H8", rho_age > 0, f"rank correlation of age (days) with number of voters is {rho_age:+.2f}.")
lv = d.groupby(pd.qcut(d.n_words, 6, duplicates="drop"), observed=True).agg(any_vote=("has_vote", "mean"), five=("has5", "mean"))
fig, ax = plt.subplots(figsize=(8, 3.6)); ax.bar(range(len(lv)), lv.five * 100, color=GREEN); ax.set_xticks(range(len(lv))); ax.set_xticklabels([f"{int(i.left)}-{int(i.right)}" for i in lv.index], rotation=20)
ax.set_xlabel("review length in words (equal-size groups)"); ax.set_ylabel("% with 5+ votes"); ax.set_title("Longer reviews collect votes")
vl = d[d.has5 == 1].n_words.median(); nv = d[d.has_vote == 0].n_words.median()
rep.fig(fig, "votes_by_length", f"Share with 5+ votes goes from {lv.five.iloc[0]*100:.1f}% (shortest group) to {lv.five.iloc[-1]*100:.1f}% (longest); median length is {vl:.0f} words for reviews with 5+ votes and {nv:.0f} for reviews with no vote.", SEC["e"])
verdict("H9", vl > nv, f"median length {vl:.0f} words (5+ votes) against {nv:.0f} (no vote).")
hv = d[d.has5 == 1]
fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
axs[0].hist(hv.helpful_share, bins=20, color=BLUE); axs[0].set_xlabel("helpful share (reviews with 5+ votes)"); axs[0].set_title("Task B target")
axs[1].scatter(hv.n_words, hv.helpful_share, s=5, alpha=.25, color=BLUE); axs[1].set_xscale("log"); axs[1].set_xlabel("words"); axs[1].set_ylabel("helpful share")
rep.fig(fig, "helpful_share_target", f"Among {len(hv):,} reviews with 5+ votes, the mean helpful share is {hv.helpful_share.mean():.2f} and {(hv.helpful_share==1).mean()*100:.0f}% have a perfect 1.0; the share and the word count have a rank correlation of {stats.spearmanr(hv.n_words, hv.helpful_share)[0]:+.2f}.", SEC["e"])
rep.result("Task B rows (5+ votes) in pool", len(hv)); rep.result("mean helpful share", round(float(hv.helpful_share.mean()), 3))

# %% [markdown]
# ## 7. Scoreboard

# %%
H = pd.DataFrame(HYP, columns=["hypothesis", "verdict", "evidence"]); display(H)
fig, ax = plt.subplots(figsize=(11, .6 + .42 * len(H))); ax.axis("off")
for i, r in H.iterrows():
    y = 1 - i / max(len(H), 1)
    ax.text(0, y, r.hypothesis, fontweight="bold", va="top"); ax.text(.07, y, r.verdict, color=GREEN if r.verdict == "confirmed" else RED, va="top")
    ax.text(.2, y, r.evidence[:105], va="top", fontsize=8)
ax.set_title("Hypotheses and verdicts", loc="left")
rep.fig(fig, "hypothesis_scoreboard", f"{(H.verdict=='confirmed').sum()} of {len(H)} hypotheses confirmed; not confirmed: {', '.join(H.hypothesis[H.verdict!='confirmed']) or 'none'}.", SEC["f"])
rep.result("hypotheses confirmed", f"{(H.verdict=='confirmed').sum()} of {len(H)}")
print("figures so far:", rep.count())
