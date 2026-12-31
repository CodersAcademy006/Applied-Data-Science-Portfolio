# %% [markdown]
# # Book recommender, part 1: audit, clean and look at the readers and the books
#
# Part 0 listed what looked odd. Here each oddity becomes a counted rule, and I look at how people rate, how books differ, and which signals a recommender could use.
#
# **The question.** What do the ratings say about reading taste, and what will a recommender have to survive (very short reader histories, a popularity count that is flattened by the way the file was made, junk tags)?
#
# **How this notebook works**
# 1. **Clean.** Every rule says how many rows it removes.
# 2. **Hypotheses first.** I write my guesses with numbers before drawing any chart; each gets a verdict computed in code after the evidence.
# 3. **Readers, books, authors, tags**, one section each, with one figure per question.
#
# **Words I use**
# * **Lift**: how many times more likely something is in one group than overall. Lift 1 means no difference.
# * **Spearman correlation**: how well two columns agree on ranking (1 = same order, 0 = unrelated, -1 = opposite). It ignores the exact size of numbers.
# * **Lorenz curve**: sort items from smallest to largest, then plot the running share of the total. A straight diagonal means everyone has the same amount; a bent curve means a few have most.
# * **Junk tag**: a tag that describes a reader's shelf ("to-read", "owned") and says nothing about the book's content.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy import stats
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/book_recommender_smoke" if D.SMOKE else PROJ)
HYP = []
def verdict(tag, ok, text):
    HYP.append((tag, bool(ok)))
    display(Markdown(f"**{tag}: {'confirmed' if ok else 'not confirmed'}.** {text}"))
with stage("load", 300): r, books, info = D.load_clean()
bt, tagtab = D.load_tags()
print(info, "| smoke" if D.SMOKE else "| full")

# %% [markdown]
# ## 1. Hypotheses, written before looking
# Numbers are fixed now so that I cannot bend them later.
#
# * **H1 (liking is common).** At least 60% of ratings are 4 or 5 stars.
# * **H2 (harsh and generous readers).** Among readers with 10 or more ratings, the standard deviation of the reader's mean rating is above 0.4 stars, so a reader's own scale matters.
# * **H3 (book quality is shared).** A book's average in this file and its Goodreads average agree in rank: Spearman above 0.5.
# * **H4 (the popularity count is flat).** The top 10% of books by count hold under 12% of the ratings in this file, while the top 10% by Goodreads count hold over 50% of all Goodreads ratings.
# * **H5 (readers do not lean to popular books).** The mean Goodreads-popularity percentile of the books a reader rated is within 0.05 of 0.5 on average. If so, "most popular" has no special reason to hit held-out ratings.
# * **H6 (busy readers are tougher).** Readers with more ratings give lower averages: Spearman between a reader's rating count and mean rating is negative.
# * **H7 (tags are polluted).** At least 4 of the 10 heaviest tags are junk (shelf tags, not content).
# * **H8 (authors repeat).** If a reader liked one book by an author and rated another by the same first author, the chance the second is also liked is at least 1.2 times the overall chance.
# * **H9 (very sparse).** Fewer than 0.5% of the possible (reader, book) cells hold a rating.
# * **H10 (older books score higher).** Books first published before 1980 have a higher average Goodreads rating than books from 2000 or later (survivorship: only good old books are still read).

# %% [markdown]
# ## 2. Cleaning rules, each with its cost

# %%
rules = [("raw rows", info["rows_before"]), ("remove repeated (reader, book) pairs, keep the last", -info["duplicate_pairs_dropped"]), ("rows used", info["ratings"])]
display(pd.DataFrame(rules, columns=["step", "rows"]))
rep.result("rows after dedup", info["ratings"]); rep.result("readers", info["users"])
n_u = r.groupby("u").size(); n_i = r.groupby("i").size()
books["gr_pct"] = books.ratings_count.rank(pct=True)
# a reader's rating minus the reader's own mean: the part of a rating that comes from the book and the moment, with the reader's habit removed
r["um"] = r.groupby("u").rating.transform("mean"); r["off"] = r.rating - r.um
r["gr_pct"] = books.gr_pct.values[r.i.values]
print("readers:", r.u.nunique(), "| books rated:", r.i.nunique(), "| ratings:", len(r))

# %% [markdown]
# ## 3. How readers rate

# %%
vc = r.rating.value_counts(normalize=True).sort_index() * 100
grp = pd.cut(r.u.map(n_u), [0, 4, 9, 29, 1000], labels=["2-4 ratings", "5-9", "10-29", "30+"])
tab = pd.crosstab(grp, r.rating, normalize="index") * 100
fig, ax = plt.subplots(figsize=(7.5, 3.6)); tab.plot(kind="bar", ax=ax, width=.8, colormap="viridis"); ax.set_ylabel("% of the group's ratings"); ax.set_xlabel("how many ratings the reader has"); ax.legend(title="stars", ncol=5, fontsize=8); ax.set_title("Star mix by reader activity"); plt.xticks(rotation=0)
like_share = float(vc[4] + vc[5])
rep.fig(fig, "stars_by_activity", f"Likes (4 or 5 stars) make up {like_share:.0f}% of all ratings, {tab.loc[tab.index[0], [4,5]].sum():.0f}% for readers with 2 to 4 ratings and {tab.loc[tab.index[-1], [4,5]].sum():.0f}% for readers with 30 or more.", "3. How readers rate")
verdict("H1", like_share >= 60, f"{like_share:.1f}% of ratings are 4 or 5 stars (threshold 60%).")
rep.result("like share %", like_share)

# %%
us = r.groupby("u").agg(n=("rating", "size"), mean=("rating", "mean"), sd=("rating", "std"), nu=("rating", "nunique"))
big = us[us.n >= 10]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
ax[0].hist(big["mean"], bins=40, color="#4c78a8"); ax[0].set_xlabel("reader's mean rating (readers with 10+ ratings)"); ax[0].set_ylabel("readers"); ax[0].set_title("Harsh and generous readers")
ax[1].scatter(us.n, us["mean"], s=2, alpha=.15, color="#4c78a8"); ax[1].set_xscale("log"); ax[1].set_xlabel("ratings the reader gave"); ax[1].set_ylabel("reader's mean rating"); ax[1].set_title("Mean rating against activity")
sd_means = big["mean"].std(); rho_n = stats.spearmanr(us.n, us["mean"]).statistic
rep.fig(fig, "reader_means", f"Among {len(big):,} readers with 10+ ratings the mean rating has a standard deviation of {sd_means:.2f} stars (10th to 90th percentile {big['mean'].quantile(.1):.2f} to {big['mean'].quantile(.9):.2f}), so one reader's 4 can mean something different from another's. Across all readers the rank correlation between activity and mean rating is {rho_n:.2f}.", "3. How readers rate")
verdict("H2", sd_means > 0.4, f"spread of reader means is {sd_means:.2f} stars (threshold 0.4).")
verdict("H6", rho_n < 0, f"Spearman between ratings given and mean rating is {rho_n:.3f}.")
rep.result("sd of reader means", float(sd_means)); rep.result("spearman activity vs mean", float(rho_n))

# %%
one_val = (big.nu == 1).mean(); one_all = (us.nu == 1).mean()
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.hist(r.off, bins=np.arange(-4, 4.1, .25), color="#54a24b"); ax.set_xlabel("rating minus the reader's own mean"); ax.set_ylabel("ratings"); ax.set_title("What is left of a rating after removing the reader's habit")
rep.fig(fig, "rating_minus_reader_mean", f"After subtracting each reader's own mean, ratings spread with standard deviation {r.off.std():.2f} stars. {100*one_all:.0f}% of all readers give every book the same stars (mostly readers with 2 or 3 ratings; among readers with 10+ ratings only {100*one_val:.1f}% do), so for them there is no taste signal in the stars at all.", "3. How readers rate")
rep.result("readers giving one star value only %", float(100 * one_all))

# %%
cum = np.sort(n_u.values)[::-1].cumsum() / n_u.sum()
x = np.arange(1, len(cum) + 1) / len(cum)
fig, ax = plt.subplots(figsize=(6, 3.8)); ax.plot(x * 100, cum * 100, color="#4c78a8"); ax.plot([0, 100], [0, 100], "k:", lw=1); ax.set_xlabel("% of readers (busiest first)"); ax.set_ylabel("% of all ratings"); ax.set_title("Who gives the ratings?")
top10 = cum[int(.1 * len(cum)) - 1] * 100; half = (cum >= .5).argmax() / len(cum) * 100
rep.fig(fig, "reader_concentration", f"The busiest 10% of readers give {top10:.0f}% of all ratings; half of all ratings come from the busiest {half:.0f}% of readers. A model trained on all ratings therefore learns mostly from heavy readers.", "3. How readers rate")
rep.result("top 10% readers share of ratings %", float(top10))

# %% [markdown]
# ## 4. How books differ

# %%
bs = r.groupby("i").agg(n=("rating", "size"), mean=("rating", "mean"), liked=("rating", lambda x: (x >= 4).mean()))
bk = books.set_index("item").join(bs)
ok = bk.dropna(subset=["mean"]); rho3 = stats.spearmanr(ok["mean"], ok.average_rating).statistic
fig, ax = plt.subplots(figsize=(6, 4.2)); ax.scatter(ok.average_rating, ok["mean"], s=3, alpha=.3, color="#4c78a8"); ax.set_xlabel("Goodreads average rating (books.csv)"); ax.set_ylabel("average rating inside this file"); ax.set_title("Two measures of book quality")
lo = ok["mean"].min()
rep.fig(fig, "file_vs_goodreads_average", f"The average inside this file follows the Goodreads average (Spearman {rho3:.2f} over {len(ok):,} books), so book quality is a real shared signal; the file averages are noisier because each rests on only about {int(ok.n.median())} ratings and run as low as {lo:.2f}.", "4. How books differ")
verdict("H3", rho3 > .5, f"Spearman {rho3:.3f} (threshold 0.5).")
rep.result("spearman file avg vs goodreads avg", float(rho3))

# %%
def lorenz(v):
    s = np.sort(np.asarray(v, float)); c = np.cumsum(s) / s.sum(); return np.arange(1, len(s) + 1) / len(s), np.insert(c, 0, 0)[1:]
fig, ax = plt.subplots(figsize=(6, 4))
for v, lab, c in [(bk.n.fillna(0), "ratings per book in this file", "#4c78a8"), (bk.ratings_count, "Goodreads ratings_count", "#f58518")]:
    xx, yy = lorenz(v); ax.plot(xx * 100, yy * 100, label=lab, color=c)
ax.plot([0, 100], [0, 100], "k:", lw=1); ax.legend(); ax.set_xlabel("% of books (least rated first)"); ax.set_ylabel("cumulative % of ratings"); ax.set_title("Concentration of attention on books")
def top_share(v, p=.1):
    s = np.sort(np.asarray(v, float))[::-1]; return 100 * s[:int(p * len(s))].sum() / s.sum()
t_file, t_gr = top_share(bk.n.fillna(0)), top_share(bk.ratings_count)
rep.fig(fig, "popularity_lorenz", f"The top 10% of books hold {t_file:.0f}% of the ratings in this file but {t_gr:.0f}% of the Goodreads ratings. Popularity on Goodreads is very unequal; inside the file it is nearly flat.", "4. How books differ")
verdict("H4", t_file < 12 and t_gr > 50, f"top 10% share: file {t_file:.1f}% (limit 12%), Goodreads {t_gr:.1f}% (limit 50%).")
rep.result("top 10% books share, file %", float(t_file)); rep.result("top 10% books share, goodreads %", float(t_gr))

# %%
rp = r.groupby("u").gr_pct.mean(); rp10 = r[r.u.isin(n_u.index[n_u >= 10])].groupby("u").gr_pct.mean()
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.hist(rp, bins=40, color="#54a24b"); ax.axvline(.5, color="k", ls=":"); ax.set_xlabel("average Goodreads-popularity percentile of the books a reader rated (all readers)"); ax.set_ylabel("readers"); ax.set_title("Do readers rate popular books?")
rep.fig(fig, "reader_popularity_lean", f"On average a reader's rated books sit at popularity percentile {rp.mean():.2f} (1.0 = most popular book), or {rp10.mean():.2f} counting only readers with 10 or more ratings; 90% of readers fall between {rp.quantile(.05):.2f} and {rp.quantile(.95):.2f}. {'The file therefore gives readers no special lean towards popular books; this comes from how it was sampled and may not hold on the real site.' if abs(rp.mean() - .5) < .05 else ('Readers in the file lean away from the most popular books' if rp.mean() < .5 else 'Readers in the file lean towards the most popular books') + f' (the middle would be 0.50); this comes from how the file was sampled and may not hold on the real site.'}", "4. How books differ")
verdict("H5", abs(rp.mean() - .5) < .05, f"mean percentile {rp.mean():.3f} (threshold 0.5 +/- 0.05).")
rep.result("mean popularity percentile of rated books", float(rp.mean()))

# %%
r["dec"] = pd.qcut(r.gr_pct, 10, labels=False)
lk = r.groupby("dec").rating.apply(lambda x: (x >= 4).mean() * 100); cnt = r.groupby("dec").size()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].bar(lk.index + 1, lk.values, color="#4c78a8"); ax[0].set_xlabel("Goodreads popularity decile of the book (10 = most popular)"); ax[0].set_ylabel("% of ratings that are 4 or 5"); ax[0].set_title("Liked rate by popularity")
ax[1].bar(cnt.index + 1, cnt.values, color="#f58518"); ax[1].set_xlabel("same deciles"); ax[1].set_ylabel("ratings in this file"); ax[1].set_title("Ratings in the file by popularity")
rep.fig(fig, "liked_by_popularity", f"Books in the top popularity decile are liked {lk.iloc[-1]:.0f}% of the time against {lk.iloc[0]:.0f}% in the bottom decile, but each decile supplies {cnt.min()/len(r)*100:.1f}% to {cnt.max()/len(r)*100:.1f}% of the ratings: {'popular books are liked a bit more' if lk.iloc[-1] > lk.iloc[0] + 1 else 'popular books are not liked more'}, and {'they are rated about as often as other books' if (cnt.max() - cnt.min()) / cnt.mean() < .2 else 'they are rated more often'} in this file.", "4. How books differ")
rep.result("liked % top popularity decile", float(lk.iloc[-1])); rep.result("liked % bottom popularity decile", float(lk.iloc[0]))

# %%
yrs = books.set_index("item").original_publication_year
bk["decade"] = (bk.original_publication_year // 10 * 10).clip(1900, 2010)
dg = bk.groupby("decade").agg(n=("id", "size"), avg=("average_rating", "mean"))
old = bk[bk.original_publication_year < 1980].average_rating.mean(); new = bk[bk.original_publication_year >= 2000].average_rating.mean()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].bar(dg.index.astype(int).astype(str), dg.n, color="#4c78a8", width=.8); ax[0].set_xlabel("decade of first publication (1900 = anything earlier)"); ax[0].set_ylabel("books"); ax[0].set_title("Books by decade"); ax[0].tick_params(axis="x", rotation=60)
ax[1].plot(dg.index, dg.avg, "o-", color="#e45756"); ax[1].set_xlabel("decade"); ax[1].set_ylabel("mean Goodreads average"); ax[1].set_title("Average rating by decade")
rep.fig(fig, "year_effect", f"Books from before 1980 average {old:.2f} on Goodreads against {new:.2f} for books from 2000 on, a gap of {old-new:+.2f}; {100*(bk.original_publication_year>=2000).mean():.0f}% of the 10,000 books are from 2000 or later.", "4. How books differ")
verdict("H10", old > new, f"before 1980: {old:.3f}, 2000 or later: {new:.3f}.")
rep.result("avg rating pre-1980 minus 2000+", float(old - new))

# %%
lang = books.set_index("item").language_code.fillna("missing").str[:2]
bk["lang"] = lang
lg = bk.groupby("lang").agg(n=("id", "size"), avg=("average_rating", "mean")).query("n >= 40").sort_values("avg")
fig, ax = plt.subplots(figsize=(6.5, 3.8)); ax.barh(lg.index, lg.avg, color="#4c78a8"); ax.set_xlim(lg.avg.min() - .1, lg.avg.max() + .05); ax.set_xlabel("mean Goodreads average"); ax.set_title("Languages with 40+ books")
rep.fig(fig, "language_quality", f"Language groups with at least 40 books differ by up to {lg.avg.max()-lg.avg.min():.2f} stars in mean Goodreads average ({lg.index[0]} lowest, {lg.index[-1]} highest); English dominates with {int(lg.loc['en','n']) if 'en' in lg.index else 0:,} books, so a recommender trained here will mostly recommend English books.", "4. How books differ")

# %%
num = bk[["ratings_count", "average_rating", "original_publication_year", "books_count", "work_text_reviews_count", "n", "mean"]].copy()
num["ratings_count"] = np.log10(num.ratings_count); num["books_count"] = np.log10(num.books_count); num["work_text_reviews_count"] = np.log10(num.work_text_reviews_count + 1)
num.columns = ["log ratings_count", "GR average", "pub year", "log editions", "log reviews", "ratings in file", "file mean"]
cm = num.corr(method="spearman")
fig, ax = plt.subplots(figsize=(6, 5)); im = ax.imshow(cm, cmap="RdBu_r", vmin=-1, vmax=1); ax.set_xticks(range(len(cm))); ax.set_yticks(range(len(cm))); ax.set_xticklabels(cm.columns, rotation=45, ha="right"); ax.set_yticklabels(cm.columns); ax.grid(False)
for a in range(len(cm)):
    for b in range(len(cm)): ax.text(b, a, f"{cm.values[a,b]:.1f}", ha="center", va="center", fontsize=7)
plt.colorbar(im, shrink=.8); ax.set_title("Rank correlations between book columns")
c_pop_avg = cm.loc["log ratings_count", "GR average"]; c_file = cm.loc["ratings in file", "log ratings_count"]
rep.fig(fig, "book_correlation", f"Real popularity and Goodreads average have a rank correlation of {c_pop_avg:.2f}, while popularity and the ratings count inside the file have {c_file:.2f}; the file count is a weak copy of popularity. Number of editions and number of reviews track popularity closely.", "4. How books differ")

# %% [markdown]
# ## 5. Authors

# %%
a1 = books.author1
ab = a1.value_counts()
r["auth"] = a1.values[r.i.values]
r = r.sort_values(["u"]).reset_index(drop=True)
# same-author pairs: for each reader and author with 2+ rated books, take the first two (by book number, there is no time order) and compare likes
g = r[r.auth.map(ab) >= 2].sort_values(["u", "auth", "i"]).groupby(["u", "auth"]).head(2)
g = g.groupby(["u", "auth"]).filter(lambda x: len(x) == 2)
pair = g.groupby(["u", "auth"]).rating.apply(lambda x: tuple(x >= 4))
pp = pd.DataFrame(pair.tolist(), columns=["first", "second"])
base = (r.rating >= 4).mean(); p_given = pp[pp["first"]]["second"].mean(); p_given_not = pp[~pp["first"]]["second"].mean(); lift = p_given / base
fig, ax = plt.subplots(figsize=(6.2, 3.5)); ax.bar(["any rating", "second book,\nfirst NOT liked", "second book,\nfirst liked"], [100 * base, 100 * p_given_not, 100 * p_given], color=["#bab0ac", "#e45756", "#54a24b"]); ax.set_ylabel("% liked"); ax.set_title("Same author: does liking one book predict the next?"); ax.tick_params(axis="x", labelsize=8)
rep.fig(fig, "same_author_lift", f"Across {len(pp):,} reader-author pairs, a second book by an author is liked {100*p_given:.0f}% of the time when the first was liked and {100*p_given_not:.0f}% when it was not (overall {100*base:.0f}%), a lift of {lift:.2f} after a like. The pairs use the lower book numbers first because the file has no time order, so the order inside a pair is arbitrary and the figure shows a link in taste only.", "5. Authors")
verdict("H8", lift >= 1.2, f"lift after a liked first book is {lift:.2f} (threshold 1.2).")
rep.result("same author lift after a like", float(lift)); rep.result("same author pairs", int(len(pp)))

# %%
top = ab.head(15)[::-1]
fig, ax = plt.subplots(figsize=(7, 4.2)); ax.barh(top.index, top.values, color="#4c78a8"); ax.set_xlabel("books in the 10,000"); ax.set_title("Authors with the most books")
rep.fig(fig, "authors_most_books", f"{ab.index[0]} has {ab.iloc[0]} books in the data; {int((ab==1).sum()):,} of the {len(ab):,} first authors appear once, so an author rule can only help for the {100*(books.author1.map(ab)>=2).mean():.0f}% of books whose author has another book here.", "5. Authors")
rep.result("books whose author has another book %", float(100 * (books.author1.map(ab) >= 2).mean()))

# %% [markdown]
# ## 6. Tags: which ones say something about the content?

# %%
w = bt.merge(tagtab, on="tag_id").groupby("tag_name")["count"].sum().sort_values(ascending=False)
top15 = w.head(15)[::-1]; isj = [t in D.JUNK_TAGS for t in top15.index]
fig, ax = plt.subplots(figsize=(7, 4.3)); ax.barh(top15.index, top15.values, color=["#e45756" if j else "#4c78a8" for j in isj]); ax.set_xscale("log"); ax.set_xlabel("times the tag was used (log scale)"); ax.set_title("Heaviest tags (red = shelf tag I treat as junk)")
j10 = sum(t in D.JUNK_TAGS for t in w.head(10).index); share = 100 * w[w.index.isin(D.JUNK_TAGS)].sum() / w.sum()
rep.fig(fig, "tag_weights", f"'{w.index[0]}' alone is {100*w.iloc[0]/w.sum():.0f}% of all tag uses; {j10} of the 10 heaviest tags and {share:.0f}% of all tag weight are shelf tags. Using raw tags would make every book look similar to every other, so I drop the junk list and keep only each book's 30 heaviest content tags.", "6. Tags")
verdict("H7", j10 >= 4, f"{j10} of the 10 heaviest tags are junk (threshold 4).")
rep.result("junk tag share of weight %", float(share))

# %%
T, vocab = D.tag_matrix(books)
per = np.diff(T.indptr); dfreq = np.asarray((T > 0).sum(0)).ravel()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].hist(per, bins=30, color="#4c78a8"); ax[0].set_xlabel("content tags kept per book"); ax[0].set_ylabel("books"); ax[0].set_title("Tags per book after cleaning")
ax[1].hist(np.log10(dfreq), bins=30, color="#f58518"); ax[1].set_xlabel("log10 of books carrying the tag"); ax[1].set_ylabel("tags"); ax[1].set_title("Tag frequency")
rep.fig(fig, "tags_after_cleaning", f"After cleaning, the table has {len(vocab):,} distinct tags (those on at least 5 books) and the median book keeps {int(np.median(per))} of them; {int((per==0).sum())} books have none. Most tags are rare: {100*(dfreq<50).mean():.0f}% appear on fewer than 50 books.", "6. Tags")
rep.result("tags kept", int(len(vocab))); rep.result("books with no content tags", int((per == 0).sum()))

# %%
from sklearn.decomposition import TruncatedSVD
Z = TruncatedSVD(2, random_state=0).fit_transform(T)
dom = {}
for name, pat in [("fantasy", "fantasy"), ("romance", "romance"), ("mystery", "mystery"), ("sci-fi", "science-fiction"), ("horror", "horror"), ("non-fiction", "non-fiction")]:
    if pat in vocab: dom[name] = np.asarray(T[:, vocab.index(pat)].todense()).ravel()
dm = pd.DataFrame(dom); lab = dm.idxmax(1).where(dm.max(1) > 0.15, "other")
fig, ax = plt.subplots(figsize=(6.5, 5)); cols = plt.cm.tab10(np.arange(7))
for k, g_ in enumerate(["other"] + list(dom)):
    m = (lab == g_).values; ax.scatter(Z[m, 0], Z[m, 1], s=4, alpha=.5, color=cols[k], label=g_)
ax.set_xlabel("tag direction 1"); ax.set_ylabel("tag direction 2"); ax.legend(markerscale=3, fontsize=8); ax.set_title("Books drawn by their cleaned tags")
rep.fig(fig, "tag_map", f"Projecting the cleaned tag vectors to two directions already separates genres: {', '.join(f'{k} {v:,}' for k, v in lab.value_counts().head(4).items())} books (largest four labels) carry the strongest genre tags. The tag signal is real content information, which the content model can use for books nobody has rated.", "6. Tags")

# %% [markdown]
# ## 7. Sparsity and what a model is up against

# %%
dens = len(r) / (r.u.nunique() * 10000) * 100
bins = pd.cut(r.u.map(n_u), [0, 4, 9, 29, 1000], labels=["2-4", "5-9", "10-29", "30+"])
rd = r.groupby(bins).u.nunique(); rr = r.groupby(bins).size()
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].bar(rd.index.astype(str), rd.values / rd.sum() * 100, color="#54a24b"); ax[0].set_xlabel("ratings per reader"); ax[0].set_ylabel("% of readers"); ax[0].set_title("Readers by activity")
ax[1].bar(rr.index.astype(str), rr.values / rr.sum() * 100, color="#4c78a8"); ax[1].set_xlabel("ratings per reader"); ax[1].set_ylabel("% of ratings"); ax[1].set_title("Ratings by reader activity")
rep.fig(fig, "sparsity_groups", f"Only {dens:.2f}% of the reader-by-book cells hold a rating. Readers with fewer than 10 ratings are {100*(rd.iloc[0]+rd.iloc[1])/rd.sum():.0f}% of readers but give only {100*(rr.iloc[0]+rr.iloc[1])/rr.sum():.0f}% of the ratings.", "7. Sparsity")
verdict("H9", dens < .5, f"{dens:.3f}% of cells are filled (threshold 0.5%).")
rep.result("matrix density %", float(dens))

# %%
liked_n = r[r.rating >= 4].groupby("u").size().reindex(n_u.index, fill_value=0)
fig, ax = plt.subplots(figsize=(6.5, 3.6)); ax.hist(liked_n.clip(upper=60), bins=60, color="#4c78a8"); ax.set_yscale("log"); ax.set_xlabel("books liked (4 or 5 stars) per reader, capped at 60"); ax.set_ylabel("readers (log scale)"); ax.set_title("Liked books per reader")
rep.fig(fig, "liked_per_reader", f"{100*(liked_n==0).mean():.0f}% of readers liked no book at all and {100*(liked_n>=5).mean():.0f}% liked five or more; a taste profile built from likes exists only for the latter group.", "7. Sparsity")
rep.result("readers with no liked book %", float(100 * (liked_n == 0).mean()))

# %% [markdown]
# ## 8. Verdicts on the ten guesses

# %%
hv = pd.DataFrame(HYP, columns=["hypothesis", "confirmed"]).sort_values("hypothesis", key=lambda s: s.str[1:].astype(int))
display(hv)
fig, ax = plt.subplots(figsize=(6, 3)); ax.bar(hv.hypothesis, hv.confirmed.astype(int), color=["#54a24b" if c else "#e45756" for c in hv.confirmed]); ax.set_yticks([0, 1]); ax.set_yticklabels(["not confirmed", "confirmed"]); ax.set_title("Hypothesis verdicts")
rep.fig(fig, "hypothesis_verdicts", f"{int(hv.confirmed.sum())} of {len(hv)} guesses were confirmed; not confirmed: {', '.join(hv[~hv.confirmed].hypothesis) or 'none'}.", "8. Verdicts")
rep.result("hypotheses confirmed", int(hv.confirmed.sum())); rep.result("hypotheses total", int(len(hv)))

# %% [markdown]
# ## Summary and what goes into part 2
# * Popularity inside the file is flat and readers show no lean to popular books (H4, H5), so the baseline "most popular" has a structural handicap; I will test it two ways (file counts, Goodreads counts) and keep this in the limitations.
# * Reader scales differ (H2), so the centred-rating variant of the neighbour model is worth testing.
# * Same-author and tag signals exist (H8, tags figure) and give a rule and a content model, both of which can serve books with no ratings.
# * Many readers have short histories, so cold-start by number of known ratings is a core experiment.
