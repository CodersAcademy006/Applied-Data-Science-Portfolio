# %% [markdown]
# # Book recommender, part 0: what is actually in the files?
#
# **The question for the whole study.** Does a personalised book list beat "just show the most popular books", when we hold out part of every reader's ratings and check how many of their held-out likes we guessed?
#
# **What this notebook does.** Before any modelling I open the raw files, count rows, check that ids line up between files, and write down anything that looks odd. Part 1 turns each oddity into a counted rule.
#
# **Where the data comes from.** Goodbooks-10k (Kaggle `zygmunt/goodbooks-10k`): about one million star ratings (1 to 5) by 53,424 Goodreads readers on 10,000 popular books, plus the book table (title, author, year, language, Goodreads counts), the tags people put on each book, and each reader's "to read" shelf. It was downloaded with the official kaggle command line tool. The licence listed on the Kaggle page is CC-BY-SA-4.0. The page itself says this version is obsolete: it contains repeated (reader, book) pairs, and a newer version with six million ratings sorted by time lives on the author's GitHub. I use the Kaggle version (the task is to fetch data with the Kaggle tool and keep it small) and remove the repeats myself. This repo does not copy the data, `get_data.py` fetches it.
#
# **The old notebook.** `projects/core_ml/recommender_systems/Book_Recommendation_System.ipynb` only plotted the book table (`books.csv`: top authors, rating histograms). It had no reader-level ratings, so it could not answer whether any recommender works. This study replaces it.
#
# **Words I use**
# * **Rating**: one reader's 1 to 5 stars for one book. **Liked** means 4 or 5 stars.
# * **Long tail**: a few books or readers account for most of the activity and most have almost none.
# * **Missingness**: a cell with no value. Whether it is missing at random or for a reason decides what we can do about it.

# %%
import sys, pathlib, warnings
warnings.filterwarnings("ignore")
HERE = pathlib.Path.cwd()
PROJ = HERE.parent if HERE.name == "notebooks" else HERE
sys.path[:0] = [str(PROJ / "src"), str(PROJ.parents[1])]
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from IPython.display import display, Markdown
from reportkit import Report, stage
import data as D
pd.set_option("display.width", 170, "display.max_columns", 30)
rep = Report("/tmp/book_recommender_smoke" if D.SMOKE else PROJ)
with stage("read", 300):
    ratings, books = D.load_raw(); bt, tags = D.load_tags()
    to_read = pd.read_csv(D.RAW / "to_read.csv")
print("smoke sample" if D.SMOKE else "full data")

# %% [markdown]
# ## 1. The five files
# **Why:** the first thing to learn is how big each file is and what one row means.

# %%
files = pd.DataFrame({"file": ["ratings.csv", "books.csv", "book_tags.csv", "tags.csv", "to_read.csv"],
                      "rows": [len(ratings), len(books), len(bt), len(tags), len(to_read)],
                      "one row is": ["one reader's star rating of one book", "one book (title, author, year, Goodreads counts)", "how many times one tag was put on one book",
                                     "tag id and its text", "one book on one reader's to-read shelf"]})
files["size MB"] = [round((D.RAW / f).stat().st_size / 1e6, 1) for f in files.file]
display(files)
rep.result("rows ratings raw", int(len(ratings))); rep.result("readers raw", int(ratings.user_id.nunique())); rep.result("books raw", int(len(books)))
fig, ax = plt.subplots(figsize=(7, 3)); ax.barh(files.file[::-1], files.rows[::-1], color="#4c78a8"); ax.set_xscale("log"); ax.set_xlabel("rows (log scale)"); ax.set_title("Rows per file")
rep.fig(fig, "rows_per_file", f"The ratings file has {len(ratings):,} rows from {ratings.user_id.nunique():,} readers on {ratings.book_id.nunique():,} books; the book table has {len(books):,} rows, one per book, and the tag table is {len(bt)/len(ratings):.1f} times as long as the ratings.", "0. The files")

# %% [markdown]
# ## 2. The ratings table, raw
# **Why:** I look at real rows and at the shape of the star ratings before trusting any column.

# %%
display(ratings.head(8)); display(ratings.describe().round(2))
vc = ratings.rating.value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.bar(vc.index, vc.values, color="#4c78a8"); ax.set_xlabel("stars"); ax.set_ylabel("ratings")
for x, y in vc.items(): ax.text(x, y, f"{100*y/len(ratings):.0f}%", ha="center", va="bottom")
ax.set_ylim(0, vc.max() * 1.12); ax.set_title("Star ratings as stored")
rep.fig(fig, "raw_star_counts", f"Stars run from {int(vc.index.min())} to {int(vc.index.max())} with no zeros or gaps. {100*(vc[4]+vc[5])/len(ratings):.0f}% of ratings are 4 or 5 stars, which is why 'liked' later means 4 or more; only {100*vc[1]/len(ratings):.1f}% are 1 star.", "0. The files")
rep.result("share rated 4 or 5 %", float(100 * (vc[4] + vc[5]) / len(ratings)))

# %% [markdown]
# ## 3. How many ratings does each book have?
# **Why:** popularity is the baseline I must beat, and it is made from counts like these. If the counts look strange, the baseline will too.

# %%
per_book = ratings.groupby("book_id").size()
print(per_book.describe().round(1))
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.hist(per_book, bins=np.arange(0, 102, 2), color="#4c78a8"); ax.set_xlabel("ratings per book in this file"); ax.set_ylabel("books"); ax.set_title("Ratings per book")
cap_share = (per_book >= 99).mean()
rep.fig(fig, "ratings_per_book", f"No book has more than {per_book.max()} ratings in this file and {100*cap_share:.0f}% of books sit at 99 or 100 (median {per_book.median():.0f}). The real Goodreads counts run into the millions (see the next figure), so this file was built by keeping about 100 ratings per book, and the ratings counts inside it say almost nothing about real popularity.", "0. The files")
rep.result("books at the 100-rating cap %", float(100 * cap_share)); rep.result("max ratings of one book in file", int(per_book.max()))

# %%
gr = books.set_index("id").ratings_count
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].hist(np.log10(gr), bins=40, color="#f58518"); ax[0].set_xlabel("log10 of Goodreads ratings_count (books.csv)"); ax[0].set_ylabel("books"); ax[0].set_title("Real popularity spans a huge range")
ax[1].scatter(gr.reindex(per_book.index).values, per_book.values, s=3, alpha=.3, color="#4c78a8"); ax[1].set_xscale("log"); ax[1].set_xlabel("Goodreads ratings_count"); ax[1].set_ylabel("ratings of the book in this file"); ax[1].set_title("File count against real popularity")
rho = pd.Series(gr.reindex(per_book.index).values).corr(pd.Series(per_book.values), method="spearman")
rep.fig(fig, "file_vs_real_popularity", f"Goodreads counts in the book table range from {int(gr.min()):,} to {int(gr.max()):,}, a factor of {gr.max()/gr.min():,.0f}, yet the file keeps at most {per_book.max()} ratings per book; the rank correlation between the two is only {rho:.2f}. For ranking by popularity I will have to use the Goodreads counts in books.csv, and I will check what that does.", "0. The files")
rep.result("spearman file count vs goodreads count", float(rho))

# %% [markdown]
# ## 4. How many ratings does each reader have?
# **Why:** a reader with two ratings cannot be tested (what would we hold out?) and cannot be modelled well. I need to know how many readers are like that.

# %%
per_user = ratings.groupby("user_id").size()
print(per_user.describe().round(1))
fig, ax = plt.subplots(figsize=(7, 3.4)); ax.hist(per_user, bins=np.arange(0, 205, 5), color="#54a24b"); ax.set_yscale("log"); ax.set_xlabel("ratings per reader"); ax.set_ylabel("readers (log scale)"); ax.set_title("Ratings per reader")
lt5 = (per_user < 5).mean(); lt10 = (per_user < 10).mean()
rep.fig(fig, "ratings_per_user", f"The median reader has {per_user.median():.0f} ratings and the busiest {per_user.max()}. {100*lt5:.0f}% of readers have fewer than 5 ratings and {100*lt10:.0f}% fewer than 10, so a large share of readers is almost cold-start already; I will only ask recommendations for readers with at least {D.MIN_EVAL} ratings.", "0. The files")
rep.result("readers with < 5 ratings %", float(100 * lt5)); rep.result("median ratings per reader", float(per_user.median()))

# %% [markdown]
# ## 5. Duplicates: the same reader rating the same book twice
# **Why:** a duplicate (reader, book) pair would leak between train and test if one copy landed on each side.

# %%
dup = ratings[ratings.duplicated(["user_id", "book_id"], keep=False)].sort_values(["user_id", "book_id"])
g = dup.groupby(["user_id", "book_id"]).rating.agg(["min", "max", "size"])
print("rows in repeated pairs:", len(dup), "| pairs:", len(g), "| pairs seen more than twice:", int((g["size"] > 2).sum()))
gap = (g["max"] - g["min"]).value_counts().sort_index()
fig, ax = plt.subplots(figsize=(6, 3.2)); ax.bar(gap.index.astype(str), gap.values, color="#e45756"); ax.set_xlabel("difference between the highest and lowest rating of the pair (stars)"); ax.set_ylabel("repeated pairs"); ax.set_title("Do repeated ratings agree?")
rep.fig(fig, "duplicate_pairs", f"{len(g):,} (reader, book) pairs appear more than once; in {100*gap.get(0,0)/len(g):.0f}% of them the repeats give the same stars and the rest differ by up to {int(gap.index.max())}. I keep the last row of each pair, which removes {len(ratings)-len(ratings.drop_duplicates(['user_id','book_id'])):,} rows.", "0. The files")
rep.result("duplicate pairs", int(len(g)))

# %% [markdown]
# ## 6. The book table: what is missing?
# **Why:** the content model will use title, author, year and tags, so I need to know which of those are unreliable.

# %%
miss = books.isna().mean().mul(100).sort_values(ascending=False); miss = miss[miss > 0]
display(miss.round(1).to_frame("% missing"))
fig, ax = plt.subplots(figsize=(7, 3.2)); ax.barh(miss.index[::-1], miss.values[::-1], color="#4c78a8"); ax.set_xlabel("% of the 10,000 books with no value"); ax.set_title("Missing values in books.csv")
lang_miss = books.language_code.isna().mean(); yr = books.original_publication_year
rep.fig(fig, "books_missing", f"The most incomplete column is {miss.index[0]} ({miss.iloc[0]:.1f}% empty), and {', '.join(f'{k} {v:.1f}%' for k, v in miss.iloc[1:4].items())} follow. Title, authors and the Goodreads counts are complete, which is all the content model needs besides tags.", "0. The files")

# %%
lang = books.language_code.fillna("(missing)").value_counts().head(8)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
ax[0].barh(lang.index[::-1], lang.values[::-1], color="#4c78a8"); ax[0].set_xlabel("books"); ax[0].set_title("Language codes (top 8)")
ax[1].hist(yr[yr > 1800].dropna(), bins=60, color="#54a24b"); ax[1].set_xlabel("original publication year (1800 and later)"); ax[1].set_ylabel("books"); ax[1].set_title("Publication year")
eng = books.language_code.fillna("").str.startswith("en").mean()
rep.fig(fig, "language_year", f"English variants (eng, en-US, en-GB, ...) cover {100*eng:.0f}% of the books, but the same language appears under several codes, so any language rule must group them. The year column holds {int((yr<1800).sum())} values before 1800 (earliest {int(yr.min())}); old books are legitimate, but {int(yr.isna().sum())} are missing.", "0. The files")

# %% [markdown]
# ## 7. Do the ids line up across files?
# **Why:** a wrong join would silently scramble every later result. Each check below is an assertion, so a mismatch stops the notebook.

# %%
assert (books.id.values == np.arange(1, len(books) + 1)).all(), "books.id is not 1..10000"
assert ratings.book_id.between(1, len(books)).all(), "a rating points at a book that is not in books.csv"
assert bt.goodreads_book_id.isin(books.book_id).all(), "a book tag points at an unknown Goodreads id"
assert bt.tag_id.isin(tags.tag_id).all()
assert books.book_id.is_unique and books.id.is_unique
tr_in = to_read.book_id.between(1, len(books)).all()
both = to_read.merge(ratings[["user_id", "book_id"]], on=["user_id", "book_id"])
print("ratings.book_id = books.id (1..10000): ok | book_tags use Goodreads book_id: ok | to_read book ids in range:", tr_in)
print(f"to_read pairs also in ratings: {len(both)} of {len(to_read):,}")
fig, ax = plt.subplots(figsize=(6, 3)); ax.bar(["to-read shelf only", "also rated"], [len(to_read) - len(both), len(both)], color=["#4c78a8", "#e45756"]); ax.set_yscale("log"); ax.set_ylabel("(reader, book) pairs, log scale"); ax.set_title("to_read against ratings")
rep.fig(fig, "to_read_overlap", f"Only {len(both)} of {len(to_read):,} to-read pairs ({100*len(both)/len(to_read):.2f}%) are also rated, so the to-read shelf holds books readers have not rated yet; it could serve as an extra signal of interest, but this study does not use it.", "0. The files")

# %% [markdown]
# ## 8. A few real rows to keep in mind

# %%
ex = books[["id", "title", "authors", "original_publication_year", "language_code", "average_rating", "ratings_count"]].sample(6, random_state=1)
display(ex)

# %% [markdown]
# ## Summary of what I found, to be checked in part 1
# * The file keeps about 100 ratings per book, so counts inside it do not measure popularity. This matters for the baseline and is tested in part 1.
# * There is no timestamp, so I cannot cut by time. I will hold out a random part of every reader's ratings instead.
# * Many readers have very few ratings; they stay in training but are not asked for recommendations.
# * Repeated (reader, book) pairs exist and are reduced to one row.
# * The tag table needs cleaning: tags like "to-read" describe shelves and say nothing about content (checked in part 1).
