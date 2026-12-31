# Goodbooks-10k: do personalised book lists beat "most popular"?

**Data source:** [Kaggle, zygmunt/goodbooks-10k](https://www.kaggle.com/datasets/zygmunt/goodbooks-10k)

About one million star ratings by 53,424 Goodreads readers on 10,000 books. For every reader I hide a random 20% of their own ratings and ask each recommender for 10 books. A "hit" means one of the 10 is a book the reader later rated 4 or 5 stars. The file has no timestamps, so a time split is impossible; the holdout is per reader.

**Read first:** `reports/report.html` (every figure with a takeaway computed from the run, click to zoom) or `reports/report.pdf`. It has 76 figures. This study replaces the old `projects/core_ml/recommender_systems/Book_Recommendation_System.ipynb`, which only plotted the book table and had no reader ratings to test a recommender with.

## What is different here
Most notebooks on this data stop at "item-item cosine or SVD, then look at a list of similar books" or report one accuracy number. This study asks how much of that accuracy is the **popularity trap**: books the reader would have found anyway. A held-out like counts as *easy to find* when it is by an author whose book the reader already liked, or when it is one of the 200 most popular books on Goodreads. Every other like is *hard to find*.

* Each model is scored twice: on any like, and on hard-to-find likes only.
* I report what share of each model's hits and of its top-10 slots is easy.
* I re-rank with two penalties (book popularity, same author) to draw accuracy against hard-to-find accuracy and coverage, pick a sweet spot on validation, and test it once on the sealed exam.

The usual baselines (popular, highest rated, same author, item-item cosine, SVD, tags, hybrid) are all here as the supporting cast.

## Results in plain words
All numbers are from the sealed exam (6,000 readers) unless said otherwise; ranges are 95% bootstrap ranges over readers.

- **Personalised beats popular by a very wide margin, and part of the reason is how the file was built.** The hybrid scores hit@10 0.508 (0.496 to 0.520). The most popular books on Goodreads score 0.003 and random books 0.004. The gap to the popularity list is +0.505 (+0.493 to +0.518). The file keeps about 100 ratings per book (82% of books sit at 99 or 100), so held-out likes spread evenly over popular and unpopular books (the most popular tenth holds 10.0% of the likes). A popularity list has no reason to hit here; on the real site it would do better, so read this gap as an upper bound.
- **Item-item cosine and the hybrid are level.** Item-item cosine scores 0.502, the hybrid 0.508; the paired gap is +0.006 (+0.002 to +0.011). Tags alone score 0.346, a plain same-author rule 0.287, SVD 0.264.
- **Most of the accuracy is the trap.** 41% of held-out likes are easy to find. 83% of the hybrid's hits are easy, and 52% of its top-10 slots go to easy books. On hard-to-find likes only, the hybrid scores 0.134 (0.125 to 0.143). The same-author rule and the popularity list score 0 there by construction.
- **Re-ranking shifts the list towards hard-to-find books at a price.** The sweet spot chosen on validation (popularity penalty 1, author penalty 6) lifts hard-to-find hit@10 on the exam from 0.134 to 0.176 (gap +0.043, range +0.037 to +0.047) and costs 0.035 on any-like hit@10 (0.508 to 0.473). Easy slots fall from 52% to 30%. Coverage stays near 76%. Nearly all of the gain comes from the author penalty: the author penalty alone gives 0.175 and the popularity penalty alone 0.138 (from 0.134). The author penalty's best value is the largest I tried, so the true optimum may be higher.
- **Variety.** The hybrid shows 77% of the catalogue to someone (popularity list 0.23%), with a Gini of exposure of 0.57.
- **Cold readers.** With no ratings the hybrid scores 0.002; with 1 rating 0.207, with 3 ratings 0.316, with the full history 0.494 (3,000 readers).
- **Cold books** (500 books with every rating hidden): random picks hit 0.024, item-item cosine 0.028 (it has no information), the same-author rule 0.398, tags 0.503, the hybrid 0.499.
- **Why it works.** Giving readers somebody else's history drops the hybrid from 0.508 to 0.004. Hiding half of a reader's own history costs 0.060. Switching off the neighbour part costs 0.152; switching off tags costs 0.004.
- **Rating prediction is a separate question.** RMSE is 0.985 for the overall mean, 0.831 with reader and book offsets and 0.804 with neighbour residuals; predictions are off by 0.040 stars on average across prediction deciles.
- **Audit.** 9 of my 10 written-down guesses held. Not confirmed: H5, I guessed readers lean neither towards nor away from popular books, but the books a reader rated sit on average at popularity percentile 0.32 over all readers (0.44 counting only readers with 10 or more ratings).

Limits: the 100-ratings-per-book sampling, no time order, popularity taken from `books.csv` (all Goodreads ratings ever, so slightly more than the file knows), and tuned values at the edge of the grids I tried (10 neighbours, no damping, 128 SVD factors, author penalty 6). See `NOTES.md`.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | raw files, ids, duplicates, the 100-per-book cap |
| `notebooks/01_audit_and_eda` | cleaning, 10 hypotheses with computed verdicts, readers, books, authors, tags |
| `notebooks/02_baselines_models_and_tuning` | split, simple rules, models, tuning, the popularity trap and sweet spot, cold start, rating prediction, split stability |
| `notebooks/03_final_exam_and_interpretation` | exam, paired gaps, the trap on the exam, error analysis, cold start, calibration, two interpretation methods, examples |
| `src/` | `data.py` (loading, split, tags), `recs.py` (models), `evalrec.py` (metrics, bootstrap, trap scores) |
| `tests/test_smoke.py` | split has no leak, metrics checked by hand, seen books never listed, models beat random (sample of readers) |
| `get_data.py` | downloads Goodbooks-10k with the Kaggle command line tool and checks row counts |
| `NOTES.md` | findings, what went wrong, limits |

## Data
Goodbooks-10k (Kaggle `zygmunt/goodbooks-10k`, licence listed on the page: CC-BY-SA-4.0). The page says this version is obsolete (repeated reader and book pairs; a newer six-million-rating version sorted by time is on the author's GitHub). I use the Kaggle version and drop the 2,278 repeated rows myself. Data is not stored in the repo; `python get_data.py` fetches about 12 MB.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
