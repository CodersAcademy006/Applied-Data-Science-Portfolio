# Notes: what I found and what went wrong

All numbers below come from `reports/results.json` or the figure captions in `reports/captions.json`.

## Findings
1. **The file is capped at about 100 ratings per book** (82% of books have 99 or 100). Counts inside the file are therefore not popularity, and held-out likes spread evenly over popular and unpopular books (most popular tenth: 10.0% of likes). Both popularity baselines (counts in the file, Goodreads `ratings_count` from `books.csv`) score at random level (exam 0.002 and 0.003 against 0.004 for random). On the real site a popularity list would do better, so the gap between personalised and popular here is an upper bound.
2. **Item-item cosine is the engine.** Exam hit@10: item-item 0.502, hybrid 0.508 (gap +0.006, range +0.002 to +0.011), tags 0.346, same author 0.287, SVD 0.264. The tuned hybrid ended with weight 0 on SVD and on the author rule; it is neighbours plus tags plus a small popularity weight. Removing the neighbour part costs 0.152, removing tags 0.004.
3. **The popularity trap.** 41% of held-out likes are by an author the reader already liked or are in the 200 most popular books. 83% of the hybrid's hits are of that kind. On the hard-to-find likes alone the hybrid scores 0.134, item-item 0.133, tags 0.088.
4. **Re-ranking.** The validation sweet spot (popularity penalty 1, author penalty 6) raised exam hard-to-find hit@10 from 0.134 to 0.176 and lowered any-like hit@10 from 0.508 to 0.473. Easy slots went from 52% to 30%. Coverage did not move (77% to 76%). The popularity penalty alone changed little; the author penalty did the work.
5. **Cold start.** A reader's first rating gives the biggest jump (0.002 to 0.207 on the exam). For books with no ratings, tags and the same-author rule are the only things that work (0.503 and 0.398 against 0.024 for random).
6. **Rating prediction and ranking are different questions.** The "highest average rating" list is near random as a ranker, while book averages have an RMSE close to the neighbour model's.
7. **Audit.** 9 of 10 guesses held. H5 failed: readers' rated books sit at popularity percentile 0.32 on average over all readers (0.44 for readers with 10 or more ratings), so readers lean away from the most popular books in this file.

## What went wrong, and what I did about it
* The first run on a 1-in-12 sample of readers gave misleading audit results (for example the top 10% of books held 16% of the ratings in the sample and 10% on the full file, which flipped H4). I used the sample only to catch code errors and judged the audit on the full run.
* The Kaggle version of the data is marked obsolete by its author (repeated pairs, no timestamps). I removed 2,278 repeated rows. A time split was therefore not possible, which was the first choice in the task. The per-reader holdout is the second choice.
* The first draft of several captions stated reasons I had not tested (for example why SVD scores low). I rewrote them to state computed numbers only.
* One cell needed rewriting because Python 3.11 does not allow the same quote type nested inside an f-string.

## Limits
* Random per-reader holdout, no time order: a model could use a book a reader rated later to predict one they rated earlier. This inflates all personalised scores a little.
* The same author or series is easy to find, but it is also the signal that makes most hits possible. The "easy" definition is my choice (author already liked, or top 200 on Goodreads); other cut-offs would move the shares.
* Goodreads `ratings_count` is computed from all ratings ever, which includes the held-out ones. It is used only for the popularity list, the popularity penalty and the top-200 flag, never as a feature of the personalised models, but the popularity baselines see slightly more than the file does.
* Several tuned values sit at the edge of the grid I tried: 10 neighbours, no damping, 128 SVD factors, author penalty 6. The true optimum may lie outside.
* The sweet spot comes from a 16-point grid on 2,000 validation readers (grid maximum picked from many tries, so a little optimistic). The exam gap (+0.043, +0.037 to +0.047) confirms the direction.
* Only 4,000 readers are used for the cold-book test, 3,000 for the exam cold-reader curve and 2,000 for the ablation; ranges are bootstrap over those readers.
* `to_read.csv` is not used.
