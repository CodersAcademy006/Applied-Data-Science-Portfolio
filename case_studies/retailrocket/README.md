# Retailrocket: recommending items from views, carts and buys

**Data source:** [Kaggle, retailrocket/ecommerce-dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

An online shop's event log, 4.5 months in 2015: who viewed, added to the cart or bought which item. There are no ratings. I build recommenders by hand (no recommender library), test them on the future with a time split, and check what counts as a good recommendation.

**Read first:** `reports/report.html` (every figure with its takeaway, click to zoom) or `reports/report.pdf`. It has 66 figures, each with a takeaway computed from the run.

## Results in plain words
The task: for each shopper, list 10 items they will look at in the next 21 days. A "hit" means at least one of the 10 was something they really looked at, and it has to be an item they had not touched before. Seen items are never recommended.

- **Most shoppers have no history.** In the sealed exam window (the last 21 days), 92% of the shoppers who viewed something had never been seen in training. Only 1,566 shoppers are warm (they have history); 18,178 are cold and every model hands them the same popular list. The numbers below are for the warm ones. For purchases there are only 171 warm buyers in the exam, so purchase results come with wide ranges.
- **Co-visit ("people who viewed this also viewed") scored best on the exam, and item-item cosine is level with it.** Hit rate at 10 is 0.052 for Co-visit (range 0.042 to 0.061) and 0.052 for cosine. The ranges overlap, so I cannot call a winner. Co-visit is also the model I picked on validation (0.051 there).
- **Both beat the simple rules by about five times.** The best simple rule (most popular items of the last day) scores 0.010; the paired gap to Co-visit is +0.042 (range +0.030 to +0.053). Most-popular-overall scores 0.006.
- **The fancier methods lose.** SVD factors score 0.020 and the next-item-in-session model 0.036, both below the two co-counting models. On the exam SVD only manages about twice the best simple rule. A plain count of who viewed what together does the job here.
- **Coverage is low.** Cosine reaches 4.5% of the catalogue across everyone's top 10, the most of any model that uses history or popularity, and Co-visit reaches 3.5%. All models recommend items from the very top of the popularity ranking, so popular items are found far more often than tail items (Co-visit finds 0.099 of wanted top-1% pairs and 0.009 of bottom-half pairs).
- **Validation and exam agree.** Exam minus validation hit@10 stays between -0.006 and +0.003 for every model, and the same model won all three time-ordered folds in part 2 (Co-visit, mean 0.055, spread 0.009).
- **Hit definition changes the story.** If already-seen items may be recommended, a plain list of the shopper's own recent items scores 0.193 on views, far above the models. So repeats must be excluded to measure anything about discovery.
- **Sessions with 3+ items** (a different, easier task): Co-visit reaches hit@10 0.411.
- **Why it works.** Hiding the newest history item costs 0.027 hit@10; shuffling histories between shoppers drops it from 0.052 to 0.001. Many picks rest on thin evidence: for the 39 shoppers checked, 62% of top picks share fewer than 3 sessions with the newest history item.
- **Settings I picked on validation.** Co-visit without popularity dampening (alpha 0), cosine shrink 50, 32 SVD factors, last 20 items with decay 0.9, equal weights for view, cart and buy. Dropping the 75 abnormal visitors (500+ events, 21% of purchase rows) changes scores by -0.006 to +0.006, inside the noise, so the rule stays for being a sensible filter.
- **Audit.** 9 of my 10 written-down guesses held. The one that failed: the top 1% of items take 23% of views, below my guess of 25%.

Limits: the view results use a sample of 20,000 shoppers from the exam window; ranges are bootstrap over shoppers; 87% of shoppers have a single session, so the data has little per-shopper signal.

## How this study differs from the others
- Implicit feedback: a funnel (view, cart, buy), long tails of items and visitors, and a counted rule for abnormal visitors.
- Sessions with a 30-minute pause rule, with a sensitivity check.
- The time split is the centre: train, validation (21 days), sealed exam (21 days); cold visitors and new items counted separately.
- Six hand-built recommenders: most popular, recent popular, co-visit, item-item cosine, truncated SVD, next item in session.
- Hit rate, recall, MRR, catalogue coverage and popularity bias, with bootstrap ranges over visitors at k = 5, 10, 20.
- What counts as a hit: views, cart adds or purchases, with and without already-seen items.
- Error analysis by visitor activity, item popularity, category and freshness of history; real example recommendations with the co-visit evidence.

## Files
| Path | What |
|---|---|
| `notebooks/00_what_we_have` | read raw rows, check time order and ids |
| `notebooks/01_audit_and_eda` | audit, 10 hypotheses with computed verdicts, funnel, long tails, abnormal visitors, sessions, churn |
| `notebooks/02_recommenders_and_validation` | split, cold start, baselines, all models, tuning, ablations, rolling folds |
| `notebooks/03_final_exam_and_interpretation` | exam, paired gaps, hit definitions, session task, error analysis, two interpretation methods, examples |
| `src/` | `data.py` (cleaning, sessions, split), `recs.py` (models), `evalrec.py` (metrics, bootstrap), `viz.py` |
| `tests/test_smoke.py` | unit checks (sessions, metrics by hand, planted structure, no leakage) and a sample pipeline |
| `get_data.py` | finds the files (data/raw or /kaggle/input), caches parquet; `--sample` makes a 20,000-row smoke sample |
| `kaggle/` | runner (smokes every notebook, then full run) and kernel metadata |
| `HANDOFF.md`, `NOTES.md` | next steps, working notes |

## Data
Retailrocket e-commerce dataset (Kaggle `retailrocket/ecommerce-dataset`, CC BY-NC-SA 4.0). Item categories come from the `categoryid` property in the item property files.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
