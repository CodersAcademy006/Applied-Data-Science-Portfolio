# Retailrocket: recommending items from views, carts and buys

An online shop's event log, 4.5 months in 2015: who viewed, added to the cart or bought which item. There are no ratings. I build recommenders by hand (no recommender library), test them on the future with a time split, and check what counts as a good recommendation.

**Read first:** `reports/report.html` (every figure with its takeaway, click to zoom) or `reports/report.pdf`. TODO-after-run: the report is built by the full Kaggle run.

## Results in plain words
TODO-after-run. Fill from `reports/results.json` (keys starting `EXAM`, `val`, `chosen`). Do not quote numbers that are not in that file.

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
