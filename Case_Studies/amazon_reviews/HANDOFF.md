# Handoff: Amazon reviews case study (issue #10, branch case/amazon_reviews)

## State
Code complete, nothing run on real data. Smoke (made-up 20k-row table, AMAZON_SAMPLE=1, 1 CPU on the Mac): 5 tests pass; notebooks 00/01/02/03 take about 2s / 4s / 17-50s / 11-20s; 64 figures; build_report.py builds html and pdf from the smoke output. Smoke numbers are noise from invented text; only the code path is checked.

## Next steps for the lead
1. `cd kaggle; kaggle kernels push -p .` (dataset snap/amazon-fine-food-reviews is mounted; the runner smokes all notebooks first, then runs the real file). Output in /kaggle/working/out.
2. Copy out/notebooks and out/reports into this folder, fill README Results (TODO-after-run) from reports/results.json, read the captions against the real PNGs.
3. Check on the real run: row count printed by get_data.py (asserts at least 50% of 568,454), Task B dev/exam row counts (printed in 02/03), the Task A exam size, whether the 'strict' split is non-empty.

## Knobs (env vars)
AMAZON_SAMPLE=1 smoke; AMAZON_FRAC (default 0.25 of users kept, all their reviews); AMAZON_TUNE_N (default 24000 rows for 3-fold tuning). Notebook 02 is the slow one on real data (tf-idf grids, char model capped at 30k rows x 500 chars); if over about 5 min, lower AMAZON_TUNE_N. Ladder CV is cached in data/cache and shared by 02 and 03.

## Design notes and risks
* Column `product` is named `item` in code (DataFrame.product is a pandas method).
* Task B exam is a user-hash holdout, because 12-month-old reviews rarely have 5 votes.
* Notebook 03 reads reports/ladder_cv.csv and results.json written by 02; run in order.
* Threshold and C come from dev (results.json). The isotonic curve is fit on dev out-of-fold probabilities from the tune sample and applied to a model trained on all dev (small mismatch).
* Python 3.11 f-strings: no backslashes inside expressions. matplotlib boxplot uses set_xticklabels (no labels= keyword).
* Mac: no `timeout` command; smoke figures go to /tmp/amazon_smoke.
