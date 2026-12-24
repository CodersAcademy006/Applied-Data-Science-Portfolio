# Amazon Fine Food Reviews: what the stars, the copies and the years do to a text model

Issue #10. Data: Kaggle `snap/amazon-fine-food-reviews` (Reviews.csv, CC0). Read on Kaggle only.

## Two questions
* **Task A, sentiment:** positive (4-5 stars) against negative (1-2 stars) from the review text. Three-star reviews are left out.
* **Task B, helpfulness:** the share of voters who said "helpful", for reviews with at least 5 voters. Is it only length and age?

## What is different about this study
1. **Skew.** Most reviews are 5 stars, so accuracy is judged against the always-say-positive baseline, with balanced accuracy and F1 on negatives next to it.
2. **Leaks between train and test.** One review posted under several products, and users with many reviews. Five splits (random, by user, by product, by time, later reviews from new users) with equal sizes, plus a random split that keeps the copies.
3. **A ladder of text models:** a hand list of strong words, words picked from train, naive Bayes, tf-idf logistic regression, character n-gram logistic regression, boosted trees on hand-made features (length, punctuation, capitals, word lists, negations).
4. **Reading the errors** with real review snippets, tagged (mixed, flip phrase, short, shouting).
5. **Time drift:** train early, test later; language overlap by year; training window comparison.
6. **Helpfulness confound:** length effect inside age groups, partial rank correlation.
7. **Interpretation:** word weights, SHAP and permutation importance on the tabular text features, hand-written partial dependence, calibration with isotonic recalibration.

## Layout
`get_data.py` data (or `--sample` for a made-up 20k-row table), `src/` code, `notebooks/` four jupytext percent files (00 what we have, 01 audit and EDA, 02 models on dev, 03 final exam and interpretation), `tests/`, `build_report.py`, `kaggle/` runner and metadata, `reports/` figures, captions, results, html and pdf.

Final exam (Task A) = the last 12 months of data from users who never reviewed earlier. Task B exam = a fifth of the users chosen by hash.

## Results
TODO-after-run: copy the headline numbers from `reports/results.json` (exam accuracy with range, baseline, split gap, calibration, importance agreement, Task B R2). No numbers are written here until the full run exists.

## Run
`AMAZON_SAMPLE=1 python -m pytest tests` for the smoke tests. Full run: `kaggle/runner.py` on Kaggle.
