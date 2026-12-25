# Amazon Fine Food Reviews: what the stars, the copies and the years do to a text model

**Data source:** [Kaggle, snap/amazon-fine-food-reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews)

Issue #10. Data: Kaggle `snap/amazon-fine-food-reviews` (Reviews.csv, CC0). Read on Kaggle only.

## Two questions
* **Task A, sentiment:** positive (4-5 stars) against negative (1-2 stars) from the review text. Three-star reviews are left out.
* **Task B, helpfulness:** the share of voters who said "helpful", for reviews with at least 5 voters. Is it only length and age?

## What is different about this study
1. **Skew.** Most reviews are 5 stars, so accuracy is judged against the always-say-positive baseline, with balanced accuracy and F1 on negatives next to it.
2. **Leaks between train and test.** One review posted under several products, and users with many reviews. Five splits (random, by user, by product, by time, and the time cut with already-seen users dropped, called strict) with equal sizes, plus a random split that keeps the copies. My guess that strict would score lowest was wrong on AUC: the lowest was the by-user cut.
3. **A ladder of text models:** a hand list of strong words, words picked from train, naive Bayes, tf-idf logistic regression, character n-gram logistic regression, boosted trees on hand-made features (length, punctuation, capitals, word lists, negations).
4. **Reading the errors** with real review snippets, tagged (mixed, flip phrase, short, shouting).
5. **Time drift:** train early, test later; language overlap by year; training window comparison.
6. **Helpfulness, length and age:** length effect inside age groups, partial rank correlation. Only age is removed; other causes of the length link stay open.
7. **Interpretation:** word weights, SHAP and permutation importance on the tabular text features, hand-written partial dependence, calibration with isotonic recalibration.

## Layout
`get_data.py` data (or `--sample` for a made-up 20k-row table), `src/` code, `notebooks/` four jupytext percent files (00 what we have, 01 audit and EDA, 02 models on dev, 03 final exam and interpretation), `tests/`, `build_report.py`, `kaggle/` runner and metadata, `reports/` figures, captions, results, html and pdf.

Final exam (Task A) = the last 12 months of data from users who never reviewed earlier. Task B exam = a fifth of the users chosen by hash.

## Results
Numbers come from `reports/results.json` and the captions. Full Kaggle run, 64 figures.

**Task A, sentiment (final exam: 29,145 reviews from the last 12 months, from users who never reviewed earlier)**
* Always saying positive is right 81.4% of the time, so that is the line to beat.
* Tf-idf logistic regression is the best model: 93.2% accuracy (range 92.9 to 93.4), balanced accuracy 85.3%, AUC 97.0%. Naive Bayes and character-level logistic regression tie for second at 90.0% (89.7 to 90.3), so the ranges do not overlap and the champion is clearly ahead. The hand word list gets 85.2%, boosted trees on hand features 86.6%.
* Moving the cutoff from 0.50 to the 0.825 chosen on dev finds 90% of the negative reviews against 73%, but flags 8.0% of positive reviews as negative (2.2% at 0.50). The F1 on negatives is the same either way (79.89% and 79.88%).
* Calibration: error is 1.61 points on the exam. Isotonic recalibration makes it a little worse (2.14). The one visible gap is in the middle of the curve, where scores around 0.47 are right about 37% of the time.
* Mistakes: error is 22.6% at 1 star, 37.2% at 2 stars, 5.8% at 4 and 1.4% at 5. The most confident mistakes are mostly mixed reviews ("but", "however") or praise words inside a low rating.
* Two importance methods (permutation and SHAP) on the boosted trees agree at a rank correlation of 0.61 and both put `pos_minus_neg` (good words minus bad words) first. They share 2 of their top 3 features.

**Splits and time**
* A random split that keeps repeat copies scores 97.9% AUC on dev. The lowest-scoring cut (by user) scores 96.5%, so the copies and the shared users add about 1.4 points. Only 27 texts are shared by different users; the copies that matter are one user posting one review under several products (174,562 rows, 30.7% of the file).
* Trained on 1999 to 2007 and tested on 2008 to 2011, AUC stays between 92.7% and 93.2% (92.7% in 2008, 92.8% in 2011). Accuracy falls from 91.3% to 87.9%, but the always-positive line falls faster (88.8% to 83.5%), so the lead over it grows from +2.5 to +4.3 points.
* Training window, test year 2011, 5,072 training reviews in each window: the oldest years (1999 to 2007) give 92.8% AUC and the latest year before the test (2010) gives 93.6%. The gap is larger than twice the draw-to-draw wobble (0.29 points), so recent data helps a little at equal size.

**Task B, helpfulness (reviews with 5 or more voters; exam is a fifth of the users)**
* Age and length alone explain 5.5% of the ups and downs of the helpful share on the exam. Adding the hand-made text features and the star rating lifts that to 34.0% (range 32.0 to 35.4). The star rating is part of that jump, so it does not show that text alone does the work; on dev, text alone explained 26.4%.
* Length and helpful share move together (rank correlation +0.17, +0.18 once the age trend is removed). Age does not explain that link, but other causes are not tested here.

**Kaggle time (full run, 1,695 s in all):** notebook 00 took 93 s, 01 took 75 s, 02 took 1,010 s and 03 took 268 s against the 60 second target. See NOTES.md for why.

## Run
`AMAZON_SAMPLE=1 python -m pytest tests` for the smoke tests. Full run: `kaggle/runner.py` on Kaggle.

## Where this was last run
Last full run: local Mac (Python 3.11.9, scikit-learn 1.9.1, pandas 2.3.3, numpy 2.4.6); full list in `reports/environment.json`.
